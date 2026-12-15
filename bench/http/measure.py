"""Measure one owned HTTP server on three fixed text requests."""
import argparse
from contextlib import nullcontext
import ctypes
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from types import SimpleNamespace
import urllib.request

PASSAGE = (
    "Le conseil municipal de Valmont a inauguré une bibliothèque en avril. "
    "Elle ouvre du mardi au samedi et propose des ateliers le mercredi. "
    "Les habitants peuvent emprunter six livres avec une carte gratuite. "
)
QUESTIONS = {
    "court": "Pourquoi la lune change-t-elle d’apparence au cours du mois ? Réponds en français.",
    "moyen": PASSAGE * 12 + "\nRésume les horaires, les activités et les conditions d’emprunt en français.",
    "long": PASSAGE * 48 + "\nPrépare une annonce municipale en français avec les informations utiles.",
}


def rss(process):
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("size", w.DWORD), ("faults", w.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "current", "peak_pool", "pool", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
                 "private_usage")
            ]

        counters = Counters(size=ctypes.sizeof(Counters))
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        if query(int(process._handle), ctypes.byref(counters), counters.size):
            return counters.current, counters.peak, {"private_commit": counters.private_usage}
        return 0, 0, {}
    status = Path(f"/proc/{process.pid}/status")
    if status.exists():
        fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
        by_kind = {name: int(fields[key].split()[0]) * 1024
                   for name, key in (("anonymous_rss", "RssAnon"), ("file_rss", "RssFile"), ("shmem_rss", "RssShmem"))
                   if key in fields}
        return int(fields.get("VmRSS", "0").split()[0]) * 1024, int(fields.get("VmHWM", "0").split()[0]) * 1024, by_kind
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(process.pid)], text=True)
    return int(output) * 1024, 0, {}


def drm_memory(process):
    """Read Linux DRM allocations attributed to the server's own clients."""
    clients = {}
    for entry in Path(f"/proc/{process.pid}/fdinfo").iterdir():
        try:
            lines = entry.read_text().splitlines()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in lines if ":" in line)
        if "drm-client-id" not in fields:
            continue
        key = (fields.get("drm-pdev"), fields["drm-client-id"])
        regions = clients.setdefault(key, {})
        for name in ("drm-memory-vram", "drm-memory-gtt", "drm-resident-vram", "drm-resident-gtt"):
            if name in fields:
                amount, unit = fields[name].split()
                if unit == "KiB":
                    regions[name] = max(regions.get(name, 0), int(amount) * 1024)
    totals = {}
    for regions in clients.values():
        for name, value in regions.items():
            totals[name] = totals.get(name, 0) + value
    return totals


def linux_process_tree(root):
    seen = set()
    pending = [root]
    while pending:
        pid = pending.pop()
        if pid in seen or not Path(f"/proc/{pid}/status").is_file():
            continue
        seen.add(pid)
        yield SimpleNamespace(pid=pid)
        for path in Path(f"/proc/{pid}/task").glob("*/children"):
            try:
                pending.extend(map(int, path.read_text().split()))
            except OSError:
                continue


def memory_snapshot(process, include_children):
    if not include_children:
        return rss(process)
    total = 0
    by_kind = {}
    for member in linux_process_tree(process.pid):
        try:
            current, _, details = rss(member)
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        total += current
        for kind, value in details.items():
            by_kind[kind] = by_kind.get(kind, 0) + value
    return total, 0, by_kind


def request(base, route, payload=None, timeout=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + route, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout if timeout is not None else (120 if data else 2)) as response:
        return json.load(response)


def stream_chat(base, payload, timeout=120):
    """Read an OpenAI-compatible SSE response and preserve server timings if supplied."""
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    response = {}
    chunks = []
    first = last = None
    begin = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            for key in ("usage", "timings"):
                if event.get(key):
                    response[key] = event[key]
            choice = next(iter(event.get("choices") or []), {})
            if choice.get("finish_reason"):
                response["choices"] = [choice]
            text = (choice.get("delta") or {}).get("content")
            if text:
                last = time.monotonic() - begin
                if first is None:
                    first = last
                chunks.append(text)
    response["content"] = "".join(chunks)
    response["ttft_seconds"] = first
    response["last_content_seconds"] = last
    return response


def vllm_phases(base):
    phases = {}
    with urllib.request.urlopen(base + "/metrics", timeout=5) as response:
        for line in response:
            fields = line.decode().split()
            if len(fields) < 2:
                continue
            name = fields[0].partition("{")[0]
            for phase in ("prefill", "decode"):
                for suffix in ("count", "sum"):
                    if name == f"vllm:request_{phase}_time_seconds_{suffix}":
                        key = (phase, suffix)
                        phases[key] = phases.get(key, 0) + float(fields[1])
    return phases


def vllm_phase_durations(base, previous):
    for _ in range(20):
        current = vllm_phases(base)
        increments = [current.get((phase, "count"), 0) - previous.get((phase, "count"), 0)
                      for phase in ("prefill", "decode")]
        if increments == [1, 1]:
            return tuple(current[(phase, "sum")] - previous.get((phase, "sum"), 0)
                         for phase in ("prefill", "decode"))
        if any(value < 0 or value > 1 for value in increments):
            raise ValueError(f"Expected one isolated vLLM request, observed {increments}")
        time.sleep(.1)
    raise ValueError("vLLM phase counters did not record the completed request")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--affinity-mask", type=lambda value: int(value, 0))
    parser.add_argument("--sample-drm", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--model-id", help="HTTP model identifier for servers that require it")
    parser.add_argument("--status-timings", action="store_true",
                        help="read timings from /v1/status if the response omits them")
    parser.add_argument("--vllm-metrics", action="store_true",
                        help="read individual phase durations from vLLM Prometheus histogram deltas")
    parser.add_argument("--attach-port", type=int, help="measure an already running Linux server on loopback")
    parser.add_argument("--attach-pid", type=int, help="server PID for an attached measurement")
    parser.add_argument("--include-children", action="store_true",
                        help="sample the sum of RSS for the owned server's Linux process tree")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--ready-timeout", type=int, default=900, help="seconds allowed for initial model loading")
    parser.add_argument("--request-timeout", type=int, default=300, help="HTTP read timeout in seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = [item for item in args.command if item != "--"]
    if args.affinity_mask is not None and (os.name != "nt" or args.affinity_mask <= 0):
        parser.error("--affinity-mask requires Windows and a positive CPU mask")
    attached = args.attach_port is not None or args.attach_pid is not None
    if min(args.tokens, args.ready_timeout, args.request_timeout) < 1:
        parser.error("The token limit and timeouts must be positive")
    if (attached or args.include_children) and not Path("/proc/self/task").is_dir():
        parser.error("Attached sampling and process-tree sampling require Linux")
    if attached:
        if not (0 < (args.attach_port or 0) <= 65535 and (args.attach_pid or 0) > 0) or command:
            parser.error("Provide both --attach-port and --attach-pid without a server command")
        status = Path(f"/proc/{args.attach_pid}/status")
        if not status.is_file() or status.stat().st_uid != os.getuid():
            parser.error("Attached server must be running under the current user")
        port = args.attach_port
    else:
        if not any("{port}" in item for item in command):
            parser.error("Provide a server command containing {port}")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    command = [item.replace("{port}", str(port)) for item in command]
    args.out.mkdir()
    base = f"http://127.0.0.1:{port}"
    peak = 0
    drm_peak = {}
    sampled_memory_peaks = {}
    stop = threading.Event()
    started = time.monotonic()
    with nullcontext() if attached else (args.out / "server.log").open("xb") as log:
        process = (SimpleNamespace(pid=args.attach_pid) if attached else
                   subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        if args.affinity_mask:
            affinity = ctypes.windll.kernel32.SetProcessAffinityMask
            affinity.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            if not affinity(int(process._handle), args.affinity_mask):
                process.terminate()
                process.wait()
                raise ctypes.WinError()

        def sample():
            nonlocal peak
            while not stop.is_set():
                try:
                    current, high_water, by_kind = memory_snapshot(process, args.include_children)
                    peak = max(peak, current, high_water)
                    for kind, value in by_kind.items():
                        sampled_memory_peaks[kind] = max(sampled_memory_peaks.get(kind, 0), value)
                    if args.sample_drm:
                        totals = {}
                        members = linux_process_tree(process.pid) if args.include_children else (process,)
                        for member in members:
                            for region, value in drm_memory(member).items():
                                totals[region] = totals.get(region, 0) + value
                        for region, value in totals.items():
                            drm_peak[region] = max(drm_peak.get(region, 0), value)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                stop.wait(.25)

        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        try:
            while True:
                alive = (Path(f"/proc/{process.pid}/status").is_file() if attached else process.poll() is None)
                if not alive or time.monotonic() - started > args.ready_timeout:
                    raise RuntimeError("Server did not become ready; see server.log")
                try:
                    request(base, "/health")
                    break
                except (OSError, ValueError):
                    time.sleep(.5)
            idle, _, idle_memory_details = memory_snapshot(process, args.include_children)
            ready = None if attached else time.monotonic() - started
            rows = []
            for name, prompt in QUESTIONS.items():
                previous_phases = vllm_phases(base) if args.vllm_metrics else None
                begin = time.monotonic()
                payload = {
                    "messages": [{"role": "user", "content": prompt}], "max_tokens": args.tokens,
                    "temperature": 0, "seed": 42, "stream": False, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                if args.model_id:
                    payload["model"] = args.model_id
                response = (stream_chat(base, payload, args.request_timeout) if args.stream else
                            request(base, "/v1/chat/completions", payload, args.request_timeout))
                wall = time.monotonic() - begin
                usage = response.get("usage") or {}
                timing = response.get("timings")
                timing_source = "response"
                if not timing and args.status_timings:
                    timing = request(base, "/v1/status").get("last_timings")
                    timing_source = "/v1/status"
                if timing:
                    prompt_count, decode_count = (timing[key] for key in ("prompt_n", "predicted_n"))
                    prompt_ms, decode_ms = (timing[key] for key in ("prompt_ms", "predicted_ms"))
                    if not all(math.isfinite(x) and x > 0 for x in (prompt_count, decode_count, prompt_ms, decode_ms)):
                        raise ValueError(f"{name}: invalid server timings")
                    prefill_rate, decode_rate = 1000 * prompt_count / prompt_ms, 1000 * decode_count / decode_ms
                else:
                    prompt_count, decode_count = (usage.get(key) for key in ("prompt_tokens", "completion_tokens"))
                    timing_source, prefill_rate, decode_rate = None, None, None
                    if not args.stream or not prompt_count or not decode_count:
                        raise ValueError(f"{name}: missing counters")
                if previous_phases is not None:
                    prefill_seconds, decode_seconds = vllm_phase_durations(base, previous_phases)
                    if prefill_seconds <= 0 or (decode_count > 1 and decode_seconds <= 0):
                        raise ValueError(f"{name}: invalid vLLM phase durations")
                    prefill_rate = prompt_count / prefill_seconds
                    decode_rate = (decode_count - 1) / decode_seconds if decode_count > 1 else None
                    timing_source = "vLLM /metrics"
                cached = (timing or {}).get("cache_n") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if cached:
                    raise ValueError(f"{name}: server reused {cached} prompt tokens")
                choice = next(iter(response.get("choices") or []), {})
                content = response.get("content") or choice.get("message", {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"{name}: server returned no visible text")
                rows.append(dict(question=name, prompt_tokens=prompt_count, decode_tokens=decode_count,
                                 prefill_tok_s=prefill_rate, decode_tok_s=decode_rate,
                                 timing_source=timing_source, ttft_seconds=response.get("ttft_seconds"),
                                 last_content_seconds=response.get("last_content_seconds"), wall_seconds=wall,
                                 finish_reason=choice.get("finish_reason"), response=content))
        finally:
            stop.set()
            monitor.join()
            if not attached and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    result = dict(command=command, affinity_mask=args.affinity_mask, ready_seconds=ready,
                  memory_scope="process_tree" if args.include_children else "server",
                  idle_rss_bytes=idle, peak_rss_bytes=max(peak, idle), idle_memory_details_bytes=idle_memory_details,
                  sampled_memory_peaks_bytes=sampled_memory_peaks, drm_peak_bytes=drm_peak, requests=rows)
    temporary = args.out / "result.partial"
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.out / "result.json")


if __name__ == "__main__":
    main()
