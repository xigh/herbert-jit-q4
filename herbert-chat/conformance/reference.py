#!/usr/bin/env python3
"""The reference render: each template of templates/ on each conversation of cases.json, thinking on then off, by
transformers (render_jinja_template, Python's jinja2, as apply_chat_template does).

usage: python3 -I reference.py CASES_JSON TEMPLATES_DIR OUT_JSON

Tool-call arguments given as a JSON string are parsed into an object first, as herbert-chat (and llama-server) do before
the template: both renders start from the same messages.
"""
import copy, json, sys
from pathlib import Path

import jinja2
import transformers
from transformers.utils.chat_template_utils import render_jinja_template

BOS_EOS = {"gemma": ("<bos>", "<eos>"), "qwen": ("", "<|im_end|>"), "qwen2": ("", "<|im_end|>"), "granite": ("<|end_of_text|>", "<|end_of_text|>"), "mistral": ("<s>", "</s>"), "lfm2": ("<|startoftext|>", "<|im_end|>"), "lfm3": ("<|startoftext|>", "<|im_end|>"), "smol": ("<|begin_of_text|>", "<|im_end|>"), "apertus": ("<s>", "<SPECIAL_68>"), "falcon": ("", "<|endoftext|>")}


def normalise(messages):
    messages = copy.deepcopy(messages)
    for m in messages:
        for c in m.get("tool_calls") or []:
            a = c.get("function", {}).get("arguments")
            if isinstance(a, str):
                try:
                    c["function"]["arguments"] = json.loads(a)
                except ValueError:
                    pass
    return messages


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def apertus_linearise(messages, tools, thinking):
    """OpenAI messages in swiss-ai's own format, as their linearisation (posttraining-data,
    07-dataset-aggregation/linearise-dataset.py) builds it: the system, the developer message (has_thinking,
    formatted_tools by its TOOLS_TEMPLATE), the users, and every run of assistant and tool messages up to the next
    user message as ONE assistant message of blocks. Returns the messages and whether the conversation ends on calls
    or outputs (the turn left open)."""
    out, msgs = [], list(messages)
    if msgs and msgs[0]["role"] == "system":
        out.append({"role": "system", "content": text_of(msgs[0]["content"])})
        msgs = msgs[1:]
    dev = {"has_thinking": thinking}
    if tools:
        source = (Path(__file__).parent / "apertus-tools.jinja").read_text(encoding="utf-8")
        r = render_jinja_template(conversations=[[t.get("function", t) for t in tools]], chat_template=source,
                                  add_generation_prompt=False)
        r = r[0] if isinstance(r, tuple) else r
        dev["formatted_tools"] = r[0] if isinstance(r, list) else r
    out.append({"role": "developer", "content": dev})
    turn, open_ = None, False
    for m in msgs:
        if m["role"] == "user":
            turn, open_ = None, False
            out.append({"role": "user", "content": text_of(m["content"])})
        elif m["role"] == "assistant":
            if turn is None:
                turn = []
                out.append({"role": "assistant", "content": {"blocks": turn}})
            reasoning = m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else ""
            content = text_of(m.get("content"))
            if reasoning:
                turn.append({"type": "thoughts", "text": reasoning, "calls": [], "outputs": []})
            if content or not m.get("tool_calls"):
                turn.append({"type": "response", "text": content, "calls": [], "outputs": []})
                open_ = False
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    f = c.get("function", c)
                    calls.append({"name": f["name"], "arguments": json.dumps(f["arguments"], ensure_ascii=False)})
                turn.append({"type": "tool_calls", "text": "", "calls": calls, "outputs": []})
                open_ = True
        elif m["role"] == "tool":
            if turn is None:
                raise ValueError("Apertus: a tool message outside an assistant turn")
            if not turn or turn[-1]["type"] != "tool_outputs":
                turn.append({"type": "tool_outputs", "text": "", "calls": [], "outputs": []})
            turn[-1]["outputs"].append({"name": "", "output": text_of(m.get("content"))})
            open_ = True
        else:
            raise ValueError(f"Apertus: invalid message role {m['role']}")
    return out, open_


def main():
    cases_path, tdir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    spec = json.load(open(cases_path, encoding="utf-8"))
    results = {"_versions": {"transformers": transformers.__version__, "jinja2": jinja2.__version__}}
    for name, t in spec["templates"].items():
        source = (tdir / f"{name}.jinja").read_text(encoding="utf-8")
        bos, eos = BOS_EOS[t["family"]]
        for case in spec["cases"]:
            tools = spec["tools"][case["tools"]] if case.get("tools") else None
            for thinking in spec["thinking"]:
                key = f"{name}|{case['id']}|{'think' if thinking else 'nothink'}"
                try:
                    if t["family"] == "apertus":
                        # The checkpoint's template on the linearised conversation; a turn that ends on calls or
                        # outputs is left open (no <SPECIAL_68>, no generation prompt).
                        native, open_ = apertus_linearise(normalise(case["messages"]), tools, thinking)
                        r = render_jinja_template(conversations=[native], chat_template=source,
                                                  add_generation_prompt=case.get("generation_prompt", True) and not open_,
                                                  bos_token=bos, eos_token=eos)
                        rendered = r[0] if isinstance(r, tuple) else r
                        rendered = rendered[0] if isinstance(rendered, list) else rendered
                        if open_:
                            assert rendered.endswith("<SPECIAL_68>")
                            rendered = rendered[: -len("<SPECIAL_68>")]
                        results[key] = {"ok": rendered}
                        continue
                    r = render_jinja_template(
                        conversations=[normalise(case["messages"])],
                        tools=tools,
                        chat_template=source,
                        add_generation_prompt=case.get("generation_prompt", True),
                        bos_token=bos,
                        eos_token=eos,
                        enable_thinking=thinking,
                    )
                    rendered = r[0] if isinstance(r, tuple) else r
                    if isinstance(rendered, list):
                        rendered = rendered[0]
                    results[key] = {"ok": rendered}
                except Exception as e:  # the template's own raise_exception, or a jinja error
                    results[key] = {"error": f"{type(e).__name__}: {e}"}
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{out}: {len(results) - 1} renders")


main()
