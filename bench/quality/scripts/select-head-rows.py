#!/usr/bin/env python3
"""Select vocabulary rows for simulated higher precision without using evaluation text."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--fraction", type=Fraction, required=True)
    parser.add_argument("--mode", choices=["frequency", "digits", "error"], required=True)
    parser.add_argument("--errors", type=Path)
    args = parser.parse_args()
    if args.vocab < 16 or not 0 < args.fraction <= 1:
        parser.error("expect a positive vocabulary and a selection fraction in (0, 1]")
    capacity = (args.vocab * args.fraction // 16) * 16
    if not capacity:
        parser.error("selection cannot fill one R16 block")
    if (args.mode == "error") != (args.errors is not None):
        parser.error("--errors is required only with --mode error")
    calibration = args.calibration.read_bytes()
    evaluation = args.evaluation.read_bytes()
    if not calibration or not evaluation or calibration == evaluation:
        parser.error("calibration and evaluation text must be nonempty and different")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.mode == "error":
        errors = json.loads(args.errors.read_text())
        if len(errors) != args.vocab or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in errors
        ):
            parser.error("expected a finite nonnegative error for every vocabulary row")
        ranked = sorted(range(args.vocab), key=lambda row: (-errors[row], row))
    else:
        text_ids = tokenizer.encode(calibration.decode("utf-8"), add_special_tokens=False).ids
        if not text_ids or max(text_ids) >= args.vocab:
            parser.error("calibration tokens do not fit the checkpoint vocabulary")
        counts = Counter(text_ids)
        ranked = sorted(range(args.vocab), key=lambda row: (-counts[row], row))
        if args.mode == "digits":
            digits = [tokenizer.token_to_id(str(digit)) for digit in range(10)]
            if None in digits or len(set(digits)) != 10 or max(digits) >= args.vocab:
                parser.error("checkpoint does not expose the ten singleton digit tokens")
            marked = set(digits)
            ranked = digits + [row for row in ranked if row not in marked]
    selected = sorted(ranked[:capacity])
    with args.output.open("x") as stream:
        json.dump(selected, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps({
        "rows": len(selected),
        "vocab": args.vocab,
        "fraction": str(Fraction(len(selected), args.vocab)),
        "mode": args.mode,
        "calibration_sha256": hashlib.sha256(calibration).hexdigest(),
        "evaluation_sha256": hashlib.sha256(evaluation).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "selected_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
