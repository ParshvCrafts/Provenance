"""Command line: check one text, or run the service.

    python -m provenance check "some text"      (or pipe a file in)
    python -m provenance serve
"""

import argparse
import sys
import time

from . import audit, config, model, style
from .check import check


def run_check(text: str) -> int:
    count = len(style.words(text))
    if count < config.MIN_WORDS:
        print(f"Needs at least {config.MIN_WORDS} English words, got {count}.", file=sys.stderr)
        return 2
    r = check(text)
    print(f"{r.guess}  {r.score:.4f}   (GPT-2 {r.model_score:.4f}, style {r.style_score:.4f})\n{r.label}")
    return 0


def run_service() -> int:
    import waitress
    from .service import app
    started = time.perf_counter()
    # One full pass before taking traffic: the first one is slow, and no writer should pay for it.
    model.model_signal("This sentence only warms the model up before real submissions arrive. " * 12)
    ready = round(time.perf_counter() - started, 2)
    audit.log_event("startup", model=config.MODEL, ready_s=ready)
    print(f"Provenance on http://{config.HOST}:{config.PORT}  (GPT-2 ready in {ready}s, log: {config.AUDIT_LOG})", flush=True)
    waitress.serve(app, host=config.HOST, port=config.PORT, threads=config.THREADS, ident="provenance")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="provenance")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("text", nargs="?", help="read from stdin when missing")
    commands.add_parser("serve")
    args = parser.parse_args()
    try:
        if args.command == "serve":
            return run_service()
        return run_check(args.text if args.text is not None else sys.stdin.read())
    except model.DetectorUnavailable as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
