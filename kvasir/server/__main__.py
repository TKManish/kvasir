from __future__ import annotations

import argparse

import uvicorn

from kvasir.benchmark import PRESETS, build_model
from kvasir.engine.paged_scheduler import PagedScheduler
from kvasir.server.app import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kvasir.server")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--hf-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-running", type=int, default=32)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    model = build_model(args.preset, args.hf_dir)
    tokenizer = None
    tokenizer_dir = args.tokenizer or args.hf_dir
    if tokenizer_dir:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    scheduler = None
    if args.paged:
        scheduler = PagedScheduler(
            model,
            args.num_blocks,
            args.block_size,
            args.max_len,
            max_running=args.max_running,
            prefix_caching=not args.no_prefix_cache,
        )
    app = create_app(model, args.num_slots, args.max_len, tokenizer, scheduler)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
