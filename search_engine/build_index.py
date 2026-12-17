#!/usr/bin/env python3
"""Unified index builder (replaces buildimage_index.py / buildvedio_index.py).

Examples:
    python search_engine/build_index.py video
    python search_engine/build_index.py image
    python search_engine/build_index.py video --force --bs 1 --max-frames 8
"""

import argparse
import sys
from pathlib import Path

SEARCH_DIR = Path(__file__).resolve().parent
ROOT = SEARCH_DIR.parent
# Put the project root first: search_engine/ is a package, while SEARCH_DIR
# contains a search_engine.py module that would shadow the package.
sys.path.insert(0, str(ROOT))

from search_engine.search_engine import SearchEngine  # noqa: E402

PRESETS = {
    "video": ("search_engine/corpus/video", "search_engine/corpus/video_index", 1),
    "image": ("search_engine/corpus/image", "search_engine/corpus/image_index", 16),
    "text": ("search_engine/corpus/text", "search_engine/corpus/text_index", 32),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an index for VRAG retrieval")
    parser.add_argument("preset", choices=list(PRESETS), help="corpus preset to build")
    parser.add_argument("--model", default="Qwen3-VL-Embedding-2B")
    parser.add_argument("--input", default=None, help="override corpus directory")
    parser.add_argument("--output", default=None, help="override index directory")
    parser.add_argument("--bs", type=int, default=None)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="rebuild from scratch")
    parser.add_argument("--query", default=None, help="run a smoke-test query after indexing")
    args = parser.parse_args()

    default_input, default_output, default_bs = PRESETS[args.preset]
    input_dir = args.input or default_input
    output_dir = args.output or default_output
    bs = args.bs or default_bs

    engine = SearchEngine(args.model)
    engine.build_index(
        input_dir=ROOT / input_dir if not Path(input_dir).is_absolute() else input_dir,
        index_output_path=ROOT / output_dir if not Path(output_dir).is_absolute() else output_dir,
        bs=bs,
        fps=args.fps,
        max_frames=args.max_frames,
        modality=args.preset,
        force=args.force,
    )

    if args.query:
        engine.load_index(ROOT / output_dir if not Path(output_dir).is_absolute() else output_dir)
        for result in engine.search(args.query, top_k=3):
            for item in result["results"]:
                print(f"  {item['score']:.4f}  {item['data']['type']}: {item['data']['file_path']}")


if __name__ == "__main__":
    main()
