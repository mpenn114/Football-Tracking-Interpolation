"""Command-line interface: ``python -m football_tracking_interpolation <command>``."""

import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m football_tracking_interpolation",
        description="Estimate the positions of off-camera football players.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    process = commands.add_parser("process", help="process a directory of StatsBomb 360 matches")
    process.add_argument("--data-dir", type=Path, default=Path("open-data/data"))
    process.add_argument("--output-dir", type=Path, default=Path("Outputs"))

    evaluate = commands.add_parser("evaluate", help="evaluate on Metrica tracking data")
    evaluate.add_argument("--home", type=Path, required=True, help="home team tracking CSV")
    evaluate.add_argument("--away", type=Path, required=True, help="away team tracking CSV")
    evaluate.add_argument("--half", type=int, choices=(1, 2), required=True)
    evaluate.add_argument("--output-dir", type=Path, default=Path("Outputs/errors"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # Imported after parsing so that --help stays fast.
    from .models import load_models

    models = load_models()
    if args.command == "process":
        from .pipeline import process_directory

        written = process_directory(args.data_dir, args.output_dir, models)
        print(f"Wrote {len(written)} file(s) to {args.output_dir}")
    else:
        from .evaluation import evaluate_half
        from .metrica import load_game

        data = load_game(args.home, args.away, args.half)
        summaries = evaluate_half(data, args.half, models, args.output_dir, progress=True)
        for name, summary in summaries.items():
            print(f"{name}: {summary}")


if __name__ == "__main__":
    main()
