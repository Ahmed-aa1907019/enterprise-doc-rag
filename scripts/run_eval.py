"""CLI benchmark runner for the Milestone 5 Bilingual RAG Evaluation Suite."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_assistant.evaluation.dataset import EvalDatasetError
from rag_assistant.evaluation.runner import (
    format_markdown_report,
    run_evaluation,
    write_json_report,
)
from rag_assistant.services.rag import LLMConfigurationError, LLMGenerationError


def _configure_utf8_console() -> None:
    """Ensure Arabic output prints cleanly on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the bilingual RAG benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run the Milestone 5 bilingual Arabic/English RAG evaluation suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: 'offline' (deterministic, zero API cost) or 'live' (real models).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dataset.json"),
        help="Path to the versioned evaluation dataset JSON manifest.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override retrieval top-k (defaults to Settings.default_top_k).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Override minimum cosine similarity score threshold.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for the structured JSON report "
            "(defaults to eval/reports/eval_report_<mode>.json unless --no-save is set)."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip writing the JSON report to disk.",
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Print the structured JSON report to stdout instead of the Markdown summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark CLI and return a POSIX exit status."""
    _configure_utf8_console()
    args = build_parser().parse_args(argv)

    try:
        report = run_evaluation(
            dataset_path=args.dataset,
            mode=args.mode,
            top_k=args.top_k,
            min_relevance_score=args.min_score,
        )
    except (EvalDatasetError, LLMConfigurationError, LLMGenerationError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Never expose raw stack traces or environment secrets in CLI error output.
        print(
            f"Evaluation failed with an unexpected error ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1

    saved_path: Path | None = None
    if not args.no_save:
        target = args.output or Path("eval/reports") / f"eval_report_{args.mode}.json"
        saved_path = write_json_report(report, target)

    if args.json_stdout:
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        print(format_markdown_report(report))
        if saved_path is not None:
            print(f"\nStructured JSON report saved to: {saved_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
