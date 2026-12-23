"""
Structure-Aware RAG - Main Entry Point

Provides a unified CLI for the entire project lifecycle:
1. Parse Documents
2. Run Experiments
3. Score Results
4. Visualize

Usage:
    python -m src.main --help
    python -m src.main parse --offline
"""

import argparse
import asyncio
import logging
import subprocess
import sys
from pathlib import Path

from src import __version__
from src.parsing.generate_datasets import add_parse_arguments
from src.runtime import PROJECT_ROOT, require_extra

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("rag-cli")
RESULTS_DIR = PROJECT_ROOT / "experiments"


def run_parse_command(args):
    """Wrapper for document parsing."""
    logger.info("📄 Starting Document Parsing Pipeline...")
    try:
        from src.parsing.generate_datasets import main as parse_main

        parse_main(offline=args.offline, with_llamaparse=args.with_llamaparse)
    except Exception as e:
        logger.error(f"Parsing Failed: {e}")
        sys.exit(1)


def run_experiment_command(args):
    """Wrapper for running experiments."""
    logger.info("🧪 Starting RAG Comparison Experiment...")
    try:
        from src.experiments.run_comparison import run_experiment

        asyncio.run(
            run_experiment(
                safe=args.safe,
                concurrency=args.concurrency,
                no_checkpoint=args.no_checkpoint,
                limit=args.limit,
            )
        )
    except Exception as e:
        logger.error(f"Experiment Failed: {e}")
        sys.exit(1)


def run_score_command(args):
    """Wrapper for auto-scoring."""
    logger.info("✅ Starting Auto-Scoring...")
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluation.auto_score",
                "--input",
                args.input,
                "--output",
                args.output,
            ],
            check=True,
        )
    except Exception as e:
        logger.error(f"Scoring Failed: {e}")
        sys.exit(1)


def run_viz_command(args):
    """Wrapper for visualization."""
    logger.info("📊 Generating Visualizations...")
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"Reviewed scores not found: {args.input}")
        require_extra("plots", "matplotlib", "seaborn")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluation.visualize",
                "--input",
                args.input,
                "--output",
                args.output,
            ],
            check=True,
        )
    except Exception as e:
        logger.error(f"Visualization Failed: {e}")
        sys.exit(1)


def run_verify_command(args):
    """Run hardware verification checks."""
    logger.info("🕵️ Verifying Environment...")
    try:
        require_extra("experiment", "psutil", "torch")
        import platform
        import psutil

        print(f"\n{'='*50}\n  System Information\n{'='*50}")
        print(f"  OS: {platform.system()} {platform.release()}")
        print(f"  Python: {sys.version.split()[0]}")

        # CPU
        import multiprocessing

        print(f"  CPU Cores: {multiprocessing.cpu_count()}")
        mem = psutil.virtual_memory()
        print(f"  RAM: {mem.available / 1024**3:.1f}GB / {mem.total / 1024**3:.1f}GB")

        # PyTorch
        import torch

        print(f"\n{'='*50}\n  PyTorch & GPU\n{'='*50}")
        print(f"  Torch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✅ CUDA: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"  VRAM: {props.total_memory / 1024**3:.1f} GB")
        else:
            print("  ⚠️ CUDA Not Available")

    except Exception as e:
        logger.error(f"Verify Failed: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Structure-Aware RAG: Scientific Toolbelt",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Check hardware compatibility")
    demo_parser = subparsers.add_parser(
        "demo", help="Trace an offline lookup on a synthetic PDF"
    )
    demo_parser.add_argument(
        "--json", action="store_true", help="Print the trace as JSON"
    )
    from src.evaluation.audit_cli import add_arguments

    add_arguments(
        subparsers.add_parser(
            "audit", help="Compare and replay offline PDF cell retrieval"
        )
    )
    parse_parser = subparsers.add_parser("parse", help="Parse the benchmark PDF")
    add_parse_arguments(parse_parser)

    exp_parser = subparsers.add_parser(
        "experiment", help="Run the RAG comparison experiment"
    )
    exp_parser.add_argument(
        "--safe", action="store_true", help="Run in Safe Mode (1 worker, low memory)"
    )
    exp_parser.add_argument(
        "--concurrency", type=int, default=2, help="Number of concurrent queries"
    )
    exp_parser.add_argument(
        "--no-checkpoint", action="store_true", help="Disable incremental saving"
    )
    exp_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions for quick testing",
    )

    score_parser = subparsers.add_parser("score", help="Score experiment results")
    score_parser.add_argument(
        "--input",
        type=Path,
        default=RESULTS_DIR / "comparison_results.csv",
        help="Comparison CSV (default: the workspace experiments directory)",
    )
    score_parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "scored_results.csv",
        help="Scored CSV (default: the workspace experiments directory)",
    )

    viz_parser = subparsers.add_parser(
        "viz", aliases=["visualize"], help="Generate plots from reviewed scores"
    )
    viz_parser.add_argument(
        "--input",
        type=Path,
        default=RESULTS_DIR / "scored_results.csv",
        help="Reviewed CSV (default: the workspace experiments directory)",
    )
    viz_parser.add_argument("--output", default="report", help="Plot output directory")

    args = parser.parse_args()

    if args.command == "demo":
        from src.demo import print_demo

        print_demo(as_json=args.json)
    elif args.command == "audit":
        from src.evaluation.audit_cli import run

        try:
            run(args)
        except Exception as exc:
            parser.exit(2, f"Audit failed: {exc}\n")
    elif args.command == "experiment":
        run_experiment_command(args)
    elif args.command == "parse":
        run_parse_command(args)
    elif args.command == "score":
        run_score_command(args)
    elif args.command in ("viz", "visualize"):
        run_viz_command(args)
    elif args.command == "verify":
        run_verify_command(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
