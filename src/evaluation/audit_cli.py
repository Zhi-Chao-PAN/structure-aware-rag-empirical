"""CLI for inspecting PDF cells and replaying paired retrieval traces."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

from src.evaluation.evidence import audit, digest, inventory


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pdf", type=Path, help="Local ruled-table PDF")
    parser.add_argument("--cases", type=Path, help="Question and evidence JSON")
    parser.add_argument(
        "--top-k", type=int, default=2, help="Retrieval depth (default 2)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--inventory", action="store_true", help="Print PDF cells as JSON"
    )
    mode.add_argument("--json", action="store_true", help="Print full trace as JSON")
    mode.add_argument("--verify", type=Path, help="Recompute and compare a saved trace")


def _summary(trace: dict) -> None:
    k = trace["top_k"]
    print(f"{trace['source']} | lexical cell retrieval | k={k}")
    print("Values and citations are checked separately. See --json for rankings.")
    for name, run in trace["runs"].items():
        s = run["summary"]
        recall = s["mean_recall_at_k"]
        label = "n/a" if recall is None else f"{recall:.1%}"
        print(
            f"\n{name} | recall@{k} {label} | values {s['value_matches']}/{s['answerable']}"
            f" | grounded {s['grounded_matches']}/{s['answerable']}"
            f" | abstentions {s['correct_abstentions']}/{s['unanswerable']}"
        )
        for qid, result in run["results"].items():
            answer = ", ".join(
                f"{cid}={val}"
                for cid, val in zip(result["citations"], result["answers"])
            )
            status = "match" if result["grounded_match"] else "miss"
            if result["value_match"] and status == "miss":
                status = "value only"
            print(f"  {qid}  {status:<10}  {answer or 'abstain'}")


def run(args: argparse.Namespace) -> None:
    assets = files("src.demo")
    if args.inventory and args.cases:
        raise ValueError("--inventory reads only the PDF. Omit --cases")
    if not args.inventory and bool(args.pdf) != bool(args.cases):
        raise ValueError("Supply both --pdf and --cases, or use --inventory")
    pdf = args.pdf or assets.joinpath("receipts.pdf")
    source = inventory(pdf.read_bytes())
    if args.inventory:
        print(json.dumps(source, indent=2, ensure_ascii=False))
        return

    bank = args.cases or assets.joinpath("receipts.json")
    data = bank.read_bytes()
    trace = audit(source, json.loads(data.decode("utf-8-sig")), args.top_k)
    trace["cases_sha256"] = digest(data)
    trace["source"] = "Local PDF" if args.pdf else "Synthetic depot receipts"
    rendered = json.dumps(trace, indent=2, ensure_ascii=False, sort_keys=True)
    if args.verify:
        if rendered != args.verify.read_text(encoding="utf-8").strip():
            raise ValueError(
                "Trace mismatch. Check input bytes, top-k, reader versions and trace contents"
            )
        print(f"Verified {trace['source']} trace at k={args.top_k}")
    elif args.json:
        print(rendered)
    else:
        _summary(trace)
