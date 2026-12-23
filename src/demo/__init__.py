"""A synthetic table lookup using local PDF extraction and the project scorer."""

import csv
import json
import re
from importlib.resources import as_file, files

import pandas as pd

from src.evaluation.auto_score import auto_score
from src.parsing.generate_datasets import iter_page_tables


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(question, fragments):
    """Select the first row with the largest positive token overlap."""
    query = tokens(question)
    best = None
    best_terms = set()
    for fragment in fragments:
        row_text = " ".join(fragment["header"] + fragment["cells"])
        matched = query & tokens(row_text)
        if len(matched) > len(best_terms):
            best, best_terms = fragment, matched
    return best, sorted(best_terms)


def demo_trace():
    """Build the evidence and answers from the bundled document and questions."""
    resources = files(__package__)
    document = resources.joinpath("depot-ledger.pdf")
    fragments = []
    with as_file(document) as pdf:
        for page, tables in iter_page_tables(pdf, (0, 1)):
            for table_number, table in enumerate(tables, start=1):
                for row_number, cells in enumerate(table[1:], start=1):
                    fragments.append(
                        {
                            "id": f"p{page}.t{table_number}.r{row_number}",
                            "header": table[0],
                            "cells": cells,
                        }
                    )

    results = []
    with resources.joinpath("questions.csv").open(encoding="utf-8", newline="") as bank:
        for question in csv.DictReader(bank):
            row, matched = retrieve(question["question"], fragments)
            answer = row["cells"][row["header"].index("Accepted units")] if row else ""
            result = {
                **question,
                "retrieved_id": row["id"] if row else None,
                "matched_terms": matched,
                "model_answer": answer,
            }
            result["heuristic_score"] = auto_score(pd.Series(result))
            results.append(result)

    return {
        "demo": "Synthetic depot ledger",
        "source": document.name,
        "retrieval": "Top one by distinct query terms shared with the header and row",
        "answering": "Copy the Accepted units cell from the retrieved row",
        "scoring": "Project heuristic (auto_score)",
        "fragments": fragments,
        "results": results,
    }


def print_demo(as_json=False):
    trace = demo_trace()
    if as_json:
        print(json.dumps(trace, indent=2))
        return

    print(f"{trace['demo']} ({trace['source']})")
    print(
        "Local PDF tables (pdfplumber) → demo word match and cell lookup → project auto_score"
    )
    for fragment in trace["fragments"]:
        fields = [
            f"{name}={value}"
            for name, value in zip(fragment["header"], fragment["cells"])
        ]
        print(f"  {fragment['id']}  " + " | ".join(fields))
    for result in trace["results"]:
        print(f"\n{result['id']}  {result['question']}")
        print(
            f"  {result['retrieved_id']} matched [{', '.join(result['matched_terms'])}]"
        )
        print(
            f"  Extracted {result['model_answer']} | Reference {result['ground_truth']}"
            f" | Heuristic score {result['heuristic_score']}"
        )
