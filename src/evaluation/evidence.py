"""Offline paired retrieval over cells extracted from the same ruled PDF tables."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib.metadata import version
from io import BytesIO
from statistics import mean

from src.parsing.generate_datasets import iter_page_tables


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inventory(pdf: bytes) -> dict:
    """Bind one-based cell addresses to the exact bytes parsed by pdfplumber."""
    rows = []
    for page, tables in iter_page_tables(BytesIO(pdf)):
        for table_num, table in enumerate(tables, 1):
            table_id = f"p{page}.t{table_num}"
            if len(table) < 2:
                raise ValueError(f"{table_id} requires a header and data rows")
            header = [name.strip() for name in table[0]]
            if not all(header) or len(set(header)) != len(header):
                raise ValueError(f"{table_id} requires distinct nonblank headers")
            for row_num, row in enumerate(table[1:], 1):
                row_id = f"{table_id}.r{row_num}"
                if len(row) != len(header):
                    raise ValueError(f"{row_id} is not rectangular")
                rows.append(
                    {
                        name: {"id": f"{row_id}.c{col}", "value": value.strip()}
                        for col, (name, value) in enumerate(zip(header, row), 1)
                    }
                )
    if not rows:
        raise ValueError("No ruled tables found in this PDF")
    return {"pdf_sha256": digest(pdf), "rows": rows}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


@dataclass(frozen=True)
class Cell:
    id: str
    keys: dict[str, str]
    column: str
    value: str


def candidates(rows: list[dict], row_keys: list[str]) -> list[Cell]:
    """Treat every populated non-key column as a possible answer."""
    if (
        not isinstance(row_keys, list)
        or not row_keys
        or not all(isinstance(k, str) and k.strip() for k in row_keys)
        or len(set(row_keys)) != len(row_keys)
    ):
        raise ValueError("row_keys requires a list of distinct column names")
    cells = []
    for row in rows:
        keys = {k: row.get(k, {}).get("value") for k in row_keys}
        if not all(keys.values()):
            row_id = next(iter(row.values()))["id"].rsplit(".", 1)[0]
            raise ValueError(f"{row_id} has missing or blank row_keys")
        for column, field in row.items():
            if column not in keys and field["value"]:
                cells.append(Cell(keys=keys, column=column, **field))
    if not cells:
        raise ValueError("No populated answer cells outside row_keys")
    return cells


def retrieve(question: str, cells: list[Cell], top_k: int, with_header: bool) -> list:
    """Score with question tokens alone. Stable sorting breaks ties in PDF order."""
    query = _tokens(question)
    hits = []
    for cell in cells:
        matched = query & _tokens(" ".join(cell.keys.values()))
        if not matched:
            continue
        matched.update(query & _tokens(cell.value))
        if with_header:
            matched.update(query & _tokens(cell.column))
        hits.append({"id": cell.id, "terms": sorted(matched)})
    hits.sort(key=lambda hit: len(hit["terms"]), reverse=True)
    return hits[:top_k]


def _validate_cases(questions: list, values: dict[str, str]) -> None:
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a non-empty questions list")
    seen = set()
    for index, case in enumerate(questions, 1):
        if not isinstance(case, dict) or not all(
            isinstance(case.get(k), str) and case[k].strip() for k in ("id", "question")
        ):
            raise ValueError(f"Question {index} requires a nonblank id and question")
        qid = case["id"]
        if qid.strip() in seen:
            raise ValueError(f"Duplicate question id {qid}")
        seen.add(qid.strip())
        if not isinstance(case.get("evidence"), list):
            raise ValueError(f"{qid} requires an evidence list")
        cited = set()
        for item in case["evidence"]:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise ValueError(f"{qid} requires cell references with id and value")
            cid = item["id"]
            if cid in cited or cid not in values:
                raise ValueError(f"{qid} has duplicate or unknown cell {cid}")
            if item.get("value") != values[cid]:
                raise ValueError(f"{qid} reference disagrees with extracted cell {cid}")
            cited.add(cid)


def evaluate(hits: list, evidence: list, values: dict[str, str]) -> dict:
    """Copy only tied highest-ranked values. Score addresses separately from values."""
    expected = {item["id"] for item in evidence}
    retrieved = {hit["id"] for hit in hits}
    best = len(hits[0]["terms"]) if hits else 0
    citations = [hit["id"] for hit in hits if len(hit["terms"]) == best]
    answers = [values[cid] for cid in citations]
    exact = Counter(answers) == Counter(item["value"] for item in evidence)
    return {
        "ranking": hits,
        "citations": citations,
        "answers": answers,
        "missing_at_k": sorted(expected - retrieved),
        "recall_at_k": len(expected & retrieved) / len(expected) if expected else None,
        "value_match": exact,
        "grounded_match": exact and set(citations) == expected,
    }


def summarize(results: list[dict]) -> dict:
    answered = [r for r in results if r["recall_at_k"] is not None]
    absent = [r for r in results if r["recall_at_k"] is None]
    return {
        "answerable": len(answered),
        "mean_recall_at_k": (
            mean(r["recall_at_k"] for r in answered) if answered else None
        ),
        "value_matches": sum(r["value_match"] for r in answered),
        "grounded_matches": sum(r["grounded_match"] for r in answered),
        "unanswerable": len(absent),
        "correct_abstentions": sum(not r["answers"] for r in absent),
    }


def audit(source: dict, cases: dict, top_k: int) -> dict:
    """Run both strategies on identical questions and source cells."""
    if top_k < 1:
        raise ValueError("top-k must be positive")
    if not isinstance(cases, dict) or cases.get("pdf_sha256") != source["pdf_sha256"]:
        raise ValueError("pdf_sha256 mismatch. Check the document and annotations")
    cells = candidates(source["rows"], cases.get("row_keys"))
    values = {cell.id: cell.value for cell in cells}
    questions = cases.get("questions")
    _validate_cases(questions, values)

    runs = {}
    for strategy, with_header in (("flat", False), ("with_header", True)):
        results = {}
        for case in questions:
            hits = retrieve(case["question"], cells, top_k, with_header)
            results[case["id"]] = evaluate(hits, case["evidence"], values)
        runs[strategy] = {
            "summary": summarize(list(results.values())),
            "results": results,
        }
    return {
        "protocol": "lexical-cell-retrieval-v1",
        "pdf_sha256": source["pdf_sha256"],
        "readers": {name: version(name) for name in ("pdfplumber", "pdfminer.six")},
        "top_k": top_k,
        "cells": [asdict(cell) for cell in cells],
        "cases": deepcopy(cases),
        "runs": runs,
    }
