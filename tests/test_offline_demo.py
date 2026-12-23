"""Recalculate the synthetic demo from its four labeled source rows."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase


def run_demo(*args):
    checkout = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as work:
        # The installed CLI dependencies are available, but network calls must fail.
        (Path(work) / "sitecustomize.py").write_text(
            "import sys\n"
            "def guard(event, args):\n"
            "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:\n"
            "        raise AssertionError(event)\n"
            "sys.addaudithook(guard)\n",
            encoding="utf-8",
        )
        return subprocess.run(
            [sys.executable, "-B", "-s", "-m", "src.main", "demo", *args],
            cwd=work,
            env={"HOME": work, "PYTHONPATH": os.pathsep.join([work, str(checkout)])},
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        ).stdout


class OfflineDemo(TestCase):
    def test_replay_and_recalculate_from_the_source_rows(self):
        first = run_demo("--json")
        self.assertEqual(run_demo("--json"), first)
        summary = run_demo()
        self.assertIn("Synthetic depot ledger", summary)
        trace = json.loads(first)
        self.assertEqual(trace["source"], "depot-ledger.pdf")
        rows = trace["fragments"]
        self.assertEqual(
            [(row["id"], row["cells"]) for row in rows],
            [
                ("p1.t1.r1", ["North", "Cedar", "12"]),
                ("p1.t1.r2", ["North", "Flint", "7"]),
                ("p2.t1.r1", ["South", "Cedar", "21"]),
                ("p2.t1.r2", ["South", "Flint", "18"]),
            ],
        )
        for row in rows:
            self.assertEqual(row["header"], ["Depot", "Part", "Accepted units"])

        cases = [
            (["p1.t1.r1"], {"12"}, 1),
            (["p2.t1.r2"], {"18"}, 1),
            (["p1.t1.r1", "p1.t1.r2"], {"12", "7"}, 0.5),
        ]
        self.assertEqual(
            [result["id"] for result in trace["results"]], ["Q1", "Q2", "Q3"]
        )
        for result, (expected_ties, expected_values, expected_score) in zip(
            trace["results"], cases
        ):
            with self.subTest(question=result["question"]):
                query = set(re.findall("[a-z0-9]+", result["question"].lower()))
                overlaps = []
                for row in rows:
                    words = " ".join(row["header"] + row["cells"]).lower()
                    overlaps.append(query.intersection(re.findall("[a-z0-9]+", words)))
                maximum = max(map(len, overlaps))
                tied = [i for i, terms in enumerate(overlaps) if len(terms) == maximum]
                self.assertEqual([rows[i]["id"] for i in tied], expected_ties)
                chosen = tied[0]
                self.assertEqual(result["retrieved_id"], rows[chosen]["id"])
                self.assertEqual(result["matched_terms"], sorted(overlaps[chosen]))

                answer = rows[chosen]["cells"][2]
                self.assertEqual(result["model_answer"], answer)
                self.assertEqual(
                    set(re.findall(r"\d+", result["ground_truth"])), expected_values
                )
                # Each fixture expects one or two integers and the answer is one cell.
                earned = len(expected_values.intersection({answer})) / len(
                    expected_values
                )
                self.assertEqual(earned, expected_score)
                self.assertEqual(result["heuristic_score"], earned)
                self.assertIn(
                    f"Extracted {answer} | Reference {result['ground_truth']}"
                    f" | Heuristic score {earned}",
                    summary,
                )
