"""Exercise the real CLI in a temporary checkout containing only synthetic inputs."""

import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


FIXTURES = Path(__file__).parent / "fixtures"
OFFLINE_CLI = """
import runpy
import sys

def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise AssertionError("Unexpected network access during offline CLI test")

sys.addaudithook(deny_network)
runpy.run_module("src.main", run_name="__main__", alter_sys=True)
"""


class FirstRunCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        checkout = Path(__file__).resolve().parents[1]
        shutil.copyfile(checkout / "pyproject.toml", self.root / "pyproject.toml")
        for directory in ("src", "config"):
            shutil.copytree(
                checkout / directory,
                self.root / directory,
                ignore=shutil.ignore_patterns("__pycache__"),
            )

    def cli(self, *args, use_site_packages=False, cwd=None):
        site_flag = "-s" if use_site_packages else "-S"
        return subprocess.run(
            [sys.executable, "-B", site_flag, "-c", OFFLINE_CLI, *args],
            cwd=cwd or self.root,
            env={
                "HOME": str(self.root),
                "PYTHONPATH": str(self.root),
                "PYTHONUTF8": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )

    def test_help_lists_the_workflow_without_runtime_dependencies(self):
        result = self.cli("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        for command in ("verify", "parse", "experiment", "score", "viz"):
            self.assertRegex(result.stdout, rf"\b{command}\b")
        for alias in ("viz", "visualize"):
            result = self.cli(alias, "--help")
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("--output", result.stdout)

    def test_missing_extras_fail_before_parsing_or_model_setup(self):
        for directory in ("data/parsed/pypdf", "data/parsed/llamaparse"):
            path = self.root / directory
            path.mkdir(parents=True)
            (path / "parsed.md").write_text("Synthetic 17")
        benchmark = self.root / "data/benchmark"
        benchmark.mkdir()
        (benchmark / "golden_dataset.csv").write_text(
            "id,question,ground_truth,question_type\n1,Count?,17,numeric\n"
        )
        results = self.root / "experiments"
        results.mkdir()
        (results / "scored_results.csv").write_text("score,pipeline\n1,local\n")
        for args, extra in (
            (("verify",), "experiment"),
            (("experiment", "--safe"), "experiment"),
            (("parse", "--with-llamaparse"), "experiment"),
            (("viz",), "plots"),
        ):
            with self.subTest(command=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(f"pip install '.[{extra}]'", result.stdout)
                self.assertNotIn("Traceback", result.stdout)
        self.assertFalse((self.root / "logs").exists())
        self.assertFalse((self.root / "data/raw_pdfs").exists())

    def test_offline_parse_requires_cached_pdf(self):
        result = self.cli("parse", "--offline")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nvidia_2024_10k.pdf", result.stdout)

        result = self.cli("parse", "--offline", "--with-llamaparse")
        self.assertEqual(result.returncode, 2, result.stdout)

    @unittest.skipUnless(
        find_spec("pypdf") and find_spec("pdfplumber"),
        "Install the local PDF readers from requirements-ci.txt",
    )
    def test_offline_parse_writes_local_markdown(self):
        raw = self.root / "data/raw_pdfs/nvidia_2024_10k.pdf"
        raw.parent.mkdir(parents=True)
        # The 36-page fixture shares one synthetic table across all benchmark pages.
        shutil.copyfile(FIXTURES / "synthetic-table.pdf", raw)
        result = self.cli("parse", "--offline", use_site_packages=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        parsed = self.root / "data/parsed"
        baseline = parsed / "pypdf/parsed.md"
        tables = parsed / "pdfplumber/parsed.md"
        self.assertIn("Indigo", baseline.read_text())
        self.assertEqual(tables.read_text().count("| Indigo | 17 |"), 3)
        baseline.write_text(" \n")
        result = self.cli("parse", use_site_packages=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Indigo", baseline.read_text())
        self.assertFalse((parsed / "llamaparse/parsed.md").exists())

    @unittest.skipUnless(find_spec("pandas"), "Install pandas from requirements-ci.txt")
    def test_score_reads_checkout_results_when_launched_elsewhere(self):
        with tempfile.TemporaryDirectory() as caller:
            for root, answer in ((self.root, "17"), (Path(caller), "999")):
                results = root / "experiments"
                results.mkdir()
                (results / "comparison_results.csv").write_text(
                    f"model_answer,ground_truth\n{answer},17\n", encoding="utf-8"
                )

            missing = self.cli("viz", cwd=caller)
            self.assertNotEqual(missing.returncode, 0, missing.stdout)
            scored = self.root / "experiments/scored_results.csv"
            self.assertIn(str(scored.resolve()), missing.stdout)

            result = self.cli("score", cwd=caller, use_site_packages=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            with scored.open(encoding="utf-8") as stream:
                self.assertEqual(next(csv.DictReader(stream))["model_answer"], "17")
            self.assertFalse((Path(caller) / "experiments/scored_results.csv").exists())

    def test_experiment_reports_missing_or_empty_inputs_before_model_setup(self):
        benchmark = self.root / "data/benchmark/golden_dataset.csv"
        baseline = self.root / "data/parsed/pypdf/parsed.md"
        structured = self.root / "data/parsed/llamaparse/parsed.md"
        result = self.cli("experiment", "--safe")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(".[experiment]", result.stdout)
        for path in (benchmark, baseline, structured):
            self.assertIn(str(path.relative_to(self.root)), result.stdout)

        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(
            "id,question,ground_truth,question_type\n1,Count?,17,numeric\n"
        )
        baseline.parent.mkdir(parents=True)
        baseline.write_text("Synthetic total 17\n")
        structured.parent.mkdir(parents=True)
        structured.touch()
        result = self.cli("experiment", "--safe")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(str(structured.relative_to(self.root)), result.stdout)
        self.assertNotIn(str(baseline.relative_to(self.root)), result.stdout)
        self.assertIn("structure-rag parse --with-llamaparse", result.stdout)
        self.assertFalse((self.root / "logs/experiment.log").exists())

        structured.write_text("| Item | Count |\n| --- | --- |\n| Indigo | 17 |\n")
        for contents, diagnostic in (
            ("id,question\n1,Count?\n", "ground_truth"),
            ("id,question,ground_truth,question_type\n", "no question rows"),
        ):
            with self.subTest(diagnostic=diagnostic):
                benchmark.write_text(contents)
                result = self.cli("experiment", "--safe")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(str(benchmark.relative_to(self.root)), result.stdout)
                self.assertIn(diagnostic, result.stdout.lower())
                self.assertFalse((self.root / "logs/experiment.log").exists())


if __name__ == "__main__":
    unittest.main()
