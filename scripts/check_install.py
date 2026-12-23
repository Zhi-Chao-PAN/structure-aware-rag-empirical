"""Check the default installation from outside the source tree in a fresh venv."""

from importlib.metadata import distribution
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import src


def main():
    package = distribution("structure-aware-rag")
    if package.version != src.__version__:
        raise RuntimeError("CLI and distribution versions disagree")
    for module in ("torch", "transformers", "llama_index", "llama_parse", "matplotlib"):
        if find_spec(module) is not None:
            raise RuntimeError(f"Unexpected optional module in default venv: {module}")

    with TemporaryDirectory() as work:

        def cli(*args, expected=0):
            run = subprocess.run(
                ["structure-rag", *args],
                cwd=work,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if run.returncode != expected:
                raise RuntimeError(f"{args} returned {run.returncode}: {run.stderr}")
            return run.stdout if not expected else run.stderr

        if cli("--version").strip() != f"structure-rag {package.version}":
            raise RuntimeError("Incorrect console script version")
        demo = json.loads(cli("demo", "--json"))
        if [q["heuristic_score"] for q in demo["results"]] != [1.0, 1.0, 0.5]:
            raise RuntimeError("Unexpected synthetic demonstration scores")
        trace = cli("audit", "--json")
        saved = Path(work) / "trace.json"
        saved.write_text(trace, encoding="utf-8")
        cli("audit", "--verify", str(saved))
        for command in (
            ("verify",),
            ("experiment", "--safe"),
            ("parse", "--with-llamaparse"),
        ):
            error = cli(*command, expected=1)
            if ".[experiment]" not in error or "Traceback" in error:
                raise RuntimeError(f"Missing installation guidance: {error}")

    print(f"Default install {package.version} passed CLI and resource checks")


if __name__ == "__main__":
    main()
