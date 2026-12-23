"""
Data Parsing Pipeline

Compares multiple PDF parsing methods for financial document extraction:
- PyPDF2: Baseline unstructured text extraction
- pdfplumber: Open-source with table detection
- LlamaParse: State-of-the-art structure-aware parsing (API-based)

Author: Zhichao Pan
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__ in (None, ""):  # Support direct execution of this script.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import data_config
from src.inputs import has_text
from src.runtime import PROJECT_ROOT, require_extra

logger = logging.getLogger(__name__)


def get_file_hash(filepath: Path) -> str:
    """Calculate SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def save_file(path: Path, data: bytes) -> None:
    """Publish only complete files so interrupted writes can be retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def download_pdf(*, offline: bool = False) -> Path:
    """Use the configured report on disk, or download it when permitted."""
    path = PROJECT_ROOT / data_config.RAW_DIR / data_config.PDF_FILENAME

    if path.is_file():
        logger.info(f"✅ PDF exists at {path}")
        # Verify hash
        current_hash = get_file_hash(path)
        if hasattr(data_config, "PDF_EXPECTED_HASH") and data_config.PDF_EXPECTED_HASH:
            if current_hash != data_config.PDF_EXPECTED_HASH:
                logger.warning(
                    f"⚠️ Hash mismatch! Expected {data_config.PDF_EXPECTED_HASH}, got {current_hash}"
                )
                logger.warning(
                    "   The file may be corrupted or replaced. Proceeding with caution."
                )
            else:
                logger.info("✅ Hash verified.")
        else:
            logger.info(
                f"ℹ️ File Hash: {current_hash} (Add to config/data_config.py to enforce)"
            )
        return path

    if offline:
        raise FileNotFoundError(f"Offline parsing requires a local PDF at {path}")

    import requests

    logger.info(f"⬇️ Downloading {data_config.PDF_FILENAME}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(data_config.PDF_URL, headers=headers, timeout=60)
    response.raise_for_status()
    save_file(path, response.content)
    logger.info(f"✅ Download complete. File hash: {get_file_hash(path)}")
    return path


def output_file(method: str) -> Path:
    return PROJECT_ROOT / data_config.PARSED_DIR / method / "parsed.md"


def run_pypdf(pdf_path: Path) -> None:
    """Run PyPDF baseline extraction."""
    output_path = output_file("pypdf")
    if has_text(output_path):
        logger.info("⏩ PyPDF output exists. Skipping.")
        return

    import pypdf

    logger.info("🏃 Running PyPDF (Baseline)...")
    text = "# PyPDF Baseline Output\n\n"
    reader = pypdf.PdfReader(pdf_path)

    for i in data_config.TARGET_PAGES:
        text += f"## Page {i+1}\n\n"
        text += reader.pages[i].extract_text() + "\n\n"
        text += "---\n\n"

    save_file(output_path, text.encode("utf-8"))
    logger.info(f"✅ Saved to {output_path}")


def iter_page_tables(
    pdf_path: Path | BytesIO, page_indices: Iterable[int] | None = None
) -> Iterator[tuple[int, list[list[list[str]]]]]:
    """Yield one-based page numbers and tables for all pages or zero-based indices."""
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        if page_indices is None:
            page_indices = range(len(pdf.pages))
        for index in page_indices:
            tables = []
            for table in pdf.pages[index].extract_tables() or []:
                rows = [
                    [str(cell).replace("\n", " ") if cell else "" for cell in row]
                    for row in table
                ]
                tables.append(rows)
            yield index + 1, tables


def run_pdfplumber(pdf_path: Path) -> None:
    """Run pdfplumber table extraction."""
    output_path = output_file("pdfplumber")
    if has_text(output_path):
        logger.info("⏩ pdfplumber output exists. Skipping.")
        return

    logger.info("🏃 Running pdfplumber (Open Source)...")
    text = "# pdfplumber Output\n\n"

    for page_number, tables in iter_page_tables(pdf_path, data_config.TARGET_PAGES):
        text += f"## Page {page_number}\n\n"
        for rows in tables:
            if rows:
                header = "| " + " | ".join(rows[0]) + " |"
                separator = "| " + " | ".join(["---"] * len(rows[0])) + " |"
                body = "\n".join("| " + " | ".join(row) + " |" for row in rows[1:])
                text += f"\n{header}\n{separator}\n{body}\n\n"

        text += "\n*(Raw text extraction skipped for clarity)*\n"
        text += "---\n\n"

    save_file(output_path, text.encode("utf-8"))
    logger.info(f"✅ Saved to {output_path}")


def run_llamaparse(pdf_path: Path) -> None:
    """Run LlamaParse SOTA extraction."""
    output_path = output_file("llamaparse")
    if has_text(output_path):
        logger.info("⏩ LlamaParse output exists. Skipping.")
        return

    from dotenv import load_dotenv
    from llama_parse import LlamaParse
    from pypdf import PdfReader, PdfWriter
    import nest_asyncio

    load_dotenv(PROJECT_ROOT / ".env")
    nest_asyncio.apply()

    logger.info("🏃 Running LlamaParse (SOTA)...")

    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key or "PLACEHOLDER" in api_key:
        raise ValueError("LLAMA_CLOUD_API_KEY missing or invalid in .env")

    reader = PdfReader(pdf_path)
    selected = PdfWriter()
    for page_number in data_config.TARGET_PAGES:
        if not 0 <= page_number < len(reader.pages):
            raise ValueError(f"Configured page index {page_number} is outside the PDF")
        # Links and article threads can reference pages beyond the selected range.
        selected.add_page(reader.pages[page_number], excluded_keys=("/Annots", "/B"))
    if not len(selected.pages):
        raise ValueError("At least one target page is required for LlamaParse")

    with TemporaryDirectory() as staging:
        subset = Path(staging) / "selected-pages.pdf"
        selected.write(str(subset))
        logger.warning(
            "Uploading the %d selected pages to LlamaCloud", len(selected.pages)
        )
        parser = LlamaParse(api_key=api_key, result_type="markdown", verbose=True)
        documents = parser.load_data(str(subset))
    if not any(doc.text.strip() for doc in documents):
        raise ValueError("LlamaParse returned no Markdown for the configured pages")
    text = "# LlamaParse SOTA Output\n\n"
    for doc in documents:
        text += doc.text + "\n\n---\n\n"

    save_file(output_path, text.encode("utf-8"))
    logger.info(f"✅ Saved to {output_path}")


def add_parse_arguments(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--offline",
        action="store_true",
        help="Use the configured PDF on disk and run only the local parsers",
    )
    modes.add_argument(
        "--with-llamaparse",
        action="store_true",
        help="Also upload the selected report pages to LlamaCloud for Markdown extraction",
    )


def main(*, offline: bool = False, with_llamaparse: bool = False) -> None:
    """Parse the configured report. Cloud extraction requires explicit opt-in."""
    if offline and with_llamaparse:
        raise ValueError("Offline parsing cannot use LlamaParse")
    if with_llamaparse:
        require_extra("experiment", "llama_parse", "dotenv", "nest_asyncio")
    pdf_path = download_pdf(offline=offline)
    run_pypdf(pdf_path)
    run_pdfplumber(pdf_path)
    if with_llamaparse:
        run_llamaparse(pdf_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse the configured PDF into Markdown"
    )
    add_parse_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    try:
        main(offline=args.offline, with_llamaparse=args.with_llamaparse)
    except Exception as exc:
        parser.exit(1, f"Parsing failed: {exc}\n")
