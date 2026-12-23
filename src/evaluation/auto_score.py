import pandas as pd
import re
import os
import argparse
import logging
import sys
from collections import Counter
from typing import List

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

INPUT_FILE = "experiments/comparison_results.csv"
OUTPUT_FILE = "experiments/scored_results.csv"


def normalize_text(text: str) -> str:
    """
    Lowercase answers, drop reasoning blocks and keep missing scalars blank.
    """
    if not isinstance(text, str):
        return "" if pd.isna(text) else str(text).lower().strip()

    # Remove <think> blocks if present (DeepSeek style)
    text = re.sub(
        r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.IGNORECASE
    )

    return text.lower().strip()


def extract_numbers(text: str) -> List[str]:
    """
    Extract numbers from text, handling commas and decimals.
    Returns a list of normalized number strings (digits and optional dot).
    """
    # Pattern to match numbers:
    # 1. digits with optional commas and decimals (e.g., 1,234.56)
    # 2. explicit notation like 60.9B is harder without a library,
    #    so we blindly extract the numeric part "60.9" which is a minimal requirement.

    # Matches: 123 | 1,234 | 1.23 | 1,234.56
    matches = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)

    # Normalize: remove commas
    cleaned = [m.replace(",", "") for m in matches]
    return cleaned


def check_number_match(gt_nums: List[str], ans_text: str) -> float:
    """
    Check if all ground truth numbers appear in the answer.
    """
    if not gt_nums:
        return 0.0

    # One observed occurrence can support at most one reference occurrence.
    common = Counter(gt_nums) & Counter(extract_numbers(ans_text))
    hits = sum(common.values())

    if hits == len(gt_nums):
        return 1.0
    elif hits > 0:
        return 0.5
    return 0.0


def check_text_match(gt: str, ans: str) -> float:
    """
    Check for text match using word boundaries to avoid 'No' matching 'Not'.
    """
    # Tokenize by non-alphanumeric
    gt_tokens = set(re.split(r"\W+", gt))
    ans_tokens = set(re.split(r"\W+", ans))

    # Filter empty
    gt_tokens = {t for t in gt_tokens if t}
    ans_tokens = {t for t in ans_tokens if t}

    if not gt_tokens:
        return 0.0

    # Check if critical GT keywords match
    common = gt_tokens.intersection(ans_tokens)

    # Logic: If GT is "Yes", Ans should likely contain "Yes".
    # If GT is "60 million", and we are here, numbers failed or weren't present.

    if len(common) == len(gt_tokens):
        return 1.0
    elif len(common) > 0:
        return 0.5
    return 0.0


def auto_score(row: pd.Series) -> float:
    """
    Heuristic number/token overlap only; not a final correctness judgment.
    """
    ans = normalize_text(row["model_answer"])
    gt = normalize_text(row["ground_truth"])

    if not ans or not gt or ans == "error" or ans.startswith("error:"):
        return 0.0
    gt_nums = extract_numbers(gt)
    if gt_nums:
        return check_number_match(gt_nums, ans)
    return check_text_match(gt, ans)


def main():
    parser = argparse.ArgumentParser(description="Auto-Scorer for RAG Results")
    parser.add_argument("--input", default=INPUT_FILE, help="Path to input CSV")
    parser.add_argument("--output", default=OUTPUT_FILE, help="Path to output CSV")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        logger.error(f"❌ Input file not found: {args.input}")
        return 2

    logger.info(f"📂 Loading results from {args.input}...")
    # Preserve identifiers, leading zeros and literal strings such as "NA".
    try:
        df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as error:
        logger.error("Cannot read results: %s", error)
        return 2

    logger.info("🤖 Running Auto-Grader...")
    required = {"model_answer", "ground_truth"}
    if not required.issubset(df.columns) or df.empty:
        logger.error("Input requires non-empty model_answer and ground_truth columns")
        return 2
    if df["ground_truth"].str.strip().eq("").any():
        logger.error("Every row needs a nonblank ground_truth")
        return 2
    # Preserve any manually adjudicated score. Never promote overlap to a grade.
    df["heuristic_score"] = df.apply(auto_score, axis=1)
    df["review_status"] = "required"

    df.to_csv(args.output, index=False)
    logger.info(f"✅ Scored results saved to: {args.output}")
    logger.info(
        "👉 Action: Open this file and verify the scores manually! Auto-graders are imperfect."
    )


if __name__ == "__main__":
    sys.exit(main())
