"""
TalentSync AI - Submission Generator
Validates and writes the final submission.csv with all required fields.
"""

import logging
import csv
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.ranking_engine import RankedCandidate

logger = logging.getLogger(__name__)

CANDIDATE_ID_PATTERN = re.compile(r"^CAND_\d{7}$")


def validate_submission(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate submission DataFrame against hackathon rules.

    Returns:
        (is_valid, list_of_errors)
    """
    errors = []

    # Check columns
    required_cols = {"candidate_id", "rank", "score", "reasoning"}
    missing = required_cols - set(df.columns)
    if missing:
        errors.append(f"Missing columns: {missing}")
        return False, errors

    # Exactly 100 rows
    if len(df) != 100:
        errors.append(f"Must have exactly 100 rows, got {len(df)}")

    # Unique candidate IDs
    if df["candidate_id"].nunique() != len(df):
        dupes = df[df["candidate_id"].duplicated()]["candidate_id"].tolist()
        errors.append(f"Duplicate candidate IDs: {dupes[:5]}")

    # Ranks 1-100
    expected_ranks = set(range(1, 101))
    actual_ranks = set(df["rank"].tolist())
    if actual_ranks != expected_ranks:
        errors.append(f"Ranks must be exactly 1-100. Got: {sorted(actual_ranks)[:10]}...")

    # Valid candidate ID format
    invalid_ids = [cid for cid in df["candidate_id"] if not CANDIDATE_ID_PATTERN.match(str(cid))]
    if invalid_ids:
        errors.append(f"Invalid candidate ID format: {invalid_ids[:5]}")

    # Scores must be descending
    scores = df.sort_values("rank")["score"].tolist()
    for i in range(len(scores) - 1):
        if scores[i] < scores[i + 1]:
            errors.append(f"Scores not strictly descending at rank {i+1}: {scores[i]:.4f} < {scores[i+1]:.4f}")
            break

    # Reasoning must be non-empty
    empty_reasoning = df[df["reasoning"].isna() | (df["reasoning"].str.strip() == "")]
    if len(empty_reasoning) > 0:
        errors.append(f"{len(empty_reasoning)} candidates have empty reasoning")

    # Reasoning must be unique (Task 8: no duplicate templates)
    if df["reasoning"].nunique() != len(df):
        duplicate_count = len(df) - df["reasoning"].nunique()
        errors.append(f"Duplicate reasoning templates detected: {duplicate_count} duplicates exist")

    return len(errors) == 0, errors


def generate_submission(
    ranked_candidates: List[RankedCandidate],
    reasonings: List[str],
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Build and write submission.csv from ranked candidates + reasoning.

    Args:
        ranked_candidates: top 100 RankedCandidate objects, sorted descending
        reasonings: reasoning strings corresponding to each candidate
        output_path: path to write the CSV

    Returns:
        submission DataFrame
    """
    assert len(ranked_candidates) == 100, f"Need exactly 100 candidates, got {len(ranked_candidates)}"
    assert len(reasonings) == len(ranked_candidates), "Mismatch between candidates and reasonings"

    # Ensure scores are strictly decreasing
    # If tied scores, add tiny epsilon to ensure strict ordering
    scores = [rc.final_score for rc in ranked_candidates]
    for i in range(1, len(scores)):
        if scores[i] >= scores[i - 1]:
            scores[i] = scores[i - 1] - 1e-6
        scores[i] = max(0.0, scores[i])

    rows = []
    for rank_idx, (rc, reasoning, score) in enumerate(
        zip(ranked_candidates, reasonings, scores), start=1
    ):
        rows.append({
            "candidate_id": rc.candidate_id,
            "rank": rank_idx,
            "score": round(max(0.0, score), 4),
            "reasoning": reasoning.strip().replace("\n", " "),
        })

    df = pd.DataFrame(rows)

    # Validate
    is_valid, errors = validate_submission(df)
    if not is_valid:
        for err in errors:
            logger.error(f"Validation error: {err}")
        # Try to auto-fix minor issues before raising
        if len(df) != 100:
            raise ValueError(f"Cannot generate valid submission: {errors}")
    else:
        logger.info(f"[OK] Submission validation passed: 100 rows, valid IDs, decreasing scores")

    # Write to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(output_path), index=False, encoding="utf-8", quoting=csv.QUOTE_NONNUMERIC)
    logger.info(f"[OK] Submission written to {output_path}")

    return df


def print_submission_summary(df: pd.DataFrame) -> None:
    """Print a nice summary table of the top 10 ranked candidates."""
    print("\n" + "=" * 80)
    print("TalentSync AI -- TOP 10 RANKED CANDIDATES")
    print("=" * 80)
    top10 = df.head(10)
    for _, row in top10.iterrows():
        print(f"  Rank {row['rank']:3d}  |  {row['candidate_id']}  |  "
              f"Score: {row['score']:.4f}")
        print(f"         {row['reasoning'][:90]}...")
        print()
    print("=" * 80)
    print(f"Full submission: {len(df)} candidates written to submission.csv")
    print("=" * 80 + "\n")
