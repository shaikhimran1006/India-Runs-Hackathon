"""
TalentSync AI - Data Loader
Efficiently loads and validates the candidate JSONL dataset.
Supports streaming for large files to stay within RAM limits.
"""

import json
import logging
from pathlib import Path
from typing import Generator, List, Optional
from datetime import datetime

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


def stream_candidates(filepath: str | Path, max_records: Optional[int] = None) -> Generator[dict, None, None]:
    """
    Stream candidates from a JSONL file one-by-one.
    Memory-efficient for 100k+ records.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Candidate file not found: {filepath}")

    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
                count += 1
                if max_records and count >= max_records:
                    break
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed JSON line: {e}")


def load_candidates(filepath: str | Path, max_records: Optional[int] = None, show_progress: bool = True) -> List[dict]:
    """
    Load all candidates into memory as a list of dicts.
    Uses streaming internally but collects results.
    """
    filepath = Path(filepath)
    candidates = []

    # Count lines for progress bar
    if show_progress:
        logger.info(f"Loading candidates from {filepath}...")

    with tqdm(
        stream_candidates(filepath, max_records),
        desc="Loading candidates",
        unit=" candidates",
        disable=not show_progress,
        total=max_records,
    ) as pbar:
        for candidate in pbar:
            candidates.append(candidate)

    logger.info(f"Loaded {len(candidates):,} candidates.")
    return candidates


def load_job_description(filepath: str | Path) -> str:
    """Load job description markdown file."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Job description not found: {filepath}")
    return filepath.read_text(encoding="utf-8")


def get_candidate_count(filepath: str | Path) -> int:
    """Count total candidates without loading all into memory."""
    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def extract_safe_field(candidate: dict, *keys, default=None):
    """Safely traverse nested dict keys."""
    obj = candidate
    for key in keys:
        if isinstance(obj, dict):
            obj = obj.get(key, default)
        else:
            return default
    return obj if obj is not None else default


def parse_date_safe(date_str: Optional[str]) -> Optional[datetime]:
    """Parse date string safely, returning None on failure."""
    if not date_str:
        return None
    try:
        return datetime.fromisoformat(str(date_str))
    except (ValueError, TypeError):
        return None


def flatten_candidate_for_display(candidate: dict) -> dict:
    """Flatten a candidate dict for tabular display."""
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])

    return {
        "candidate_id": candidate.get("candidate_id", ""),
        "name": profile.get("anonymized_name", ""),
        "headline": profile.get("headline", ""),
        "title": profile.get("current_title", ""),
        "company": profile.get("current_company", ""),
        "years_exp": profile.get("years_of_experience", 0),
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "summary": profile.get("summary", ""),
        "skills_count": len(skills),
        "open_to_work": signals.get("open_to_work_flag", False),
        "response_rate": signals.get("recruiter_response_rate", 0),
        "github_score": signals.get("github_activity_score", -1),
        "notice_days": signals.get("notice_period_days", 90),
        "last_active": signals.get("last_active_date", ""),
        "profile_completeness": signals.get("profile_completeness_score", 0),
    }
