"""
TalentSync AI - Fast Pre-Filter
Reduces 100K candidates to a manageable embedding pool by eliminating
obvious non-matches using rule-based heuristics (no embeddings needed).

Strategy:
  - Tier A (~5-15K):  AI/ML titles + relevant skills → ALWAYS embed
  - Tier B (~15-30K): Engineering background, possible hidden matches → embed
  - Tier C (rest):    Clear mismatches → skip embedding, score via heuristics only

Target: Reduce embedding load by 60-70% to stay within 5-min runtime.
"""

import logging
from typing import List, Tuple, Dict
from src.candidate_parser import CandidateProfile

logger = logging.getLogger(__name__)

# Titles that strongly signal AI/ML relevance
STRONG_AI_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "nlp engineer", "search engineer", "applied scientist",
    "research engineer", "llm engineer", "ranking engineer",
    "recommendation engineer", "senior software engineer",
    "software engineer", "backend engineer", "full stack engineer",
    "data engineer", "applied ml", "principal engineer", "staff engineer",
    "deep learning engineer", "computer vision engineer",
}

# Keywords in title that hint at technical relevance
TECH_TITLE_KEYWORDS = [
    "engineer", "scientist", "developer", "architect", "analyst",
    "researcher", "technical", "lead", "principal", "staff",
]

# Skills that are very strong signals for this JD
HIGH_VALUE_SKILLS = {
    "python", "pytorch", "tensorflow", "scikit-learn", "spark",
    "faiss", "milvus", "pinecone", "elasticsearch", "weaviate",
    "bert", "transformer", "embedding", "retrieval", "ranking",
    "machine learning", "deep learning", "nlp", "llm", "fine-tuning",
    "sentence-transformers", "xgboost", "lightgbm", "sql",
    "kafka", "airflow", "mlflow", "docker", "kubernetes",
    "vector", "rag", "langchain", "openai", "huggingface",
    "recommendation", "search", "bm25", "information retrieval",
}

# AI/ML-related industries
AI_INDUSTRIES = {
    "artificial intelligence", "machine learning", "software", "technology",
    "data", "internet", "saas", "fintech", "edtech", "healthtech",
    "e-commerce", "media", "telecommunications", "semiconductor",
    "cloud", "analytics", "research",
}


def _title_tier(title: str) -> int:
    """
    Return tier for a job title:
    0 = strong AI/ML match
    1 = technical background
    2 = unrelated
    """
    t = title.lower().strip()

    # Tier 0: directly relevant AI/ML titles
    if any(at in t for at in STRONG_AI_TITLES):
        return 0

    # Tier 1: generic technical roles
    if any(kw in t for kw in TECH_TITLE_KEYWORDS):
        return 1

    # Tier 2: clearly unrelated
    return 2


def _skill_relevance_count(skills: list) -> int:
    """Count how many high-value skills the candidate has."""
    count = 0
    for s in skills:
        name = s.get("name", "").lower()
        if any(hvs in name or name in hvs for hvs in HIGH_VALUE_SKILLS):
            count += 1
    return count


def _career_has_ai_keywords(career_history: list) -> bool:
    """Check career descriptions for AI/ML production keywords."""
    keywords = [
        "embedding", "retrieval", "vector", "ranking", "recommendation",
        "machine learning", "deep learning", "neural", "pytorch", "tensorflow",
        "model", "inference", "nlp", "search", "faiss", "transformer",
        "production ml", "mlops", "a/b test",
    ]
    for ch in career_history[:3]:  # only first 3 roles
        desc = (ch.get("description", "") + " " + ch.get("title", "")).lower()
        if sum(1 for kw in keywords if kw in desc) >= 2:
            return True
    return False


def _industry_is_tech(industry: str) -> bool:
    ind = industry.lower()
    return any(ai_ind in ind for ai_ind in AI_INDUSTRIES)


def pre_filter_candidates(
    profiles: List[CandidateProfile],
    max_embed_pool: int = 30000,
) -> Tuple[List[CandidateProfile], List[CandidateProfile]]:
    """
    Split candidates into:
      - embed_pool: candidates worth embedding (≤ max_embed_pool)
      - skip_pool: clear mismatches (get score=0 or minimal heuristic score)

    Returns (embed_pool, skip_pool)
    """
    tier0, tier1, tier2 = [], [], []

    for p in profiles:
        title_t = _title_tier(p.current_title)
        skill_count = _skill_relevance_count(p.skills)
        has_ai_career = _career_has_ai_keywords(p.career_history)
        is_tech_industry = _industry_is_tech(p.current_industry)

        # Classify into tiers
        if title_t == 0:
            # Directly relevant title
            tier0.append(p)
        elif title_t == 1 and (skill_count >= 2 or has_ai_career):
            # Technical title with some AI exposure
            tier0.append(p)
        elif title_t == 2 and skill_count >= 4 and has_ai_career:
            # Unrelated title but strong hidden AI career
            tier1.append(p)
        elif title_t == 1 and is_tech_industry:
            # Technical title in tech industry — worth checking
            tier1.append(p)
        elif skill_count >= 3:
            # Some relevant skills — include in tier1
            tier1.append(p)
        else:
            # Clear non-match
            tier2.append(p)

    logger.info(
        f"Pre-filter: Tier0={len(tier0):,} | Tier1={len(tier1):,} | Tier2(skip)={len(tier2):,}"
    )

    # Build embed pool: always include tier0, fill remaining quota with tier1
    embed_pool = tier0[:]
    remaining = max_embed_pool - len(embed_pool)
    if remaining > 0:
        embed_pool.extend(tier1[:remaining])

    # Everything else is skipped for embedding
    skip_pool = tier1[remaining:] + tier2 if remaining >= 0 else tier1 + tier2

    logger.info(
        f"Embedding pool: {len(embed_pool):,} candidates "
        f"({len(embed_pool)/len(profiles)*100:.1f}% of total)"
    )

    return embed_pool, skip_pool


def heuristic_score_skipped(profile: CandidateProfile) -> float:
    """
    Assign a minimal heuristic score to skipped (non-embedded) candidates.
    These will always rank below embedded candidates.
    """
    # Max score for skipped = 0.15 (well below any real match)
    score = 0.0

    # Small credit for relevant skills
    skill_count = _skill_relevance_count(profile.skills)
    score += min(0.05, skill_count * 0.01)

    # Small credit for being open_to_work and active
    signals = profile.signals
    if signals.get("open_to_work_flag", False):
        score += 0.02
    if profile.days_since_active <= 30:
        score += 0.02

    return min(0.15, score)
