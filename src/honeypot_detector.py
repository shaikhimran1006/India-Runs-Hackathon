"""
TalentSync AI - Honeypot Detector
Identifies trap/fake candidates that poison the ranking.
Applies graduated penalties based on detected anomaly severity.
"""

import logging
from typing import Tuple, List

from src.job_parser import (
    is_negative_title, is_positive_title,
    CONSULTING_COMPANIES, NEGATIVE_TITLES
)

logger = logging.getLogger(__name__)

# Penalties (subtract from final score)
PENALTY_SEVERE = 0.50    # Clearly a trap candidate
PENALTY_HIGH = 0.35      # Strong mismatch signals
PENALTY_MEDIUM = 0.20    # Moderate concerns
PENALTY_LOW = 0.10       # Minor flags
PENALTY_NONE = 0.0


from src.data_loader import parse_date_safe
from src.candidate_parser import REFERENCE_DATE

def compute_honeypot_penalty(candidate_profile) -> Tuple[float, List[str]]:
    """
    Analyze a CandidateProfile for honeypot / trap signals.

    Returns:
        penalty: float (0-0.5), subtracted from final score
        reasons: list of human-readable flag descriptions
    """
    penalty = 0.0
    flags = []

    profile = candidate_profile.profile
    career = candidate_profile.career_history
    skills = candidate_profile.skills
    signals = candidate_profile.signals

    title = candidate_profile.current_title
    yoe = candidate_profile.years_of_experience
    total_months = candidate_profile.total_career_months

    # ── TRAP 1: Clear title mismatch / Non-engineering title with AI-heavy list ──
    if is_negative_title(title):
        ai_role_months = candidate_profile.ai_role_months
        if ai_role_months < 12:
            penalty += PENALTY_SEVERE
            flags.append(f"Current title '{title}' is unrelated to AI/ML role")
        else:
            penalty += PENALTY_LOW
            flags.append(f"Current title '{title}' conflicts with AI career history")

    # ── TRAP 2: Keyword stuffing (e.g. Marketing Manager with many AI skills) ──
    ai_skill_keywords = [
        "embedding", "vector", "llm", "gpt", "rag", "langchain", "fine-tuning",
        "transformer", "bert", "faiss", "pinecone", "weaviate", "semantic search",
        "machine learning", "deep learning", "neural network", "pytorch", "tensorflow",
    ]
    ai_skills_count = sum(
        1 for s in skills
        if any(kw in s.get("name", "").lower() for kw in ai_skill_keywords)
    )
    if is_negative_title(title) and ai_skills_count >= 6:
        penalty += PENALTY_SEVERE
        flags.append(f"Keyword stuffing: {title} profile listing {ai_skills_count} AI skills")
    elif ai_skills_count >= 8 and candidate_profile.ai_role_months < 12:
        penalty += PENALTY_HIGH
        flags.append(f"{ai_skills_count} AI keywords in skills with <12 months AI career experience")

    # ── TRAP 3: Mismatch (Non-engineering title + AI-heavy skill list) ────
    ai_clusters = ["embeddings", "vector_search", "llm_nlp", "retrieval_ranking"]
    has_ai_cluster_score = any(candidate_profile.cluster_scores.get(c, 0) > 0.4 for c in ai_clusters)
    if is_negative_title(title) and has_ai_cluster_score:
        penalty += PENALTY_SEVERE
        flags.append(f"Mismatch: Non-engineering title '{title}' with AI-heavy skill profile")

    # ── TRAP 4: Impossible timeline (claimed years exceeds company span) ──
    for ch in career:
        s_date = parse_date_safe(ch.get("start_date"))
        e_date = parse_date_safe(ch.get("end_date")) or REFERENCE_DATE
        if s_date and e_date:
            calendar_months = (e_date.year - s_date.year) * 12 + (e_date.month - s_date.month) + 1
            claimed_months = ch.get("duration_months", 0) or 0
            if claimed_months > calendar_months * 1.5 + 6:
                penalty += PENALTY_SEVERE
                flags.append(
                    f"Impossible timeline: claimed {claimed_months}mo at "
                    f"{ch.get('company')} which only spanned {calendar_months}mo"
                )

    # ── TRAP 5: Unrealistic skill duration (Skill usage > career duration) ──
    career_limit_months = max(total_months, int(yoe * 12))
    unrealistic_skills = []
    for s in skills:
        s_months = s.get("duration_months", 0) or 0
        if career_limit_months > 0 and s_months > career_limit_months + 12:
            unrealistic_skills.append(f"{s.get('name')} ({s_months}mo)")
            
    if unrealistic_skills:
        penalty += PENALTY_HIGH
        flags.append(f"Unrealistic skill duration: {', '.join(unrealistic_skills[:3])} exceeds career length ({career_limit_months}mo)")

    # ── TRAP 6: Experience year inflation ──
    claimed_months = yoe * 12
    if total_months > 0 and claimed_months > total_months * 1.5:
        penalty += PENALTY_LOW
        flags.append(f"Claimed {yoe:.1f} years but career history only shows {total_months / 12:.1f} years")

    # ── TRAP 7: Pure consulting / services company background ──
    if candidate_profile.consulting_only:
        penalty += PENALTY_LOW
        flags.append("Entire career at IT services/consulting firms")

    # ── TRAP 8: Suspicious profile completeness vs skill count ──
    completeness = signals.get("profile_completeness_score", 0) or 0
    if len(skills) >= 15 and completeness < 40:
        penalty += PENALTY_LOW
        flags.append(f"Suspicious: {len(skills)} skills listed but only {completeness:.0f}% profile completeness")

    # ── TRAP 9: Recent AI hobby projects only (no pre-LLM ML experience) ──
    recent_only_keywords = ["chatgpt", "langchain", "openai api", "gpt-4", "chatbot using", "ai assistant"]
    desc_combined = " ".join(ch.get("description", "").lower() for ch in career)
    hobby_count = sum(1 for kw in recent_only_keywords if kw in desc_combined)
    if hobby_count >= 2 and candidate_profile.ai_role_months < 24:
        penalty += PENALTY_LOW
        flags.append("AI experience primarily from recent LLM tools/demos, not production ML")

    # ── TRAP 10: Expert rating in everything (unrealistic) ──
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) >= 10:
        penalty += PENALTY_LOW
        flags.append(f"{len(expert_skills)} skills rated 'expert' — likely inflated self-assessment")

    # Cap total penalty to SEVERE (0.50)
    penalty = min(penalty, PENALTY_SEVERE)

    return round(penalty, 4), flags


def compute_quality_score(candidate_profile, penalty: float) -> float:
    """
    Candidate quality score = 1 - penalty.
    High quality = few/no red flags.
    """
    return max(0.0, 1.0 - penalty)
