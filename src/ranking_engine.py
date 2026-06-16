"""
TalentSync AI - Ranking Engine
Multi-dimensional hybrid scoring: semantic + experience + skills + behavioral + availability.
This is the core intelligence of the system.
"""

import logging
import math
import numpy as np
from typing import List, Dict, Tuple, Optional

from src.job_parser import IdealCandidateDNA, SKILL_ONTOLOGY, is_positive_title, is_negative_title
from src.candidate_parser import CandidateProfile
from src.behavioral_scoring import compute_behavioral_score, compute_availability_score
from src.honeypot_detector import compute_honeypot_penalty

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Final Score Weights (Task 1)
# ─────────────────────────────────────────────────────────────────────────────
WEIGHTS = {
    "semantic": 0.40,
    "production_ai": 0.20,
    "skills": 0.15,
    "trajectory": 0.10,
    "behavioral": 0.10,
    "culture": 0.05,
}


class RankedCandidate:
    """A candidate with all scoring components computed."""

    def __init__(
        self,
        profile: CandidateProfile,
        semantic_score: float,
        production_ai_score: float,
        skills_score: float,
        trajectory_score: float,
        behavioral_score: float,
        culture_fit_score: float,
        penalty: float,
        penalty_flags: List[str],
    ):
        self.profile = profile
        self.candidate_id = profile.candidate_id

        self.semantic_score = semantic_score
        self.production_ai_score = production_ai_score
        self.skills_score = skills_score
        self.trajectory_score = trajectory_score
        self.behavioral_score = behavioral_score
        self.culture_fit_score = culture_fit_score
        self.penalty = penalty
        self.penalty_flags = penalty_flags

        self.raw_score = self._compute_raw_score()
        self.final_score = max(0.0, self.raw_score - penalty)

    def _compute_raw_score(self) -> float:
        return (
            WEIGHTS["semantic"] * self.semantic_score
            + WEIGHTS["production_ai"] * self.production_ai_score
            + WEIGHTS["skills"] * self.skills_score
            + WEIGHTS["trajectory"] * self.trajectory_score
            + WEIGHTS["behavioral"] * self.behavioral_score
            + WEIGHTS["culture"] * self.culture_fit_score
        )

    def score_breakdown(self) -> Dict[str, float]:
        return {
            "final_score": round(self.final_score, 4),
            "semantic": round(self.semantic_score, 4),
            "production_ai": round(self.production_ai_score, 4),
            "skills": round(self.skills_score, 4),
            "trajectory": round(self.trajectory_score, 4),
            "behavioral": round(self.behavioral_score, 4),
            "culture_fit": round(self.culture_fit_score, 4),
            "penalty": round(self.penalty, 4),
            "raw_score": round(self.raw_score, 4),
        }


def rerank_top_candidates(top_candidates: List[RankedCandidate], dna: IdealCandidateDNA) -> List[RankedCandidate]:
    """
    Deeper evaluation of the top 200 candidates to reorder them, ensuring the absolute best
    candidates appear in the top 10 (NDCG@10 optimization).
    """
    for rc in top_candidates:
        p = rc.profile
        deep_fit_score = 0.0
        
        # 1. Strict YOE fit (5-9 years)
        yoe = p.years_of_experience
        if 5.0 <= yoe <= 9.0:
            deep_fit_score += 0.3
        elif 4.0 <= yoe < 5.0 or 9.0 < yoe <= 10.0:
            deep_fit_score += 0.15
        elif yoe < 3.0 or yoe > 12.0:
            deep_fit_score -= 0.2
            
        # 2. Production AI evidence
        if p.has_production_ai:
            deep_fit_score += 0.3
            
        # 3. Retrieval/Ranking Experience
        deep_fit_score += p.skills_match_score * 0.2
        
        # 4. Behavioral Availability
        notice = p.signals.get("notice_period_days", 90) or 90
        if notice <= 30:
            deep_fit_score += 0.15
        elif notice <= 60:
            deep_fit_score += 0.05
        elif notice > 90:
            deep_fit_score -= 0.1
            
        if p.days_since_active <= 30:
            deep_fit_score += 0.1
        elif p.days_since_active > 90:
            deep_fit_score -= 0.1
            
        resp_rate = p.signals.get("recruiter_response_rate", 0.0) or 0.0
        if resp_rate >= 0.5:
            deep_fit_score += 0.1
            
        # Update final score to incorporate deep_fit_score for the top 200
        rc.final_score = rc.final_score + deep_fit_score
        
    # Sort again by final score descending
    top_candidates.sort(key=lambda x: x.final_score, reverse=True)
    return top_candidates


def rank_candidates(
    profiles: List[CandidateProfile],
    semantic_scores: Dict[str, float],
    dna: IdealCandidateDNA,
    top_n: int = 100,
) -> List[RankedCandidate]:
    """
    Apply the full hybrid ranking model to a list of candidate profiles.
    
    Two-pass architecture:
      1. Score and rank all profiles using the hybrid formula.
      2. Take top 200 candidates and perform a deeper reranking pass.
      3. Return the top N candidates.
    """
    ranked = []

    for profile in profiles:
        cid = profile.candidate_id

        # Semantic score (from FAISS retrieval)
        sem_score = float(semantic_scores.get(cid, 0.0))

        # Honeypot penalty
        penalty, penalty_flags = compute_honeypot_penalty(profile)

        ranked_candidate = RankedCandidate(
            profile=profile,
            semantic_score=sem_score,
            production_ai_score=profile.production_ai_score,
            skills_score=profile.skills_match_score,
            trajectory_score=profile.career_trajectory_score,
            behavioral_score=compute_behavioral_score(profile.signals, profile.days_since_active),
            culture_fit_score=profile.culture_product_fit_score,
            penalty=penalty,
            penalty_flags=penalty_flags,
        )
        ranked.append(ranked_candidate)

    # First-pass sort by final score descending
    ranked.sort(key=lambda x: x.final_score, reverse=True)

    # Second-pass reranking on top 200 candidates
    rerank_pool = ranked[:200]
    remaining = ranked[200:]
    
    reranked_pool = rerank_top_candidates(rerank_pool, dna)
    
    # Recombine (top 200 are reranked, rest remain below)
    all_ranked = reranked_pool + remaining

    return all_ranked[:top_n]


def normalize_scores(ranked: List[RankedCandidate]) -> List[RankedCandidate]:
    """
    Normalize final scores to [0, 1] range using min-max scaling.
    Preserves relative ordering while ensuring clean output.
    """
    if not ranked:
        return ranked

    scores = [r.final_score for r in ranked]
    min_s = min(scores)
    max_s = max(scores)

    if max_s == min_s:
        for r in ranked:
            r.final_score = 1.0
        return ranked

    for r in ranked:
        r.final_score = (r.final_score - min_s) / (max_s - min_s)

    # Rescale to [0.05, 0.99] for more realistic output
    for r in ranked:
        r.final_score = 0.05 + r.final_score * 0.94

    return ranked
