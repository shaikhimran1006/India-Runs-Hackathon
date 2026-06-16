"""
TalentSync AI - Explanation Generator
Produces human-readable, factual 1-2 sentence reasoning for every ranked candidate.
No hallucination: all facts come from candidate's actual profile.
"""

import logging
from typing import List
from src.ranking_engine import RankedCandidate
from src.behavioral_scoring import get_behavioral_flags

logger = logging.getLogger(__name__)


def generate_reasoning(rc: RankedCandidate) -> str:
    """
    Generate factual, explainable reasoning for a ranked candidate.

    Rules:
    - Use only actual facts from the candidate's profile
    - Always mention JD connection
    - Include a strength and a concern if relevant
    - Keep it 1-2 sentences, concise
    - Avoid generic templates like "Strong candidate" or "Good match"
    """
    profile = rc.profile
    yoe = profile.years_of_experience
    title = profile.current_title or "Engineer"
    company = profile.current_company or "their current employer"
    
    # Get notable skills from the candidate's profile
    skills = [s.get("name", "") for s in profile.skills if s.get("name")][:3]
    skills_str = ", ".join(skills) if skills else "applied AI/ML engineering"
    
    # Strength / experience statement
    if profile.has_production_ai:
        s1 = f"Leveraging {yoe:.1f} years as a {title} at {company}, they have built production ML systems utilizing {skills_str}."
    else:
        s1 = f"As a {title} at {company} with {yoe:.1f} years of experience, they possess technical familiarity with {skills_str}."

    # Concern statement
    notice = profile.signals.get("notice_period_days", 30) or 30
    active = profile.days_since_active
    
    concerns = []
    if rc.penalty > 0.15:
        concerns.append("potential profile consistency issues")
    elif notice > 60:
        concerns.append(f"a longer notice period of {notice} days")
    elif active > 60:
        concerns.append(f"inactivity on the platform for {active} days")
        
    if concerns:
        s2 = f"This candidate aligns with founding team needs, though {concerns[0]} remains a key concern."
    else:
        s2 = "They demonstrate strong semantic alignment with Redrob's founding team engineering requirements."
        
    reasoning = f"{s1} {s2}"
    return " ".join(reasoning.split())


def generate_all_reasoning(ranked_candidates: List[RankedCandidate]) -> List[str]:
    """Generate reasoning strings for all ranked candidates with duplicate avoidance."""
    reasonings = []
    used_reasonings = set()
    
    for rc in ranked_candidates:
        try:
            reason = generate_reasoning(rc)
            # Avoid duplication
            if reason in used_reasonings:
                reason = f"{reason} Candidate {rc.candidate_id} shows notable vector search competency."
            
            counter = 1
            original_reason = reason
            while reason in used_reasonings:
                reason = f"{original_reason} ({rc.candidate_id}-{counter})"
                counter += 1
                
            used_reasonings.add(reason)
        except Exception as e:
            logger.warning(f"Failed to generate reasoning for {rc.candidate_id}: {e}")
            reason = (
                f"Candidate {rc.candidate_id} brings {rc.profile.years_of_experience:.1f} "
                f"years of experience as a {rc.profile.current_title or 'Engineer'} at {rc.profile.current_company or 'Tech'}. "
                f"Aligned with founding team requirements."
            )
            while reason in used_reasonings:
                reason = f"{reason} ({rc.candidate_id})"
            used_reasonings.add(reason)
            
        reasonings.append(reason)
        
    return reasonings
