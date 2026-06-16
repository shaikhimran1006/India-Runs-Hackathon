"""
TalentSync AI - Candidate Parser
Transforms raw candidate JSON into a rich, unified candidate representation
suitable for semantic embedding and multi-dimensional scoring.
"""

import logging
from datetime import datetime, date
from typing import List, Dict, Optional, Tuple

from src.job_parser import (
    SKILL_ONTOLOGY, CONSULTING_COMPANIES,
    is_negative_title, is_positive_title, is_consulting_only
)

logger = logging.getLogger(__name__)

REFERENCE_DATE = datetime(2026, 6, 15)


# ─────────────────────────────────────────────────────────────────────────────
# Candidate Representation
# ─────────────────────────────────────────────────────────────────────────────

class CandidateProfile:
    """
    Unified candidate representation with all signals pre-computed.
    """

    def __init__(self, raw: dict):
        self.raw = raw
        self.candidate_id: str = raw.get("candidate_id", "")

        # Sub-documents
        self.profile: dict = raw.get("profile", {})
        self.career_history: list = raw.get("career_history", [])
        self.education: list = raw.get("education", [])
        self.skills: list = raw.get("skills", [])
        self.certifications: list = raw.get("certifications", [])
        self.signals: dict = raw.get("redrob_signals", {})

        # ── Core profile fields ──────────────────────────────────────
        self.headline: str = self.profile.get("headline", "")
        self.summary: str = self.profile.get("summary", "")
        self.current_title: str = self.profile.get("current_title", "")
        self.current_company: str = self.profile.get("current_company", "")
        self.current_industry: str = self.profile.get("current_industry", "")
        self.current_company_size: str = self.profile.get("current_company_size", "")
        self.location: str = self.profile.get("location", "")
        self.country: str = self.profile.get("country", "")
        self.years_of_experience: float = float(self.profile.get("years_of_experience", 0) or 0)

        # ── Derived attributes ────────────────────────────────────────
        self.skill_names: List[str] = [s.get("name", "") for s in self.skills if s.get("name")]
        self.skill_map: Dict[str, dict] = {s.get("name", "").lower(): s for s in self.skills}

        # ── Career metadata ───────────────────────────────────────────
        self.total_career_months: int = self._compute_total_career_months()
        self.ai_role_months: int = self._compute_ai_role_months()
        self.has_production_ai: bool = self._detect_production_ai()
        self.career_at_product_companies: bool = self._has_product_company_experience()
        self.consulting_only: bool = is_consulting_only(self.career_history)

        # ── Skill intelligence ────────────────────────────────────────
        self.cluster_scores: Dict[str, float] = self._compute_cluster_scores()
        self.has_honeypot_skills: bool = self._detect_honeypot_skills()

        # ── Tasks 1 & 2 & 3 Derived Scores ──────────────────────────
        self.production_ai_score: float = self._compute_production_ai_score()
        self.skills_match_score: float = self._compute_skills_match_score()
        self.career_trajectory_score: float = self._compute_career_trajectory_score()
        self.culture_product_fit_score: float = self._compute_culture_product_fit_score()

        # ── Behavioral signals ────────────────────────────────────────
        self.days_since_active: int = self._days_since_active()

        # ── Embedding text ────────────────────────────────────────────
        self.embedding_text: str = self._build_embedding_text()

    # ─── Career Analysis ─────────────────────────────────────────────────

    def _compute_total_career_months(self) -> int:
        """Sum all career role durations."""
        return sum(
            ch.get("duration_months", 0) or 0
            for ch in self.career_history
        )

    def _compute_ai_role_months(self) -> int:
        """Count months spent in AI/ML/data engineering roles."""
        ai_keywords = [
            "ai", "ml", "machine learning", "data scientist", "data science",
            "nlp", "search", "ranking", "recommendation", "backend", "software",
            "engineer", "developer", "research", "applied", "embedding",
        ]
        months = 0
        for ch in self.career_history:
            title = ch.get("title", "").lower()
            desc = ch.get("description", "").lower()
            if any(kw in title for kw in ai_keywords):
                months += ch.get("duration_months", 0) or 0
            elif any(kw in desc for kw in ["embedding", "retrieval", "vector", "ranking", "ml model", "pytorch", "tensorflow"]):
                months += (ch.get("duration_months", 0) or 0) // 2  # partial credit
        return months

    def _detect_production_ai(self) -> bool:
        """Detect if candidate has real production AI/ML deployment experience."""
        production_keywords = [
            "production", "deployed", "real users", "at scale", "live system",
            "serving", "inference", "api", "shipped", "launched", "mlops",
            "monitoring", "a/b test", "embedding", "retrieval", "ranking",
            "vector", "search engine", "recommendation",
        ]
        for ch in self.career_history:
            desc = ch.get("description", "").lower()
            title = ch.get("title", "").lower()
            # Must be in a relevant role
            if any(t in title for t in ["ai", "ml", "engineer", "scientist", "data", "search"]):
                if any(kw in desc for kw in production_keywords):
                    return True
        return False

    def _has_product_company_experience(self) -> bool:
        """Check if candidate worked at product companies (not only consulting)."""
        for ch in self.career_history:
            company = ch.get("company", "").lower()
            industry = ch.get("industry", "").lower()
            if not any(firm in company for firm in CONSULTING_COMPANIES):
                if "it services" not in industry and "consulting" not in industry:
                    return True
        return False

    # ─── Skill Analysis ───────────────────────────────────────────────────

    def _compute_cluster_scores(self) -> Dict[str, float]:
        """Score each skill cluster based on candidate's skills + career descriptions."""
        skills_text = " ".join(self.skill_names).lower()

        # Also include career descriptions for context
        career_text = " ".join(
            ch.get("description", "") + " " + ch.get("title", "")
            for ch in self.career_history
        ).lower()

        combined = skills_text + " " + career_text
        cluster_scores = {}

        for cluster, keywords in SKILL_ONTOLOGY.items():
            matched = sum(1 for kw in keywords if kw in combined)
            cluster_scores[cluster] = min(1.0, matched / max(len(keywords) * 0.2, 1))

        return cluster_scores

    def _detect_honeypot_skills(self) -> bool:
        """
        Detect suspicious/impossible skill patterns (honeypot candidates).
        - Skill duration > career duration
        - Many 'expert' AI skills with no AI career history
        - Mismatched title vs skills
        """
        # Check 1: Skill duration exceeds total career
        total_skill_months = sum(
            s.get("duration_months", 0) or 0
            for s in self.skills
        )
        if self.total_career_months > 0 and total_skill_months > self.total_career_months * 3:
            return True

        # Check 2: Expert AI skills + no AI career context
        expert_ai_skills = [
            s for s in self.skills
            if s.get("proficiency") == "expert"
            and any(kw in s.get("name", "").lower()
                    for kw in ["embedding", "vector", "llm", "transformer", "rag"])
        ]
        if len(expert_ai_skills) >= 3 and self.ai_role_months < 6:
            return True

        # Check 3: Clearly unrelated title with AI skills stuffed in
        if is_negative_title(self.current_title):
            ai_keyword_skills = [
                s for s in self.skills
                if any(kw in s.get("name", "").lower()
                       for kw in ["ai", "machine learning", "deep learning", "llm", "gpt"])
            ]
            if len(ai_keyword_skills) >= 5:
                return True  # AI keyword stuffing

        return False

    # ─── Behavioral Signals ───────────────────────────────────────────────

    def _days_since_active(self) -> int:
        """Compute days since last active on platform."""
        last_active_str = self.signals.get("last_active_date", "")
        if not last_active_str:
            return 365  # assume stale
        try:
            last_active = datetime.fromisoformat(str(last_active_str))
            delta = REFERENCE_DATE - last_active
            return max(0, delta.days)
        except (ValueError, TypeError):
            return 180  # conservative default

    # ─── Embedding Text Builder ───────────────────────────────────────────

    def _build_embedding_text(self) -> str:
        """
        Build a concise, high-signal text for semantic embedding.
        IMPORTANT: Kept short (<=600 chars) for fast CPU inference.
        Priority order: title > skills > career titles > summary snippet
        """
        parts = []

        # 1. Current title + headline (highest signal, always first)
        if self.current_title:
            parts.append(self.current_title)
        if self.headline:
            parts.append(self.headline)

        # 2. Top skills (names only — most discriminative)
        skill_names = [s.get("name", "") for s in self.skills if s.get("name")]
        if skill_names:
            parts.append("Skills: " + ", ".join(skill_names[:15]))

        # 3. Career role titles + company (context without long descriptions)
        career_titles = []
        for ch in self.career_history[:5]:
            t = ch.get("title", "")
            c = ch.get("company", "")
            if t:
                career_titles.append(f"{t} at {c}")
        if career_titles:
            parts.append("Experience: " + "; ".join(career_titles))

        # 4. Summary snippet (first 200 chars only)
        if self.summary:
            parts.append(self.summary[:200])

        # 5. Key career description keywords (first job desc, truncated)
        if self.career_history:
            first_desc = self.career_history[0].get("description", "")
            if first_desc:
                parts.append(first_desc[:150])

        text = " ".join(parts)
        # Hard cap at 600 characters to ensure fast tokenization
        return text[:600]

    def _compute_production_ai_score(self) -> float:
        """
        Score representing production AI deployment experience (0-1).
        Rewards shipping systems, production deployment, infrastructure, ML pipelines, and retrieval.
        """
        score = 0.0
        
        # Base on years of experience in AI roles
        ai_years = self.ai_role_months / 12.0
        score += min(0.3, (ai_years / 5.0) * 0.3)  # Up to 0.3 for 5 years
        
        if self.has_production_ai:
            score += 0.4
            
        # Text analysis on profile summary & career history descriptions
        career_desc_text = " ".join([ch.get("description", "") for ch in self.career_history]).lower()
        summary_text = self.summary.lower()
        combined_text = summary_text + " " + career_desc_text
        
        production_keywords = [
            "shipped", "deployed", "production", "infrastructure", "pipeline", 
            "retrieval system", "at scale", "serving", "inference api", "real users",
            "monitoring", "a/b test", "latency optimization"
        ]
        
        matched_kws = sum(1 for kw in production_keywords if kw in combined_text)
        score += min(0.3, matched_kws * 0.05)
        
        return float(min(1.0, max(0.0, score)))

    def _compute_skills_match_score(self) -> float:
        """
        Score representing retrieval/ranking skill match (0-1).
        Tuned to Task 2 must-haves.
        """
        # Exact list of must-haves from Task 2
        must_haves = [
            "embeddings", "vector search", "faiss", "milvus", "pinecone",
            "elasticsearch", "opensearch", "retrieval", "ranking",
            "recommendation", "llm systems", "ml deployment"
        ]
        
        # Check both skills array and text descriptions
        skills_lower = [s.lower() for s in self.skill_names]
        career_desc_text = " ".join([ch.get("description", "") for ch in self.career_history]).lower()
        summary_text = self.summary.lower()
        combined_text = summary_text + " " + career_desc_text
        
        match_count = 0
        for mh in must_haves:
            # Check skill list
            if any(mh in s or s in mh for s in skills_lower):
                match_count += 1
            # Check career descriptions
            elif mh in combined_text:
                match_count += 0.5  # partial credit for text mentions
                
        # Normalize
        if match_count >= 5:
            return 1.0
        elif match_count >= 3:
            return 0.8
        elif match_count >= 1:
            return 0.4
        return 0.0

    def _compute_career_trajectory_score(self) -> float:
        """
        Score representing career trajectory (0-1).
        Checks current title, engineering history vs marketing/ops, and career progression.
        """
        score = 0.5  # default baseline
        
        title_lower = self.current_title.lower()
        
        # Check positive/tech title
        if is_positive_title(self.current_title):
            score += 0.2
            if "senior" in title_lower or "lead" in title_lower or "principal" in title_lower or "staff" in title_lower:
                score += 0.1
        elif is_negative_title(self.current_title):
            score -= 0.4  # severe penalty for marketing/operations current role
            
        # Analyze career history roles
        tech_roles = 0
        non_tech_roles = 0
        for ch in self.career_history:
            ch_title = ch.get("title", "")
            if is_positive_title(ch_title):
                tech_roles += 1
            elif is_negative_title(ch_title):
                non_tech_roles += 1
                
        if tech_roles > 0:
            score += min(0.2, tech_roles * 0.05)
        if non_tech_roles > 0:
            score -= min(0.3, non_tech_roles * 0.1)
            
        # Career progression check (longer average tenure is good, hopper is bad)
        if len(self.career_history) > 0:
            avg_tenure = self.total_career_months / len(self.career_history)
            if avg_tenure >= 24:
                score += 0.1
            elif avg_tenure < 12:
                score -= 0.1  # title hopper/unstable
                
        # Total engineering/AI context months check
        if self.ai_role_months > 48:
            score += 0.1
            
        return float(min(1.0, max(0.0, score)))

    def _compute_culture_product_fit_score(self) -> float:
        """
        Score representing culture / product fit (0-1).
        Checks startup experience, product companies, and owning systems end-to-end.
        """
        score = 0.2  # baseline
        
        # 1. Product vs consulting
        if self.career_at_product_companies:
            score += 0.3
        if self.consulting_only:
            score -= 0.2
            
        # 2. Startup experience text search
        summary_text = self.summary.lower()
        career_desc_text = " ".join([ch.get("description", "") for ch in self.career_history]).lower()
        combined_text = summary_text + " " + career_desc_text
        
        startup_keywords = ["startup", "founding", "series a", "series b", "early-stage", "co-founder"]
        if any(kw in combined_text for kw in startup_keywords):
            score += 0.3
            
        # 3. Owning systems end-to-end
        ownership_keywords = ["end-to-end", "owned", "designed and built", "lead engineer", "architected", "sole developer"]
        if any(kw in combined_text for kw in ownership_keywords):
            score += 0.2
            
        return float(min(1.0, max(0.0, score)))


def build_candidate_profiles(candidates: List[dict], show_progress: bool = True) -> List[CandidateProfile]:
    """Build CandidateProfile objects from raw dicts."""
    from tqdm import tqdm
    profiles = []
    for c in tqdm(candidates, desc="Building profiles", disable=not show_progress):
        try:
            profiles.append(CandidateProfile(c))
        except Exception as e:
            logger.warning(f"Failed to build profile for {c.get('candidate_id', '?')}: {e}")
    return profiles
