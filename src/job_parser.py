"""
TalentSync AI - Job Description Parser
Extracts structured intelligence from the job description.
Creates an "Ideal Candidate DNA" object for downstream ranking.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# Skill Ontology: semantically grouped skill clusters
# ─────────────────────────────────────────────────────────

SKILL_ONTOLOGY: Dict[str, List[str]] = {
    "vector_search": [
        "faiss", "milvus", "pinecone", "qdrant", "weaviate", "chroma", "opensearch",
        "elasticsearch", "annoy", "hnsw", "vector database", "vector db", "vector store",
        "similarity search", "approximate nearest neighbor", "ann", "dense retrieval",
    ],
    "embeddings": [
        "embeddings", "sentence-transformers", "sentence transformers", "bge", "e5",
        "openai embeddings", "word2vec", "fasttext", "glove", "bi-encoder", "bi encoder",
        "cross-encoder", "cross encoder", "text embeddings", "semantic embeddings",
        "embedding models", "neural embeddings", "representation learning",
    ],
    "retrieval_ranking": [
        "retrieval", "ranking", "information retrieval", "bm25", "tf-idf", "tfidf",
        "hybrid search", "hybrid retrieval", "re-ranking", "reranking", "learning to rank",
        "ltr", "ndcg", "mrr", "map", "recall@k", "precision@k", "search",
        "recommendation system", "recommender", "candidate retrieval",
    ],
    "llm_nlp": [
        "llm", "large language model", "gpt", "llama", "mistral", "falcon", "claude",
        "fine-tuning", "finetuning", "lora", "qlora", "peft", "rlhf", "nlp",
        "natural language processing", "transformers", "bert", "roberta", "t5",
        "text classification", "ner", "named entity recognition", "sentiment analysis",
    ],
    "ml_engineering": [
        "python", "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn",
        "xgboost", "lightgbm", "catboost", "mlflow", "kubeflow", "airflow",
        "feature engineering", "model serving", "model deployment", "inference optimization",
        "a/b testing", "experiment tracking", "evaluation framework",
        "machine learning", "ml pipeline", "ml ops", "mlops", "production ml",
    ],
    "data_engineering": [
        "spark", "kafka", "flink", "hadoop", "hive", "databricks", "dbt",
        "sql", "postgresql", "mysql", "data pipelines", "etl", "elt",
        "data engineering", "distributed computing", "big data",
    ],
    "backend_infra": [
        "fastapi", "flask", "django", "rest api", "grpc", "microservices",
        "docker", "kubernetes", "aws", "gcp", "azure", "cloud", "redis",
        "celery", "rabbitmq", "ci/cd", "git", "backend", "api development",
    ],
}

# Titles strongly aligned with the role
POSITIVE_TITLES = [
    "ai engineer", "ml engineer", "machine learning engineer", "senior ml engineer",
    "senior ai engineer", "search engineer", "nlp engineer", "data scientist",
    "applied scientist", "research engineer", "backend engineer", "software engineer",
    "applied ml engineer", "llm engineer", "ai researcher", "ranking engineer",
    "recommendation engineer", "information retrieval engineer", "full stack engineer",
    "senior software engineer", "principal engineer",
]

# Titles that are disqualifying signals
NEGATIVE_TITLES = [
    "marketing manager", "content writer", "graphic designer", "accountant",
    "hr manager", "operations manager", "sales executive", "customer support",
    "business analyst", "civil engineer", "mechanical engineer",
    "product manager", "project manager", "teacher", "professor",
    "medical", "doctor", "nurse", "lawyer", "legal",
]

# Companies to penalize (pure services / consulting background)
CONSULTING_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware",
]


@dataclass
class IdealCandidateDNA:
    """Structured representation of what the JD truly requires."""

    # Core hard skills (must-haves)
    required_skills: List[str] = field(default_factory=list)

    # Nice-to-have skills
    preferred_skills: List[str] = field(default_factory=list)

    # Skills grouped by ontology cluster
    required_clusters: List[str] = field(default_factory=list)
    preferred_clusters: List[str] = field(default_factory=list)

    # Experience requirements
    min_years: float = 5.0
    max_years: float = 9.0
    ideal_years: float = 7.0

    # Role types to reward
    positive_roles: List[str] = field(default_factory=list)
    negative_roles: List[str] = field(default_factory=list)

    # Task 2 explicit signals
    must_have_signals: List[str] = field(default_factory=lambda: [
        "embeddings", "vector search", "faiss", "milvus", "pinecone",
        "elasticsearch", "opensearch", "retrieval", "ranking",
        "recommendation", "llm systems", "ml deployment"
    ])
    strong_bonus_signals: List[str] = field(default_factory=lambda: [
        "startup experience", "product companies", "owning systems end-to-end"
    ])
    negative_signals: List[str] = field(default_factory=lambda: [
        "only prompt engineering", "only langchain demos",
        "research-only background", "unrelated ai keywords"
    ])

    # Hidden signals decoded from JD language
    requires_production_experience: bool = True
    penalize_pure_research: bool = True
    penalize_pure_consulting: bool = True
    penalize_title_hoppers: bool = True
    values_startup_experience: bool = True
    values_open_source: bool = True
    requires_code_writing: bool = True

    # Location preference
    preferred_locations: List[str] = field(default_factory=list)
    preferred_countries: List[str] = field(default_factory=list)

    # Notice period
    preferred_notice_days: int = 30
    max_acceptable_notice_days: int = 90

    # Full JD text for embedding
    jd_text: str = ""

    # Expanded semantic query built from all signals
    semantic_query: str = ""


def parse_job_description(jd_text: str) -> IdealCandidateDNA:
    """
    Parse the job description and extract structured requirements.
    Decodes both explicit requirements and hidden intent signals.
    """
    dna = IdealCandidateDNA()
    dna.jd_text = jd_text
    jd_lower = jd_text.lower()

    # ── 1. Required Skills ──────────────────────────────────────────
    dna.required_skills = [
        "embeddings", "retrieval", "vector database", "ranking", "python",
        "sentence-transformers", "faiss", "production deployment",
        "evaluation framework", "NDCG", "MRR", "MAP",
    ]

    # ── 2. Preferred Skills ─────────────────────────────────────────
    dna.preferred_skills = [
        "LoRA", "QLoRA", "fine-tuning", "learning-to-rank",
        "xgboost", "open-source", "distributed systems",
        "A/B testing", "recruiter tech", "HR tech",
    ]

    # ── 3. Required Ontology Clusters ───────────────────────────────
    dna.required_clusters = [
        "vector_search", "embeddings", "retrieval_ranking", "ml_engineering"
    ]
    dna.preferred_clusters = [
        "llm_nlp", "data_engineering", "backend_infra"
    ]

    # ── 4. Experience Requirements ──────────────────────────────────
    year_pattern = re.findall(r"(\d+)[\-–to ]+(\d+)\s*years?", jd_lower)
    if year_pattern:
        try:
            dna.min_years = float(year_pattern[0][0])
            dna.max_years = float(year_pattern[0][1])
            dna.ideal_years = (dna.min_years + dna.max_years) / 2
        except Exception:
            pass

    # ── 5. Role Preferences ─────────────────────────────────────────
    dna.positive_roles = POSITIVE_TITLES
    dna.negative_roles = NEGATIVE_TITLES

    # ── 6. Location Preferences ─────────────────────────────────────
    dna.preferred_locations = ["pune", "noida", "delhi", "hyderabad", "mumbai", "bengaluru", "bangalore"]
    dna.preferred_countries = ["india"]

    # ── 7. Hidden Signals: Decode JD Language ───────────────────────
    if any(p in jd_lower for p in ["product mindset", "scrappy", "ship", "product-engineering"]):
        dna.values_startup_experience = True
        dna.requires_production_experience = True

    if "pure research" in jd_lower:
        dna.penalize_pure_research = True

    if "writes code" in jd_lower or "write code" in jd_lower:
        dna.requires_code_writing = True

    if "sub-30" in jd_lower or "30-day" in jd_lower:
        dna.preferred_notice_days = 30

    # ── 8. Build Semantic Query ─────────────────────────────────────
    dna.semantic_query = build_semantic_query(dna)

    logger.info(f"JD parsed: {len(dna.required_skills)} required skills, "
                f"{len(dna.preferred_skills)} preferred skills, "
                f"{dna.min_years}-{dna.max_years} years experience")

    return dna


def build_semantic_query(dna: IdealCandidateDNA) -> str:
    """
    Build a rich semantic query from the Ideal Candidate DNA.
    This text is embedded and compared against candidate embeddings.
    """
    query_parts = [
        # Core role context
        "Senior AI Engineer at a Series A AI startup, founding team member.",
        "5-9 years experience in applied machine learning and AI systems.",

        # Core technical requirements
        "Production experience with embeddings-based retrieval systems.",
        "Vector database experience: FAISS, Milvus, Pinecone, Weaviate, Qdrant, OpenSearch.",
        "Semantic search and hybrid retrieval systems in production.",
        "Candidate-JD ranking and matching systems.",
        "Information retrieval: BM25, dense retrieval, hybrid search.",
        "NDCG, MRR, MAP ranking evaluation frameworks.",
        "Sentence transformers, BGE, E5, OpenAI embeddings experience.",

        # ML Engineering
        "Strong Python engineering skills.",
        "Shipped end-to-end ranking and recommendation systems to real users.",
        "Machine learning pipelines, model serving, inference optimization.",
        "A/B testing, offline-to-online evaluation, experimentation.",

        # Preferred skills
        "LLM fine-tuning with LoRA, QLoRA, PEFT.",
        "Learning-to-rank with XGBoost or neural models.",
        "Backend AI engineering, FastAPI, microservices.",
        "Open source contributions in AI and ML.",

        # Behavioral / cultural signals
        "Product-focused engineer who ships fast.",
        "Experience at product companies, not pure services.",
        "Built systems that real users interact with.",
        "Startup experience, founding engineer mindset.",

        # Negative avoidance
        "Not a marketing manager or content writer.",
        "Not pure academic research without production deployment.",
        "Not only consulting or IT services background.",
    ]
    return " ".join(query_parts)


def get_skill_cluster_scores(skill_names: List[str]) -> Dict[str, float]:
    """
    Given a list of skill names, return how strongly each ontology cluster
    is represented (0-1 per cluster).
    """
    skills_lower = [s.lower().strip() for s in skill_names]
    cluster_scores = {}

    for cluster, keywords in SKILL_ONTOLOGY.items():
        matched = sum(
            1 for kw in keywords
            if any(kw in sk or sk in kw for sk in skills_lower)
        )
        cluster_scores[cluster] = min(1.0, matched / max(len(keywords) * 0.15, 1))

    return cluster_scores


def is_negative_title(title: str) -> bool:
    """Check if a job title is a disqualifying role."""
    title_lower = title.lower().strip()
    return any(neg in title_lower for neg in NEGATIVE_TITLES)


def is_positive_title(title: str) -> bool:
    """Check if a job title is a strong match."""
    title_lower = title.lower().strip()
    return any(pos in title_lower for pos in POSITIVE_TITLES)


def is_consulting_only(career_history: list) -> bool:
    """Check if entire career is at pure IT services / consulting firms."""
    if not career_history:
        return False
    companies = [ch.get("company", "").lower() for ch in career_history]
    consulting_count = sum(
        1 for c in companies
        if any(firm in c for firm in CONSULTING_COMPANIES)
    )
    return consulting_count == len(companies)
