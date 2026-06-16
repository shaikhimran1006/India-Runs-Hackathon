# ⚡ TalentSync AI

### _Beyond Keywords. Understanding Talent._

**Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![sentence-transformers](https://img.shields.io/badge/Embeddings-BGE--small--en--v1.5-orange?style=flat-square)](https://huggingface.co/BAAI/bge-small-en-v1.5)
[![FAISS](https://img.shields.io/badge/Vector_DB-FAISS-blue?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)

</div>

---

## 🎯 Problem

Given 1 job description + 100,000 candidate profiles, identify the **top 100 best-fit candidates** — ranked from best to worst — with explainable reasoning.

**The trap**: The dataset contains honeypot candidates with perfect-looking AI skill lists but irrelevant backgrounds (Marketing Managers, Content Writers, etc.). A naive keyword system would rank these #1.

**Our solution**: TalentSync AI behaves like a real AI recruiter that understands context, career trajectory, behavioral signals, and the _meaning_ behind a JD.

---

## 🏗️ Architecture

```
Job Description (MD)
        │
        ▼
┌─────────────────────────────────────────────────┐
│           JD Intelligence Engine                │
│  • Extract required/preferred/hidden skills     │
│  • Decode language signals ("scrappy engineer") │
│  • Build Ideal Candidate DNA                    │
│  • Generate semantic query for embedding        │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│         Candidate Intelligence Engine           │
│  100,000 candidates → CandidateProfile objects  │
│  • Career analysis (AI role months)             │
│  • Production AI detection                      │
│  • Skill ontology cluster scoring               │
│  • Honeypot flag pre-computation                │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│         BGE-small-en-v1.5 Embeddings            │
│  • JD → semantic query embedding                │
│  • Candidates → 384-dim embeddings (batched)    │
│  • L2-normalized for cosine similarity          │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│            FAISS Vector Index                   │
│  • IVFFlat for 100K+ candidates                 │
│  • Retrieve top-2000 by semantic similarity     │
│  • Caches embeddings for fast re-runs           │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│          Hybrid Ranking Model                   │
│                                                 │
│  final_score =                                  │
│    0.45 × semantic_similarity                   │
│  + 0.20 × experience_alignment                  │
│  + 0.15 × skill_depth                           │
│  + 0.10 × behavioral_score                      │
│  + 0.10 × availability                          │
│  − honeypot_penalty                             │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│       Explainable AI Reasoning                  │
│  • Real facts only, no hallucination            │
│  • JD connection + strength + concerns          │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
            outputs/submission.csv
              (100 candidates)
```

---

## 🧠 ML Approach

### 1. Semantic Matching (45% weight)

Uses **BAAI/bge-small-en-v1.5** to create 384-dimensional embeddings of:

- A rich semantic query built from the JD's Ideal Candidate DNA
- Each candidate's career + skills + summary text

FAISS IVFFlat index retrieves top-2000 by cosine similarity.

**Key insight**: The JD says "vector database experience" → we match candidates mentioning Milvus, FAISS, Pinecone, ElasticSearch — not just the literal phrase.

### 2. Experience Alignment (20% weight)

Evaluates:

- **Years in AI/ML roles** (not just total YOE)
- **Production AI deployment** (detected from career descriptions)
- **Company type** (product vs. consulting)
- **Role title fit** (AI Engineer = boost, Marketing Manager = penalty)

### 3. Skill Depth (15% weight)

Uses a **7-cluster skill ontology**:

- `vector_search`: FAISS, Milvus, Pinecone, ElasticSearch...
- `embeddings`: sentence-transformers, BGE, E5...
- `retrieval_ranking`: BM25, hybrid search, NDCG, LTR...
- `llm_nlp`: fine-tuning, LoRA, QLoRA, BERT...
- `ml_engineering`: PyTorch, scikit-learn, MLflow...
- `data_engineering`: Spark, Kafka, Databricks...
- `backend_infra`: FastAPI, Docker, Kubernetes...

### 4. Behavioral Intelligence (10% weight)

Uses all redrob_signals:

- **Recency** (days since last active)
- **Availability** (open_to_work + notice period)
- **Engagement** (response rate + interview completion + GitHub)
- **Platform trust** (verified email/phone, profile completeness)

### 5. Availability (10% weight)

Sub-30-day notice period + open_to_work = high availability score.

### 6. Honeypot Detection

9 anomaly signals:

- Title mismatch + no AI career
- AI keyword stuffing (6+ AI skills, <12mo AI career)
- Impossible skill durations
- Experience inflation
- Pure consulting background
- Recent LLM hobby projects only
- Expert-in-everything (unrealistic)
- Long inactivity on platform
- Low engagement signals

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.11+
- 16GB RAM
- CPU only (no GPU required)
- ~5 minutes for first run (embedding generation)

### Install

```bash
# Clone and navigate
cd "India-Runs-Hackathon"

# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

Place the hackathon dataset in the `India_runs_data_and_ai_challenge/` folder:

```
India_runs_data_and_ai_challenge/
├── candidates.jsonl
├── job_description.md
├── candidate_schema.json
└── sample_submission.csv
```

---

## ▶️ Running

### Generate submission.csv (main command)

```bash
python rank.py
# or
python main.py
```

**Output**: `outputs/submission.csv` (100 rows, validated)

### Launch Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

Features:

- Run pipeline from UI
- View top candidates with score breakdowns
- Analytics charts
- JD Intelligence / Ideal Candidate DNA viewer

---

## 📄 Output Format

```csv
candidate_id,rank,score,reasoning
CAND_0012345,1,0.9231,"7.2 years in AI/ML engineering with production retrieval systems at product company; strong vector search, embeddings, ranking signals. Highly aligned with Senior AI Engineer requirements."
...
```

---

## 🔑 Key Design Decisions

| Decision                   | Rationale                                                     |
| -------------------------- | ------------------------------------------------------------- |
| BGE-small-en-v1.5          | Fast CPU inference, high quality retrieval, open-source       |
| IVFFlat FAISS index        | Best recall/speed tradeoff for 100K vectors on CPU            |
| Retrieve 2000, rank deeply | Semantic recall ≠ final rank; need all signals for top-100    |
| Penalize title mismatch    | JD explicitly warns about Marketing Managers with AI keywords |
| AI role months > total YOE | Career context matters more than claimed experience           |
| Behavioral weight = 10%    | Available, engaged candidates are actually hire-able          |
| Cache embeddings           | Re-run in <30s after first embedding pass                     |

---

## ✅ Validation Checks

Before writing `submission.csv`, the system validates:

- Exactly 100 rows
- Ranks 1-100, no gaps
- Unique candidate IDs
- Strictly decreasing scores
- Valid CAND_XXXXXXX ID format
- Non-empty reasoning for all candidates

---

## 📊 Evaluation Optimization

The system is designed to maximize:

- **NDCG@10**: Top candidates are genuinely the best-fit AI engineers
- **NDCG@50**: Entire top-50 list is relevant, not polluted by honeypots
- **MAP**: Precision maintained across all 100 positions
- **Precision@10**: At least 8/10 top candidates are legitimate AI/ML engineers

---

## 🗂️ Project Structure

```
India-Runs-Hackathon/
├── India_runs_data_and_ai_challenge/   # Hackathon dataset
│   ├── candidates.jsonl                # 100K candidates
│   └── job_description.md             # JD to rank against
├── src/
│   ├── data_loader.py                 # Streaming JSONL loader
│   ├── job_parser.py                  # JD → Ideal Candidate DNA
│   ├── candidate_parser.py            # Raw JSON → CandidateProfile
│   ├── embedding_engine.py            # BGE-small embeddings
│   ├── vector_store.py               # FAISS index management
│   ├── ranking_engine.py             # Hybrid 5-component scorer
│   ├── behavioral_scoring.py         # redrob_signals → score
│   ├── honeypot_detector.py          # Trap candidate detection
│   ├── explanation_generator.py      # Factual AI reasoning
│   └── submission_generator.py       # CSV writer + validator
├── app/
│   └── streamlit_app.py              # Premium dashboard UI
├── outputs/
│   └── submission.csv                # Final output
├── models/
│   ├── candidate_embeddings.npy      # Cached embeddings
│   └── candidate_ids.npy             # Corresponding IDs
├── main.py                           # Pipeline orchestrator
├── rank.py                           # Entry point alias
├── requirements.txt
└── README.md
```

---

<div align="center">
Built for the <strong>Redrob Intelligent Candidate Discovery & Ranking Challenge</strong><br>
<em>TalentSync AI — Understanding talent, not keywords.</em>
</div>
