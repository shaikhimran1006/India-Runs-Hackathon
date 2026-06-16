"""
TalentSync AI - Main Pipeline Orchestrator
Runs the complete end-to-end ranking pipeline:
  Load -> Parse -> Embed -> Index -> Retrieve -> Rank -> Explain -> Submit
"""
import sys
import io

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import time
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

from tqdm import tqdm

# ── Configure logging ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("talentsync")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "India_runs_data_and_ai_challenge"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

CANDIDATES_FILE = DATA_DIR / "candidates.jsonl"
JD_FILE = DATA_DIR / "job_description.md"
SUBMISSION_FILE = OUTPUT_DIR / "submission.csv"

# Cache files (for re-runs)
EMBEDDINGS_CACHE = MODELS_DIR / "candidate_embeddings.npy"
IDS_CACHE = MODELS_DIR / "candidate_ids.npy"


def run_pipeline(
    candidates_file: Path = CANDIDATES_FILE,
    jd_file: Path = JD_FILE,
    output_file: Path = SUBMISSION_FILE,
    top_n: int = 100,
    retrieve_k: int = 2000,
    use_cache: bool = True,
    show_progress: bool = True,
) -> None:
    """
    Full TalentSync AI ranking pipeline.

    Stages:
        1. Load JD + parse into Ideal Candidate DNA
        2. Load all 100k candidates
        3. Build candidate profiles (career analysis, skill clustering)
        4. Generate embeddings (with caching)
        5. Build FAISS index
        6. Retrieve top-K candidates
        7. Deep hybrid ranking on top-K
        8. Generate explainable reasoning
        9. Write submission.csv
    """
    pipeline_start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1: Parse Job Description
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  TalentSync AI -- Intelligent Candidate Ranking System")
    print("  'Beyond Keywords. Understanding Talent.'")
    print("=" * 65 + "\n")

    logger.info("STAGE 1: Parsing Job Description...")
    t0 = time.time()

    from src.data_loader import load_job_description
    from src.job_parser import parse_job_description

    jd_text = load_job_description(jd_file)
    dna = parse_job_description(jd_text)

    logger.info(f"  JD parsed in {time.time() - t0:.1f}s")
    logger.info(f"  Ideal candidate: {dna.min_years}-{dna.max_years} years, "
                f"{len(dna.required_skills)} required skills")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Load Candidates
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 2: Loading candidates...")
    t0 = time.time()

    from src.data_loader import load_candidates
    raw_candidates = load_candidates(candidates_file, show_progress=show_progress)
    total_candidates = len(raw_candidates)

    logger.info(f"  Loaded {total_candidates:,} candidates in {time.time() - t0:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 3: Build Candidate Profiles
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 3: Building candidate intelligence profiles...")
    t0 = time.time()

    from src.candidate_parser import build_candidate_profiles
    profiles = build_candidate_profiles(raw_candidates, show_progress=show_progress)
    del raw_candidates  # Free memory

    profile_map: Dict[str, object] = {p.candidate_id: p for p in profiles}
    logger.info(f"  Built {len(profiles):,} profiles in {time.time() - t0:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 3.5: Pre-filter Candidates
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 3.5: Pre-filtering candidates...")
    t_pf = time.time()
    from src.pre_filter import pre_filter_candidates
    embed_pool, skip_pool = pre_filter_candidates(profiles)
    logger.info(f"  Pre-filtering complete in {time.time() - t_pf:.1f}s")
    logger.info(f"  Selected {len(embed_pool):,} candidates for embedding, skipped {len(skip_pool):,}")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 4: Generate Embeddings (with cache)
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 4: Generating semantic embeddings...")
    t0 = time.time()

    from src.embedding_engine import EmbeddingEngine, save_embeddings, load_embeddings

    candidate_ids = [p.candidate_id for p in embed_pool]
    engine = EmbeddingEngine(cache_dir=str(MODELS_DIR))

    cache_valid = (
        use_cache
        and EMBEDDINGS_CACHE.exists()
        and IDS_CACHE.exists()
        and len(np.load(str(IDS_CACHE), allow_pickle=True)) == len(candidate_ids)
    )

    if cache_valid:
        logger.info("  Loading cached embeddings...")
        candidate_embeddings = load_embeddings(EMBEDDINGS_CACHE)
        cached_ids = list(np.load(str(IDS_CACHE), allow_pickle=True))
        logger.info(f"  Cache loaded: {candidate_embeddings.shape} in {time.time() - t0:.1f}s")
        candidate_ids = cached_ids  # Use cached order
    else:
        logger.info("  Generating new embeddings (this may take 2-3 minutes)...")
        texts = [p.embedding_text for p in embed_pool]
        candidate_embeddings = engine.encode_candidates(
            texts, show_progress=show_progress
        )
        save_embeddings(candidate_embeddings, EMBEDDINGS_CACHE)
        np.save(str(IDS_CACHE), np.array(candidate_ids, dtype=object))
        logger.info(f"  Embeddings generated and cached in {time.time() - t0:.1f}s")

    # Generate JD embedding
    jd_embedding = engine.encode_query(dna.semantic_query)
    logger.info(f"  JD query embedding generated (dim={jd_embedding.shape[0]})")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 5: Build FAISS Index
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 5: Building FAISS vector index...")
    t0 = time.time()

    from src.vector_store import VectorStore
    store = VectorStore()
    store.build(candidate_embeddings, candidate_ids)
    logger.info(f"  FAISS index built in {time.time() - t0:.1f}s ({store.size:,} vectors)")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 6: Retrieve Top-K Candidates
    # ─────────────────────────────────────────────────────────────────────────
    logger.info(f"\nSTAGE 6: Retrieving top {retrieve_k} candidates via FAISS...")
    t0 = time.time()

    search_results = store.search(jd_embedding, top_k=retrieve_k)
    logger.info(f"  Retrieved {len(search_results)} candidates in {time.time() - t0:.1f}s")

    # Build semantic score map
    semantic_scores: Dict[str, float] = {cid: float(score) for cid, score in search_results}

    # Get the top-K profiles for deep ranking
    top_k_ids = {cid for cid, _ in search_results}
    top_k_profiles = [p for p in profiles if p.candidate_id in top_k_ids]

    logger.info(f"  Retrieved {len(top_k_profiles)} profiles for deep ranking")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 7: Hybrid Ranking
    # ─────────────────────────────────────────────────────────────────────────
    logger.info(f"\nSTAGE 7: Running hybrid ranking model on {len(top_k_profiles)} candidates...")
    t0 = time.time()

    from src.ranking_engine import rank_candidates, normalize_scores
    ranked = rank_candidates(
        profiles=top_k_profiles,
        semantic_scores=semantic_scores,
        dna=dna,
        top_n=top_n,
    )
    ranked = normalize_scores(ranked)

    logger.info(f"  Ranking complete in {time.time() - t0:.1f}s")
    logger.info(f"  Top candidate: {ranked[0].candidate_id} "
                f"(score={ranked[0].final_score:.4f})")

    # Score distribution log
    scores = [r.final_score for r in ranked]
    logger.info(f"  Score range: {min(scores):.4f} - {max(scores):.4f}")
    logger.info(f"  Score mean: {sum(scores)/len(scores):.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 8: Generate Reasoning
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 8: Generating explainable reasoning...")
    t0 = time.time()

    from src.explanation_generator import generate_all_reasoning
    reasonings = generate_all_reasoning(ranked)

    logger.info(f"  Generated {len(reasonings)} reasoning strings in {time.time() - t0:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 9: Write Submission
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("\nSTAGE 9: Generating submission.csv...")
    t0 = time.time()

    from src.submission_generator import generate_submission, print_submission_summary
    submission_df = generate_submission(ranked, reasonings, output_file)

    logger.info(f"  Submission written in {time.time() - t0:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # Done!
    # ─────────────────────────────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    print_submission_summary(submission_df)

    print(f"[DONE] Pipeline complete in {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"[OUT]  Submission: {output_file.resolve()}")
    print()

    return submission_df


if __name__ == "__main__":
    run_pipeline()
