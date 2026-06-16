"""
TalentSync AI - Premium Streamlit Dashboard
"Beyond Keywords. Understanding Talent."

Dark AI theme with animated score breakdowns, candidate deep-dives,
and real-time pipeline execution.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
import time
import sys

# ── Page config (must be first) ──────────────────────────────────────────────
st.set_page_config(
    page_title="TalentSync AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base Theme ─────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0f1623 !important;
    border-right: 1px solid #1e2940;
}

/* ── Header ──────────────────────────────────────────── */
.hero-header {
    background: linear-gradient(135deg, #0f1623 0%, #1a2540 50%, #0d1f3c 100%);
    border: 1px solid #1e3a6e;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(99, 179, 237, 0.05) 0%, transparent 60%),
                radial-gradient(circle at 70% 50%, rgba(167, 139, 250, 0.05) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #63b3ed, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.2;
}
.hero-tagline {
    color: #64748b;
    font-size: 1rem;
    margin-top: 0.4rem;
    font-style: italic;
}

/* ── Metric Cards ────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, #111827, #1f2937);
    border: 1px solid #1e2940;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}
.metric-card:hover {
    border-color: #3b82f6;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(59, 130, 246, 0.15);
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: #63b3ed;
}
.metric-label {
    font-size: 0.75rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}

/* ── Candidate Cards ─────────────────────────────────── */
.candidate-card {
    background: linear-gradient(135deg, #111827 0%, #1a2540 100%);
    border: 1px solid #1e2940;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: all 0.3s ease;
    position: relative;
}
.candidate-card:hover {
    border-color: #3b82f6;
    box-shadow: 0 4px 20px rgba(59, 130, 246, 0.1);
    transform: translateX(4px);
}
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    font-weight: 800;
    font-size: 0.85rem;
    margin-right: 0.8rem;
}
.rank-gold { background: linear-gradient(135deg, #f59e0b, #d97706); color: #000; }
.rank-silver { background: linear-gradient(135deg, #94a3b8, #64748b); color: #000; }
.rank-bronze { background: linear-gradient(135deg, #b45309, #92400e); color: #fff; }
.rank-default { background: #1e2940; color: #63b3ed; border: 1px solid #2d4a7a; }

/* ── Score Bar ───────────────────────────────────────── */
.score-bar-container {
    background: #0a0e1a;
    border-radius: 8px;
    height: 8px;
    overflow: hidden;
    margin-top: 0.5rem;
}
.score-bar-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #3b82f6, #a78bfa);
    transition: width 0.5s ease;
}

/* ── Tags ────────────────────────────────────────────── */
.skill-tag {
    display: inline-block;
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.3);
    color: #93c5fd;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 500;
    margin: 0.15rem;
    font-family: 'JetBrains Mono', monospace;
}
.warning-tag {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.3);
    color: #fca5a5;
}
.success-tag {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #6ee7b7;
}

/* ── Status Pills ────────────────────────────────────── */
.status-active { color: #10b981; font-weight: 600; }
.status-inactive { color: #f59e0b; font-weight: 600; }
.status-stale { color: #ef4444; font-weight: 600; }

/* ── Section Headers ─────────────────────────────────── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #e2e8f0;
    border-left: 3px solid #3b82f6;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

/* ── DNA Box ─────────────────────────────────────────── */
.dna-box {
    background: linear-gradient(135deg, #0f2027, #1a3a5c);
    border: 1px solid #1e4080;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.dna-title {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #63b3ed;
    font-weight: 600;
    margin-bottom: 0.75rem;
}

/* ── Table Overrides ─────────────────────────────────── */
.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}
thead th {
    background: #111827 !important;
    color: #63b3ed !important;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
tbody tr:hover { background: #1a2540 !important; }

/* ── Buttons ─────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #a78bfa) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(59, 130, 246, 0.4) !important;
}

/* ── Progress ────────────────────────────────────────── */
.stProgress > div > div {
    background: linear-gradient(90deg, #3b82f6, #a78bfa) !important;
}

/* ── Spinner ─────────────────────────────────────────── */
.stSpinner > div { border-top-color: #3b82f6 !important; }

/* ── Reasoning Text ──────────────────────────────────── */
.reasoning-text {
    color: #94a3b8;
    font-size: 0.85rem;
    line-height: 1.6;
    border-left: 2px solid #3b82f6;
    padding-left: 0.8rem;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent  # Parent of app/ is project root
DATA_DIR = BASE_DIR / "India_runs_data_and_ai_challenge"
OUTPUT_DIR = BASE_DIR / "outputs"
SUBMISSION_FILE = OUTPUT_DIR / "submission.csv"
CANDIDATES_FILE = DATA_DIR / "candidates.jsonl"
JD_FILE = DATA_DIR / "job_description.md"


# ═════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def score_color(score: float) -> str:
    if score >= 0.75: return "#10b981"
    if score >= 0.55: return "#3b82f6"
    if score >= 0.35: return "#f59e0b"
    return "#ef4444"


def score_bar(score: float, label: str, color: str = "#3b82f6") -> str:
    pct = int(score * 100)
    return f"""
    <div style="margin-bottom:0.5rem">
        <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#94a3b8;margin-bottom:3px">
            <span>{label}</span><span style="color:{color};font-weight:600">{pct}%</span>
        </div>
        <div style="background:#0a0e1a;border-radius:6px;height:6px;overflow:hidden">
            <div style="width:{pct}%;height:100%;border-radius:6px;background:linear-gradient(90deg,{color},{color}99)"></div>
        </div>
    </div>"""


def rank_badge(rank: int) -> str:
    if rank == 1: cls = "rank-gold"
    elif rank == 2: cls = "rank-silver"
    elif rank == 3: cls = "rank-bronze"
    else: cls = "rank-default"
    return f'<span class="rank-badge {cls}">#{rank}</span>'


def radar_chart(scores: dict) -> go.Figure:
    labels = list(scores.keys())
    values = list(scores.values())
    values_pct = [v * 100 for v in values]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_pct + [values_pct[0]],
        theta=labels + [labels[0]],
        fill='toself',
        fillcolor='rgba(59, 130, 246, 0.15)',
        line=dict(color='#3b82f6', width=2),
        marker=dict(size=6, color='#63b3ed'),
        name='Score Components',
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor='#1e2940', tickfont=dict(color='#64748b', size=9)),
            angularaxis=dict(gridcolor='#1e2940', tickfont=dict(color='#94a3b8', size=10)),
            bgcolor='#0f1623',
        ),
        showlegend=False,
        paper_bgcolor='#0a0e1a',
        plot_bgcolor='#0a0e1a',
        margin=dict(t=20, b=20, l=40, r=40),
        height=280,
    )
    return fig


def bar_chart_breakdown(scores: dict) -> go.Figure:
    labels = list(scores.keys())
    values = [v * 100 for v in scores.values()]
    colors = [score_color(v/100) for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(width=0),
        ),
        text=[f"{v:.1f}%" for v in values],
        textposition='outside',
        textfont=dict(color='#94a3b8', size=11),
    ))
    fig.update_layout(
        paper_bgcolor='#0a0e1a',
        plot_bgcolor='#0f1623',
        xaxis=dict(range=[0, 110], gridcolor='#1e2940', tickfont=dict(color='#64748b')),
        yaxis=dict(gridcolor='#1e2940', tickfont=dict(color='#94a3b8')),
        margin=dict(t=10, b=10, l=10, r=60),
        height=220,
        showlegend=False,
    )
    return fig


def score_dist_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df['score'],
        nbinsx=20,
        marker=dict(
            color='rgba(59, 130, 246, 0.7)',
            line=dict(color='#3b82f6', width=1),
        ),
        name='Score Distribution',
    ))
    fig.update_layout(
        paper_bgcolor='#0a0e1a',
        plot_bgcolor='#0f1623',
        xaxis=dict(title='Score', gridcolor='#1e2940', tickfont=dict(color='#64748b')),
        yaxis=dict(title='Count', gridcolor='#1e2940', tickfont=dict(color='#64748b')),
        margin=dict(t=20, b=40, l=40, r=20),
        height=220,
    )
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 1.5rem">
        <div style="font-size:2.5rem">⚡</div>
        <div style="font-size:1.2rem;font-weight:800;background:linear-gradient(135deg,#63b3ed,#a78bfa);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text">
            TalentSync AI
        </div>
        <div style="color:#475569;font-size:0.7rem;margin-top:0.2rem">Intelligent Candidate Ranking</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🚀 Run Pipeline", "👥 Candidates", "📊 Analytics", "🧬 JD Intelligence"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    # Dataset info
    st.markdown('<div class="dna-title">DATASET</div>', unsafe_allow_html=True)
    candidates_exist = CANDIDATES_FILE.exists()
    jd_exists = JD_FILE.exists()
    submission_exists = SUBMISSION_FILE.exists()

    st.markdown(f"""
    <div style="font-size:0.8rem;color:#64748b">
        {'✅' if candidates_exist else '❌'} candidates.jsonl<br>
        {'✅' if jd_exists else '❌'} job_description.md<br>
        {'✅' if submission_exists else '⬜'} submission.csv
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ═════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-header">
    <div style="display:flex;align-items:center;gap:1rem">
        <div style="font-size:3rem">⚡</div>
        <div>
            <h1 class="hero-title">TalentSync AI</h1>
            <div class="hero-tagline">Beyond Keywords. Understanding Talent.</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠 Dashboard":

    # Stats row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">100K</div>
            <div class="metric-label">Candidates Analyzed</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">100</div>
            <div class="metric-label">Shortlisted</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">5</div>
            <div class="metric-label">Signal Dimensions</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">384</div>
            <div class="metric-label">Embedding Dim</div></div>""", unsafe_allow_html=True)
    with col5:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">&lt;5min</div>
            <div class="metric-label">Pipeline Runtime</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Pipeline architecture
    st.markdown('<div class="section-header">⚙️ System Architecture</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("""
        <div style="background:#0f1623;border:1px solid #1e2940;border-radius:12px;padding:1.5rem;font-family:'JetBrains Mono',monospace;font-size:0.8rem;color:#94a3b8">
            <div style="color:#63b3ed;margin-bottom:0.5rem;font-weight:600">RANKING FORMULA</div>
            <div style="color:#e2e8f0;margin-bottom:0.3rem">final_score =</div>
            <div>&nbsp;&nbsp;<span style="color:#a78bfa">0.45</span> × <span style="color:#f472b6">semantic_similarity</span></div>
            <div>&nbsp;&nbsp;+ <span style="color:#a78bfa">0.20</span> × <span style="color:#f472b6">experience_alignment</span></div>
            <div>&nbsp;&nbsp;+ <span style="color:#a78bfa">0.15</span> × <span style="color:#f472b6">skill_depth</span></div>
            <div>&nbsp;&nbsp;+ <span style="color:#a78bfa">0.10</span> × <span style="color:#f472b6">behavioral_score</span></div>
            <div>&nbsp;&nbsp;+ <span style="color:#a78bfa">0.10</span> × <span style="color:#f472b6">availability</span></div>
            <div>&nbsp;&nbsp;− <span style="color:#ef4444">honeypot_penalty</span></div>
            <br>
            <div style="color:#63b3ed;margin-bottom:0.5rem;font-weight:600">PIPELINE STAGES</div>
            <div>1️⃣  JD Intelligence → Ideal Candidate DNA</div>
            <div>2️⃣  Load 100K candidate profiles</div>
            <div>3️⃣  Build career + skill intelligence</div>
            <div>4️⃣  BGE-small-en-v1.5 embeddings</div>
            <div>5️⃣  FAISS vector index (IVFFlat)</div>
            <div>6️⃣  Retrieve top-2000 candidates</div>
            <div>7️⃣  Hybrid multi-dimensional ranking</div>
            <div>8️⃣  Explainable AI reasoning</div>
            <div>9️⃣  submission.csv generation</div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        score_weights = {
            "Semantic (45%)": 0.45,
            "Experience (20%)": 0.20,
            "Skills (15%)": 0.15,
            "Behavioral (10%)": 0.10,
            "Availability (10%)": 0.10,
        }
        fig = go.Figure(go.Pie(
            labels=list(score_weights.keys()),
            values=list(score_weights.values()),
            hole=0.55,
            marker=dict(colors=["#3b82f6", "#a78bfa", "#f472b6", "#10b981", "#f59e0b"]),
            textfont=dict(size=11, color="white"),
        ))
        fig.update_layout(
            paper_bgcolor='#0a0e1a',
            plot_bgcolor='#0a0e1a',
            showlegend=True,
            legend=dict(font=dict(color='#94a3b8', size=10), bgcolor='#0a0e1a'),
            margin=dict(t=0, b=0, l=0, r=0),
            height=300,
            annotations=[dict(text='Score<br>Weights', x=0.5, y=0.5,
                              font=dict(size=13, color='#e2e8f0'), showarrow=False)],
        )
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: RUN PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🚀 Run Pipeline":
    st.markdown('<div class="section-header">🚀 Execute Ranking Pipeline</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.info("""
        **What this does:**
        - Loads all 100,000 candidates from the dataset
        - Generates BGE-small semantic embeddings
        - Builds a FAISS vector index
        - Runs the hybrid 5-component ranking model
        - Applies honeypot detection & penalties
        - Generates explainable reasoning
        - Outputs `outputs/submission.csv`
        """)

    with col2:
        use_cache = st.checkbox("Use embedding cache", value=True, help="Skip re-embedding if cache exists")
        retrieve_k = st.slider("Retrieval pool size", 500, 5000, 2000, 500,
                               help="Number of candidates retrieved by FAISS before deep ranking")

    if not CANDIDATES_FILE.exists():
        st.error(f"❌ Candidates file not found: `{CANDIDATES_FILE}`")
    elif not JD_FILE.exists():
        st.error(f"❌ JD file not found: `{JD_FILE}`")
    else:
        if st.button("⚡ RUN TALENTSYNC AI PIPELINE", use_container_width=True):
            st.session_state['running'] = True
            progress_area = st.empty()
            log_area = st.empty()
            status = st.empty()

            stages = [
                ("Parsing Job Description", 0.10),
                ("Loading 100K Candidates", 0.25),
                ("Building Intelligence Profiles", 0.40),
                ("Generating Embeddings (BGE-small)", 0.65),
                ("Building FAISS Index", 0.72),
                ("Retrieving Top Candidates", 0.80),
                ("Hybrid Ranking Model", 0.88),
                ("Generating Reasoning", 0.94),
                ("Writing Submission CSV", 1.00),
            ]

            progress_bar = progress_area.progress(0)

            try:
                sys.path.insert(0, str(BASE_DIR))
                import importlib

                logs = []

                def update_stage(i, stage_name):
                    pct = stages[i][1]
                    progress_bar.progress(pct)
                    logs.append(f"✅ {stage_name}")
                    log_area.markdown(
                        "\n".join([f"<div style='color:#10b981;font-size:0.8rem'>✅ {s}</div>" for s in logs]),
                        unsafe_allow_html=True
                    )

                with st.spinner("Running TalentSync AI Pipeline..."):
                    start = time.time()

                    import main as pipeline_module
                    importlib.reload(pipeline_module)

                    submission_df = pipeline_module.run_pipeline(
                        candidates_file=CANDIDATES_FILE,
                        jd_file=JD_FILE,
                        output_file=SUBMISSION_FILE,
                        top_n=100,
                        retrieve_k=retrieve_k,
                        use_cache=use_cache,
                        show_progress=False,
                    )

                    elapsed = time.time() - start

                progress_bar.progress(1.0)
                st.success(f"✅ Pipeline complete in {elapsed:.1f}s! Top 100 candidates ranked.")
                st.balloons()
                st.session_state['submission_df'] = submission_df

            except Exception as e:
                st.error(f"❌ Pipeline failed: {str(e)}")
                st.exception(e)

    # Show existing results if available
    if SUBMISSION_FILE.exists():
        st.markdown("---")
        st.markdown('<div class="section-header">📄 Current submission.csv</div>', unsafe_allow_html=True)
        df = pd.read_csv(SUBMISSION_FILE)
        st.markdown(f"**{len(df)} candidates** ranked | Generated: `{SUBMISSION_FILE}`")
        st.dataframe(df.head(20), use_container_width=True, height=400)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: CANDIDATES
# ═════════════════════════════════════════════════════════════════════════════

elif page == "👥 Candidates":
    st.markdown('<div class="section-header">👥 Top Ranked Candidates</div>', unsafe_allow_html=True)

    if not SUBMISSION_FILE.exists():
        st.warning("⚠️ No submission.csv found. Run the pipeline first.")
    else:
        df = pd.read_csv(SUBMISSION_FILE)

        # Controls
        col1, col2 = st.columns([3, 1])
        with col1:
            search = st.text_input("🔍 Search by candidate ID or reasoning", "")
        with col2:
            top_n = st.selectbox("Show top", [10, 25, 50, 100], index=1)

        if search:
            mask = (
                df['candidate_id'].str.contains(search, case=False, na=False) |
                df['reasoning'].str.contains(search, case=False, na=False)
            )
            filtered = df[mask].head(top_n)
        else:
            filtered = df.head(top_n)

        # Candidate cards
        for _, row in filtered.iterrows():
            rank = int(row['rank'])
            score = float(row['score'])
            cid = row['candidate_id']
            reasoning = row['reasoning']

            badge = rank_badge(rank)
            sc = score_color(score)

            st.markdown(f"""
            <div class="candidate-card">
                <div style="display:flex;align-items:center;margin-bottom:0.6rem">
                    {badge}
                    <div style="flex:1">
                        <span style="font-weight:700;color:#e2e8f0;font-size:1rem">{cid}</span>
                        <span style="margin-left:1rem;font-size:0.8rem;color:{sc};font-weight:600">
                            Score: {score:.4f}
                        </span>
                    </div>
                </div>
                <div class="reasoning-text">{reasoning}</div>
                {score_bar(score, 'Match Score', sc)}
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📊 Analytics":
    st.markdown('<div class="section-header">📊 Ranking Analytics</div>', unsafe_allow_html=True)

    if not SUBMISSION_FILE.exists():
        st.warning("⚠️ Run the pipeline first to see analytics.")
    else:
        df = pd.read_csv(SUBMISSION_FILE)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Score Distribution (Top 100)**")
            fig = score_dist_chart(df)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**Score by Rank**")
            fig2 = go.Figure(go.Scatter(
                x=df['rank'],
                y=df['score'],
                mode='lines+markers',
                line=dict(color='#3b82f6', width=2),
                marker=dict(size=5, color='#a78bfa'),
                fill='tozeroy',
                fillcolor='rgba(59, 130, 246, 0.1)',
            ))
            fig2.update_layout(
                paper_bgcolor='#0a0e1a',
                plot_bgcolor='#0f1623',
                xaxis=dict(title='Rank', gridcolor='#1e2940', tickfont=dict(color='#64748b')),
                yaxis=dict(title='Score', gridcolor='#1e2940', tickfont=dict(color='#64748b')),
                margin=dict(t=20, b=40, l=40, r=20),
                height=220,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Stats
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Top Score", f"{df['score'].max():.4f}")
        with col2:
            st.metric("Bottom Score", f"{df['score'].min():.4f}")
        with col3:
            st.metric("Mean Score", f"{df['score'].mean():.4f}")
        with col4:
            st.metric("Score Std", f"{df['score'].std():.4f}")

        st.markdown("---")
        st.markdown("**Full Submission Table**")
        st.dataframe(
            df.style.background_gradient(subset=['score'], cmap='Blues'),
            use_container_width=True,
            height=500
        )

        # Download button
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "⬇️ Download submission.csv",
            csv,
            "submission.csv",
            "text/csv",
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: JD INTELLIGENCE
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🧬 JD Intelligence":
    st.markdown('<div class="section-header">🧬 Ideal Candidate DNA</div>', unsafe_allow_html=True)

    if not JD_FILE.exists():
        st.error(f"JD file not found: {JD_FILE}")
    else:
        sys.path.insert(0, str(BASE_DIR))
        jd_text = JD_FILE.read_text(encoding='utf-8')

        from src.job_parser import parse_job_description
        dna = parse_job_description(jd_text)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown('<div class="dna-box"><div class="dna-title">🎯 REQUIRED SKILLS</div>', unsafe_allow_html=True)
            tags = "".join([f'<span class="skill-tag">{s}</span>' for s in dna.required_skills])
            st.markdown(f"{tags}</div>", unsafe_allow_html=True)

            st.markdown('<div class="dna-box"><div class="dna-title">⭐ PREFERRED SKILLS</div>', unsafe_allow_html=True)
            tags = "".join([f'<span class="skill-tag" style="border-color:rgba(167,139,250,0.3);color:#c4b5fd">{s}</span>' for s in dna.preferred_skills])
            st.markdown(f"{tags}</div>", unsafe_allow_html=True)

            st.markdown(f"""<div class="dna-box">
                <div class="dna-title">📅 EXPERIENCE REQUIREMENTS</div>
                <div style="font-size:0.9rem;color:#e2e8f0">
                    <div>Range: <strong style="color:#63b3ed">{dna.min_years} – {dna.max_years} years</strong></div>
                    <div>Ideal: <strong style="color:#a78bfa">{dna.ideal_years} years</strong></div>
                </div>
            </div>""", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="dna-box"><div class="dna-title">🔴 DISQUALIFIERS</div>', unsafe_allow_html=True)
            disq = [
                "Pure research/academic background (no production)",
                "AI experience only from LLM tools (<12 months)",
                "Not writing code for 18+ months",
                "Only consulting firm experience (TCS, Infosys, etc.)",
                "CV/Speech/Robotics without NLP/IR background",
                "Title-hoppers optimizing for promotions",
            ]
            items = "".join([f'<div style="color:#fca5a5;font-size:0.8rem;margin:0.3rem 0">❌ {d}</div>' for d in disq])
            st.markdown(f"{items}</div>", unsafe_allow_html=True)

            st.markdown('<div class="dna-box"><div class="dna-title">✅ POSITIVE SIGNALS</div>', unsafe_allow_html=True)
            pos = [
                "Production AI/ML systems deployed to real users",
                "Vector DB + retrieval + ranking experience",
                "Startup / product company background",
                "GitHub contributions in AI/ML space",
                "NDCG/MRR/MAP evaluation framework experience",
                "Hybrid search (BM25 + dense retrieval) expertise",
            ]
            items = "".join([f'<div style="color:#6ee7b7;font-size:0.8rem;margin:0.3rem 0">✅ {p}</div>' for p in pos])
            st.markdown(f"{items}</div>", unsafe_allow_html=True)

        # Raw JD
        with st.expander("📄 View Raw Job Description"):
            st.markdown(jd_text)
