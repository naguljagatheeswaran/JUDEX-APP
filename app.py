"""Streamlit entry point for Judex."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import csv
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from streamlit.runtime.scriptrunner import get_script_run_ctx

from judex.catalogue import OFFICIAL_BNS_URL, SECTION_BY_NUMBER, SECTIONS
from judex.classifiers import CLASSIFIERS
from judex.engine import JudexEngine
from judex.evaluate import evaluate_categories, evaluate_sections
from judex.feedback import AdminAuthRepository, FeedbackRepository
from judex.matcher import BNSMatcher, Match

if get_script_run_ctx() is None and __name__ == "__main__":
    print("Launching Streamlit app...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", __file__] + sys.argv[1:])
    sys.exit(0)


ROOT = Path(__file__).parent
DATABASE_PATH = ROOT / "data" / "judex_feedback.db"
CURATED_TRAINING_PATH = ROOT / "data" / "curated_training.csv"


st.set_page_config(page_title="Judex | BNS Helper", page_icon="⚖️", layout="wide")

BG_PATH = ROOT / "assets" / "judex_background.png"
try:
    _bg_b64 = base64.b64encode(BG_PATH.read_bytes()).decode("ascii")
    JUDEX_BG = f"url(\'data:image/png;base64,{_bg_b64}\')"
except OSError:
    JUDEX_BG = "none"

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');
      :root { --gold:#f1cf72; --gold2:#fff0b8; --blue:#4f87f5; --text:#f7f9ff; --muted:#c2cde2; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp { background:transparent !important; color:var(--text); }
      [data-testid="stAppViewContainer"] { position:relative; background:transparent !important; }
      [data-testid="stAppViewContainer"]::before {
        content:""; position:fixed; inset:0;
        background: radial-gradient(circle at 15% 12%, rgba(48,96,202,.20), transparent 30%), linear-gradient(180deg, rgba(3,7,17,.56), rgba(3,8,18,.84)), __BG__;
        background-position:center; background-size:cover; background-repeat:no-repeat; z-index:0; pointer-events:none;
      }
      [data-testid="stAppViewContainer"] > .main, [data-testid="stAppViewContainer"] .main { position:relative; z-index:1; background:transparent !important; }
      [data-testid="stHeader"] { background:rgba(3,7,15,.18) !important; }
      [data-testid="stSidebar"] { background:linear-gradient(180deg, rgba(5,10,22,.92), rgba(6,12,27,.78)); backdrop-filter:blur(14px); border-right:1px solid rgba(122,160,245,.16); }
      [data-testid="stSidebar"] * { color:#dfe9ff; }
      [data-testid="stSidebar"] { min-width:320px; }
      .admin-portal { position:relative; overflow:hidden; padding:1.15rem 1.1rem; margin:-.35rem -.25rem 1rem; border:1px solid rgba(241,207,114,.34); border-radius:18px; background:linear-gradient(135deg,rgba(27,61,129,.52),rgba(9,18,36,.88)); box-shadow:0 16px 38px rgba(0,0,0,.26); }
      .admin-portal::after { content:""; position:absolute; width:130px; height:130px; top:-72px; right:-50px; border-radius:50%; background:radial-gradient(circle,rgba(241,207,114,.28),transparent 68%); }
      .admin-kicker { color:#f1cf72; font-family:'DM Mono',monospace; font-size:.64rem; letter-spacing:.14em; text-transform:uppercase; }
      .admin-title { position:relative; z-index:1; color:#fff9e5; font-family:'Playfair Display',serif; font-size:1.65rem; font-weight:800; margin:.18rem 0; }
      .admin-copy { position:relative; z-index:1; color:#c7d5f1; font-size:.78rem; line-height:1.45; }
      .admin-record { padding:.18rem .1rem .55rem; border-bottom:1px solid rgba(130,160,225,.16); }
      .admin-record:last-child { border-bottom:0; }
      [data-testid="stSidebar"] [data-testid="stMetric"] { background:rgba(21,43,91,.45); }
      .block-container { max-width:1180px; padding-top:1.2rem; padding-bottom:4.5rem; }
      h1,h2,h3,p,label,span { font-family:'DM Sans',sans-serif; }
      .topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:1.35rem; min-height:4rem; }
      .judex-brand { display:flex; align-items:center; gap:.9rem; }
      .judex-mark { display:grid; place-items:center; width:3.35rem; height:3.35rem; border-radius:50% 50% 44% 44%; background:radial-gradient(circle at 32% 25%,#739cff,#2454b5 53%,#0b1e55); border:2px solid var(--gold); box-shadow:0 8px 28px rgba(20,58,137,.45), inset 0 1px rgba(255,255,255,.28); color:#fff8de; font-size:1.65rem; }
      .judex-name { color:#fcfbf6; font-family:'Playfair Display',serif; font-size:2.35rem; font-weight:800; line-height:1; }
      .judex-tagline { color:#9fb1d7; font-family:'DM Mono',monospace; font-size:.68rem; letter-spacing:.12em; margin-top:.34rem; text-transform:uppercase; }
      .brand-rule { width:54px; height:2px; margin-top:.55rem; background:linear-gradient(90deg,var(--gold),transparent); }
      .hero { position:relative; overflow:hidden; margin-bottom:1rem; padding:1.55rem 1.65rem 1.4rem; border:1px solid rgba(215,179,90,.26); border-radius:22px; background:linear-gradient(135deg,rgba(13,26,55,.84),rgba(5,10,21,.74)); box-shadow:0 22px 65px rgba(0,0,0,.27), inset 0 1px rgba(255,255,255,.05); }
      .hero::after { content:""; position:absolute; width:240px; height:240px; right:-80px; top:-105px; border-radius:50%; background:radial-gradient(circle,rgba(211,176,85,.16),transparent 66%); }
      .eyebrow { color:#d8b85f; font-family:'DM Mono',monospace; text-transform:uppercase; font-size:.67rem; letter-spacing:.13em; margin-bottom:.48rem; }
      .hero-title { font-family:'Playfair Display',serif; font-size:2.1rem; line-height:1.08; color:#fcfbf5; margin:0; font-weight:700; }
      .hero-copy { color:#b7c5df; font-size:.94rem; max-width:760px; margin-top:.65rem; line-height:1.6; }
      .stat-row { display:flex; gap:.62rem; flex-wrap:wrap; margin-top:1rem; }
      .stat-chip { display:inline-flex; align-items:center; gap:.42rem; padding:.42rem .72rem; border:1px solid rgba(118,154,230,.22); border-radius:999px; background:rgba(16,36,81,.52); color:#dfe8fb; font-size:.74rem; }
      .stat-chip b { color:var(--gold2); font-weight:700; }
      .legal-warning { display:flex; align-items:flex-start; gap:.85rem; margin:0 0 1rem; padding:.88rem 1.04rem; border:1px solid rgba(212,168,74,.56); border-left:4px solid #d4a84a; border-radius:13px; background:linear-gradient(135deg,rgba(52,39,13,.88),rgba(10,18,37,.87)); color:#ece4c9; font-size:.84rem; line-height:1.5; box-shadow:0 10px 30px rgba(0,0,0,.2); }
      .legal-warning strong { color:#f2cb67; } .warning-icon { color:#f2cb67; font-size:1.25rem; }
      .workspace-label { color:#dce7ff; font-family:'DM Mono',monospace; font-size:.96rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin-bottom:.55rem; text-shadow:0 1px 10px rgba(0,0,0,.22); }
      [data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,rgba(12,21,41,.75),rgba(5,10,21,.82)); border:1px solid rgba(113,150,224,.21) !important; border-radius:17px !important; box-shadow:0 14px 42px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.025); padding:.25rem; }
      [data-testid="stTextArea"] label { color:#dbe7ff; font-weight:700; font-size:.92rem; }
      .stTextArea textarea { background:rgba(4,10,22,.88); border:1px solid #6483c6; border-radius:14px; color:#f4f7ff; font-size:1rem; padding:1rem 1.05rem; line-height:1.55; box-shadow:inset 0 1px 10px rgba(0,0,0,.18); }
      .classifier-primary { color:#f4e6b0; font-size:1.06rem; font-weight:800; letter-spacing:.01em; margin:.15rem 0 .8rem; }
      .stTextArea textarea::placeholder { color:#7e93b7; }
      .stTextArea textarea:focus { border-color:#6393ee; box-shadow:0 0 0 3px rgba(72,126,255,.16),0 8px 24px rgba(0,0,0,.16); }
      .stButton > button { background:linear-gradient(110deg,#143d93,#245fca); border:1px solid rgba(154,186,247,.14); border-radius:12px; box-shadow:0 10px 25px rgba(17,51,122,.32); color:white; font-weight:700; min-height:2.8rem; transition:all .18s ease; }
      .stButton > button:hover { background:linear-gradient(110deg,#173e94,#2d6bd7); transform:translateY(-1px); border-color:rgba(241,216,141,.65); color:white; }
      .stButton > button:focus-visible, .stTextArea textarea:focus-visible, [data-baseweb="select"]:focus-within { outline:3px solid #ffe18a !important; outline-offset:3px; }
      .result-note { color:#dce8ff; line-height:1.55; font-size:.9rem; }
      .allegation-card { border-left:3px solid var(--gold); padding:.75rem .9rem; background:rgba(16,36,81,.45); border-radius:0 12px 12px 0; margin:.45rem 0; }
      [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(27,61,129,.23),rgba(9,18,36,.44)); border:1px solid rgba(114,151,232,.20); border-radius:12px; padding:.62rem .82rem; }
      [data-testid="stMetricLabel"] { color:#a7bbe6; font-size:.74rem; } [data-testid="stMetricValue"] { color:#f0d889; font-family:'DM Mono',monospace; font-size:1.25rem; }
      [data-testid="stExpander"] { border:1px solid rgba(108,143,214,.20); border-radius:14px; background:rgba(8,14,28,.48); }
      [data-testid="stAlert"] { border-radius:12px; } hr { border-color:rgba(121,149,203,.16) !important; }
      @media (max-width:640px) { .block-container{padding:.8rem .75rem 3rem;} .hero{padding:1.2rem;} .hero-title{font-size:1.65rem;} .judex-name{font-size:1.9rem;} .stButton > button{min-height:3.15rem;font-size:1rem;} [data-testid="stMetric"]{margin-bottom:.5rem;} }
    </style>
    """.replace("__BG__", JUDEX_BG),
    unsafe_allow_html=True,
)


def get_repository() -> FeedbackRepository:
    return FeedbackRepository(DATABASE_PATH)


def get_auth_repository() -> AdminAuthRepository:
    return AdminAuthRepository(DATABASE_PATH)


def configured_secret(name: str) -> str | None:
    """Read local environment first, then Streamlit's deployment secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        configured = st.secrets.get(name)
    except (AttributeError, FileNotFoundError):
        return None
    return str(configured) if configured else None


@st.cache_resource(show_spinner=False)
def train_engine(
    approved_section_examples: tuple[tuple[str, int], ...],
    approved_classifier_examples: tuple[tuple[str, str], ...],
    curated_section_examples: tuple[tuple[str, int], ...],
) -> JudexEngine:
    """Cache the learner and rebuild it only when reviewed training data changes."""

    return JudexEngine(
        BNSMatcher(approved_examples=approved_section_examples, curated_examples=curated_section_examples),
        approved_classifier_examples=approved_classifier_examples,
    )


@st.cache_data(show_spinner=False)
def load_curated_training() -> tuple[tuple[str, int], ...]:
    if not CURATED_TRAINING_PATH.exists():
        return ()
    rows = []
    with open(CURATED_TRAINING_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = row.get("complaint", "").strip()
            label = row.get("section", "").strip()
            if text and label.isdigit():
                rows.append((text, int(label)))
    return tuple(rows)


def build_engine(repository: FeedbackRepository) -> JudexEngine:
    # Every approved feedback record changes the cache key, so the learner
    # rebuilds after admin review without retraining on every click.
    return train_engine(
        tuple(repository.approved_training_examples()),
        tuple(repository.approved_classifier_examples()),
        load_curated_training(),
    )


def render_match(match: Match, rank: int) -> None:
    heading = "Most likely match" if rank == 1 else f"Alternative {rank - 1}"
    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            st.caption(heading)
            st.subheader(f"BNS Section {match.section.number}")
            st.write(match.section.title)
            st.caption(match.section.category)
        with right:
            st.metric("Evidence strength", f"{match.confidence}%")
            st.progress(match.confidence)
        if match.matched_terms:
            st.caption("Matched terms: " + ", ".join(match.matched_terms))
        st.markdown(
            "<div class='result-note'>Evidence strength is a ranking signal, not the probability that a legal provision applies. Review the facts and the official text before relying on a result.</div>",
            unsafe_allow_html=True,
        )


def render_candidate_comparison(results: list[Match]) -> None:
    """Show alternatives without overwhelming the main BNS result."""

    if len(results) < 2:
        return
    comparison = pd.DataFrame(
        {
            "BNS section": [f"{item.section.number} — {item.section.title}" for item in results],
            "Confidence": [item.confidence for item in results],
        }
    )
    with st.expander("Compare possible sections"):
        _royal_bar_chart(comparison, "BNS section", "Confidence", "BNS candidate comparison")
        st.dataframe(comparison, hide_index=True, use_container_width=True)


def _royal_bar_chart(frame: pd.DataFrame, label_col: str, value_col: str, title: str) -> None:
    """Render a clean chart that matches the royal Judex theme.

    The main UI keeps the legal artwork as its page background; charts are
    intentionally rendered on a solid dark panel so the data remains crisp.
    """
    plot = frame.sort_values(value_col, ascending=True).copy()
    n = len(plot)
    fig, ax = plt.subplots(figsize=(10.5, max(3.6, 0.48 * n)), dpi=150)
    fig.patch.set_facecolor("#070d1c")
    ax.set_facecolor("#0b1326")

    values = plot[value_col].to_numpy(dtype=float)
    bars = ax.barh(
        plot[label_col],
        values,
        height=0.56,
        color="#2455b8",
        edgecolor="#5f86d8",
        linewidth=0.7,
        alpha=0.96,
        zorder=3,
    )
    if len(bars):
        bars[-1].set_color("#d4af55")
        bars[-1].set_edgecolor("#f0d98a")

    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="#f4e8c1", pad=14)
    ax.set_xlabel("Confidence / probability (%)", fontsize=9, color="#b9c8e8", labelpad=9)
    ax.grid(axis="x", color="#91a9d8", alpha=0.14, linewidth=0.8, zorder=1)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors="#e5ecfb", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=8, colors="#aebddd", length=0, pad=5)

    max_value = float(max(values)) if len(values) else 100.0
    right_pad = max(8.0, max_value * 0.14)
    ax.set_xlim(0, min(110, max(100, max_value + right_pad)))

    for bar, value in zip(bars, values):
        ax.text(
            min(value + max(1.5, max_value * 0.018), ax.get_xlim()[1] - 1),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#f7e8b8" if bar is bars[-1] else "#dbe6ff",
            zorder=4,
        )

    ax.axvline(0, color="#d4af55", alpha=0.65, linewidth=1.1, zorder=4)
    ax.margins(y=0.16)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.84, bottom=0.19)
    st.pyplot(fig, clear_figure=True, use_container_width=True)


def render_classifier_graph(probabilities: dict[str, float]) -> None:
    """Display the first stage before presenting BNS section results."""
    classifier_frame = pd.DataFrame(
        {
            "Classifier": list(probabilities),
            "Probability": [round(value * 100, 1) for value in probabilities.values()],
        }
    ).sort_values("Probability", ascending=False).head(7)
    top = classifier_frame.iloc[0]
    st.markdown("### Complaint category signals")
    st.markdown(f"<div class='classifier-primary'>Primary classifier · {top['Classifier']} ({top['Probability']:.1f}%)</div>", unsafe_allow_html=True)
    _royal_bar_chart(classifier_frame, "Classifier", "Probability", "Top 7 category signals")
    st.caption("Only the seven strongest categories are shown. These are routing signals, not legal findings.")
    with st.expander("View classifier scores"):
        st.dataframe(classifier_frame, hide_index=True, use_container_width=True)


def render_related_allegations(analysis) -> None:
    """Present a compact review list when one narrative has multiple signals."""
    if len(analysis.related_allegations) < 2:
        return
    st.markdown("### Possible connected allegations")
    st.caption("A single incident can raise several issues. These are separate leads to review, not confirmed offences.")
    for item in analysis.related_allegations:
        if item.match is None:
            detail = "No distinct BNS lead could be separated from this narrative."
        else:
            detail = f"Possible lead: BNS Section {item.match.section.number} — {item.match.section.title}"
        st.markdown(
            f"<div class='allegation-card'><b>{item.category}</b> · {item.probability:.0%} category signal<br>{detail}</div>",
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def evaluation_snapshot() -> tuple[object, dict[str, float], pd.DataFrame]:
    """Run the reproducible report only when a reviewer requests it."""
    section = evaluate_sections(ROOT / "tests" / "data" / "evaluation_cases.csv")
    category, matrix = evaluate_categories(ROOT / "data" / "complaint_test.csv")
    return section, category, matrix


def render_evaluation_dashboard() -> None:
    st.divider()
    st.subheader("Model evaluation board")
    st.caption(
        "This board evaluates both the complaint-category classifier and the BNS section matcher "
        "using held-out curated/synthetic data. It does not represent real-world legal accuracy."
    )
    if not st.button("Run evaluation report", key="run_evaluation"):
        return
    with st.spinner("Measuring held-out prototype data..."):
        section, category, matrix = evaluation_snapshot()
    st.markdown("**BNS section matcher**")
    metrics = st.columns(4)
    metrics[0].metric("Section top-1", f"{section.top_1_accuracy:.1%}")
    metrics[1].metric("Section top-3", f"{section.top_3_accuracy:.1%}")
    metrics[2].metric("Section precision", f"{section.precision:.1%}")
    metrics[3].metric("Section recall", f"{section.recall:.1%}")
    st.caption(
        f"Uncertainty information — results marked uncertain: {section.uncertain_rate:.1%}; "
        f"top result correct within uncertain cases: {section.uncertain_correct_rate:.1%}."
    )
    st.markdown("**Complaint-category model (macro average)**")
    category_metrics = st.columns(3)
    category_metrics[0].metric("Precision", f"{category['precision']:.1%}")
    category_metrics[1].metric("Recall", f"{category['recall']:.1%}")
    category_metrics[2].metric("F1", f"{category['f1']:.1%}")
    with st.expander("View category confusion matrix"):
        st.dataframe(matrix, use_container_width=True)


def render_feedback(
    repository: FeedbackRepository,
    input_text: str,
    suggested_classifier: str,
    suggested_section: int | None,
) -> None:
    st.divider()
    st.subheader("Help Judex improve")
    st.caption(
        "Feedback is stored as pending. It affects the model only after an admin reviews and approves it."
    )
    classifier_options = {item.name: item.name for item in CLASSIFIERS}
    options = {f"Section {item.number} — {item.title}": item.number for item in SECTIONS}
    suggested_label = next(
        (label for label, number in options.items() if number == suggested_section),
        next(iter(options)),
    )
    with st.form("feedback_form", clear_on_submit=True):
        st.markdown("**1. Complaint classifier**")
        classifier_verdict = st.radio(
            "Was the complaint category correct?", ("Correct", "Incorrect"), horizontal=True
        )
        selected_classifier = st.selectbox(
            "Correct complaint category", list(classifier_options),
            index=list(classifier_options).index(suggested_classifier),
        )
        st.markdown("**2. BNS section match**")
        verdict = st.radio("Was the BNS section correct?", ("Correct", "Incorrect"), horizontal=True)
        selected_label = st.selectbox(
            "Correct BNS section", list(options), index=list(options).index(suggested_label)
        )
        submitted = st.form_submit_button("Submit feedback")
    if submitted:
        selected_section = options[selected_label]
        repository.submit(
            input_text=input_text,
            suggested_section=suggested_section,
            selected_section=selected_section,
            verdict=verdict.lower(),
            suggested_classifier=suggested_classifier,
            selected_classifier=selected_classifier,
            classifier_verdict=classifier_verdict.lower(),
        )
        st.success("Thanks. Your feedback is awaiting admin review.")


def render_admin(repository: FeedbackRepository, auth: AdminAuthRepository, username: str) -> None:
    pending_count = repository.count_by_status("pending")
    approved_count = repository.count_by_status("approved")
    st.markdown(
        """
        <div class='admin-portal'>
          <div class='admin-kicker'>Secure review workspace</div>
          <div class='admin-title'>Judex Control Room</div>
          <div class='admin-copy'>Review feedback carefully before it influences future prototype training.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    pending, approved = st.columns(2)
    pending.metric("Awaiting review", pending_count)
    approved.metric("Approved examples", approved_count)
    st.caption("Every decision is recorded in the local audit log.")
    pending_rows = repository.pending()
    if not pending_rows:
        st.success("Review queue is clear. No feedback is waiting for review.")
        return
    for row in pending_rows:
        with st.container(border=True):
            st.caption(f"REVIEW ITEM #{row['id']} · RECEIVED {row['created_at']}")
            st.write(row["input_text"])
            suggested = (
                f"Section {row['suggested_section']}"
                if row["suggested_section"] is not None
                else "No suggested section"
            )
            selected = SECTION_BY_NUMBER.get(row["selected_section"])
            st.caption(
                f"User verdict: {row['verdict']} · Suggested: {suggested} · "
                f"Selected: Section {selected.number} — {selected.title}"
            )
            st.caption(
                f"Classifier: {row['suggested_classifier'] or '—'} → "
                f"{row['selected_classifier'] or '—'} "
                f"({row['classifier_verdict'] or '—'})"
            )
            approve, reject = st.columns(2)
            if approve.button("Approve for training", key=f"approve_{row['id']}"):
                repository.set_status(row["id"], "approved")
                auth.audit(username, "feedback_approved", f"feedback_id={row['id']}")
                st.rerun()
            if reject.button("Reject", key=f"reject_{row['id']}"):
                repository.set_status(row["id"], "rejected")
                auth.audit(username, "feedback_rejected", f"feedback_id={row['id']}")
                st.rerun()


left, right = st.columns([7, 1])
with left:
    st.markdown(
        """
        <div class="topbar">
          <div class="judex-brand">
            <div class="judex-mark" aria-label="Judex legal guide">⚖</div>
            <div>
              <div class="judex-name">Judex</div>
              <div class="judex-tagline">BNS Section Discovery</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    with st.popover("About"):
        st.caption("How Judex learns")
        st.write(
            "Judex combines weighted keywords, text similarity, and a small ML "
            "classifier trained only on admin-approved feedback."
        )
        st.caption(f"Catalogue: {len(SECTIONS)} BNS sections · curated complaint training enabled.")
        st.markdown(f"[Official BNS source]({OFFICIAL_BNS_URL})")

st.markdown(
    f"""
    <section class="hero">
      <div class="eyebrow">Bharatiya Nyaya Sanhita · intelligent discovery</div>
      <div class="hero-title">Turn a complaint into a clearer legal starting point.</div>
      <div class="hero-copy">Describe the incident in plain English or simple Hinglish. Include what happened, who was involved, where/when it happened, money or property involved, and any threats or injuries.</div>
      <div class="stat-row">
        <span class="stat-chip"><b>{len(SECTIONS)}</b> BNS sections</span>
        <span class="stat-chip"><b>{len(CLASSIFIERS)}</b> complaint categories</span>
        <span class="stat-chip"><b>AI-assisted</b> classification</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="legal-warning">
      <div class="warning-icon">⚠</div>
      <div>
        <strong>Important legal notice</strong><br>
        Judex is a classification and information helper only. It is not a substitute for a lawyer
        and does not provide a definitive determination of which Bharatiya Nyaya Sanhita (BNS)
        provision applies. Please consult a qualified legal professional for legal advice.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="workspace-label">Describe the incident</div>', unsafe_allow_html=True)
with st.container(border=True):
    input_text = st.text_area(
        "Describe what happened",
        placeholder="Example: Someone called claiming to be my bank manager, asked for my OTP, and money was transferred from my account. They then threatened me when I tried to complain.",
        height=140,
        help="Avoid sharing Aadhaar numbers, bank account details, passwords, OTPs, addresses, or other sensitive identifiers.",
    )
    st.caption("Tip: Write the actions, property or money involved, threats/force, and any online account or message. Do not include passwords, OTPs, or full account numbers.")
    analyse = st.button("Analyse complaint  →", type="primary", use_container_width=True)
    if analyse:
        if len(input_text.strip()) < 12:
            st.error("Please enter a little more detail (at least 12 characters).")
        else:
            repository = get_repository()
            engine = build_engine(repository)
            analysis = engine.analyse(input_text)
            # Streamlit reruns on every button click. Retain the most recent
            # completed analysis so feedback and the evaluation board continue
            # to work after their own buttons trigger a rerun.
            st.session_state["latest_analysis"] = analysis
            st.session_state["latest_input_text"] = input_text


analysis = st.session_state.get("latest_analysis")
if analysis is not None:
    results = analysis.section_matches
    best = results[0] if results else None
    render_classifier_graph(analysis.classifier_probabilities)
    render_related_allegations(analysis)
    matcher = build_engine(get_repository()).matcher
    if not matcher.is_confident(best, results[1] if len(results) > 1 else None):
        st.info(
            "Judex could not confidently identify a supported BNS section from this "
            "description. Add facts such as the action, threats/force used, property, "
            "relationship, or injury."
        )
        if results:
            with st.expander("Show low-confidence possibilities"):
                for index, result in enumerate(results, start=1):
                    render_match(result, index)
    else:
        st.success("Judex found the following possible BNS match(es).")
        for index, result in enumerate(results, start=1):
            render_match(result, index)
        render_candidate_comparison(results)
    # Feedback is valuable for both confident and uncertain analyses. Keeping
    # it available in either case gives users a way to correct weak matches.
    top_classifier = max(
        analysis.classifier_probabilities,
        key=analysis.classifier_probabilities.get,
    )
    render_feedback(
        get_repository(),
        st.session_state["latest_input_text"],
        top_classifier,
        best.section.number if best is not None else None,
    )
    # Placed after both model outputs so users can clearly distinguish an
    # individual prediction from the project-level evaluation.
    render_evaluation_dashboard()

with st.sidebar:
    st.markdown(
        """
        <div class='admin-portal'>
          <div class='admin-kicker'>Protected access</div>
          <div class='admin-title'>Admin Portal</div>
          <div class='admin-copy'>Sign in to review feedback and protect the learning pipeline.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    auth = get_auth_repository()
    bootstrap_password = configured_secret("JUDEX_ADMIN_PASSWORD")
    bootstrap_username = configured_secret("JUDEX_ADMIN_USERNAME") or "admin0"
    if bootstrap_password:
        auth.bootstrap_admin(bootstrap_username, bootstrap_password)

    expires_at = st.session_state.get("admin_session_expires_at", 0.0)
    if expires_at <= time.time():
        st.session_state.pop("admin_session_expires_at", None)
        st.session_state.pop("admin_username", None)
        st.session_state.pop("admin_role", None)

    if st.session_state.get("admin_session_expires_at", 0.0) > time.time():
        username = st.session_state["admin_username"]
        st.success(f"Signed in as {username}")
        st.caption("Your session refreshes while you remain active and expires after 30 minutes of inactivity.")
        if st.button("Log out", use_container_width=True):
            auth.audit(username, "logout")
            st.session_state.pop("admin_session_expires_at", None)
            st.session_state.pop("admin_username", None)
            st.session_state.pop("admin_role", None)
            st.rerun()
        else:
            st.session_state["admin_session_expires_at"] = time.time() + auth.SESSION_MINUTES * 60
            render_admin(get_repository(), auth, username)
    elif not auth.has_users():
        st.caption(
            "Set `JUDEX_ADMIN_PASSWORD` (and optionally `JUDEX_ADMIN_USERNAME`) once to create the first admin account."
        )
    else:
        st.caption("Use the administrator credentials configured for this project.")
        with st.form("admin_login_form"):
            username = st.text_input("Admin username", value=bootstrap_username)
            password = st.text_input("Admin password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            authenticated, role, message = auth.authenticate(username, password)
            if authenticated:
                st.session_state["admin_session_expires_at"] = time.time() + auth.SESSION_MINUTES * 60
                st.session_state["admin_username"] = username.strip().lower()
                st.session_state["admin_role"] = role
                st.rerun()
            else:
                st.error(message)

