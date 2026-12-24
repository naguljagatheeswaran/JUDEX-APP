"""Streamlit entry point for Judex."""

from __future__ import annotations

import base64
import csv
import datetime as _dt
import hashlib
import html
import importlib
import inspect
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import MultipleLocator
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Streamlit hot-reload can keep an older imported module in memory after a
# deployment changes app.py. Refresh it when a newly added repository method
# is missing so the Control Room does not fail on a stale class.
import judex.feedback as _judex_feedback_module

if (
    not hasattr(_judex_feedback_module.FeedbackRepository, "add_approved_example")
    or not hasattr(_judex_feedback_module.AdminAuthRepository, "add_custom_rule")
):
    _judex_feedback_module = importlib.reload(_judex_feedback_module)

# Hot-reload can also leave an older matcher/engine in memory after a deploy,
# which fails when train_engine passes the newer constructor arguments.
import judex.matcher as _judex_matcher_module

_matcher_params = inspect.signature(_judex_matcher_module.BNSMatcher.__init__).parameters
if "curated_signature" not in _matcher_params or "extra_rules" not in _matcher_params:
    _judex_matcher_module = importlib.reload(_judex_matcher_module)
    import judex.engine as _judex_engine_module

    _judex_engine_module = importlib.reload(_judex_engine_module)

from judex.bns_details import get_bns_procedural_info
from judex.catalogue import OFFICIAL_BNS_URL, SECTION_BY_NUMBER, SECTIONS
from judex.classifiers import CLASSIFIERS, TopicClassifier
from judex.engine import JudexEngine
from judex.evaluate import evaluate_categories, evaluate_sections
from judex.feedback import (
    ADMIN_DIRECTORY,
    AdminAuthRepository,
    FeedbackRepository,
    admin_display_name,
    is_superadmin,
    role_at_least,
)
from judex.llm import LLMClient
from judex.matcher import BNSMatcher, Match, ScoringProfile
from judex.safety import build_complaint_draft, detect_safety_helplines, redact_pii
from judex.scenario_rules import RULES

if get_script_run_ctx() is None and __name__ == "__main__":
    print("Launching Streamlit app...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", __file__] + sys.argv[1:])
    sys.exit(0)


ROOT = Path(__file__).parent
DATABASE_PATH = Path(os.getenv("JUDEX_DB_PATH") or (ROOT / "data" / "judex_feedback.db"))
CURATED_TRAINING_PATH = ROOT / "data" / "curated_training.csv"
CURATED_HF_SUPPLEMENT_PATH = ROOT / "data" / "curated_hf_supplement.csv"


st.set_page_config(
    page_title="Judex | BNS Helper",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BG_PATH = ROOT / "assets" / "judex_background.png"
STATIC_BG_PATH = ROOT / "static" / "judex_background.webp"
if STATIC_BG_PATH.exists():
    # Served from /app/static and cached by the browser across reruns, instead
    # of re-embedding ~2.1 MB of base64 data in every script run.
    JUDEX_BG = "url('/app/static/judex_background.webp')"
else:
    try:
        _bg_b64 = base64.b64encode(BG_PATH.read_bytes()).decode("ascii")
        JUDEX_BG = f"url('data:image/png;base64,{_bg_b64}')"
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
      [data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
      .block-container { max-width:1180px; padding-top:1.2rem; padding-bottom:4.5rem; }
      h1,h2,h3,p,label,span { font-family:'DM Sans',sans-serif; }

      .topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:1.15rem; min-height:4.2rem; }
      .judex-brand { display:flex; align-items:center; gap:1rem; }
      .judex-mark { display:grid; place-items:center; width:3.8rem; height:3.8rem; border-radius:50%; background:radial-gradient(circle at 30% 25%, rgba(28,60,130,.72), rgba(7,14,32,.92)); box-shadow:0 8px 28px rgba(10,24,62,.55), 0 0 18px rgba(241,207,114,.14); flex-shrink:0; }
      .judex-name { color:#fcfbf6; font-family:'Playfair Display',serif; font-size:2.3rem; font-weight:800; line-height:1; letter-spacing:.14em; text-transform:uppercase; }
      .judex-tagline { color:#c9d6f0; font-family:'DM Mono',monospace; font-size:.66rem; letter-spacing:.26em; margin-top:.32rem; text-transform:uppercase; }
      .judex-divider { display:flex; align-items:center; gap:.55rem; margin-top:.34rem; }
      .judex-divider-line { flex:1; height:1px; background:linear-gradient(90deg, rgba(241,207,114,.75), rgba(241,207,114,.25)); }
      .judex-divider-line.right { background:linear-gradient(90deg, rgba(241,207,114,.25), rgba(241,207,114,.75)); }
      .judex-diamond { width:6px; height:6px; background:var(--gold); transform:rotate(45deg); flex-shrink:0; }

      .hero { position:relative; overflow:hidden; margin-bottom:1rem; padding:1.55rem 1.65rem 1.4rem; border:1px solid rgba(215,179,90,.26); border-radius:22px; background:linear-gradient(135deg,rgba(13,26,55,.84),rgba(5,10,21,.74)); box-shadow:0 22px 65px rgba(0,0,0,.27), inset 0 1px rgba(255,255,255,.05); }
      .hero::after { content:""; position:absolute; width:240px; height:240px; right:-80px; top:-105px; border-radius:50%; background:radial-gradient(circle,rgba(211,176,85,.16),transparent 66%); }
      .eyebrow { color:#d8b85f; font-family:'DM Mono',monospace; text-transform:uppercase; font-size:.67rem; letter-spacing:.13em; margin-bottom:.48rem; }
      .hero-title { font-family:'Playfair Display',serif; font-size:2.1rem; line-height:1.08; color:#fcfbf5; margin:0; font-weight:700; }

      /* ---- Public click-to-open left drawer ---- */
      html { scroll-behavior:smooth; }
      .anchor-point { height:0; scroll-margin-top:5rem; }
      details.public-edge-drawer { position:fixed; left:0; top:0; bottom:0; z-index:200; pointer-events:none; }
      details.public-edge-drawer > summary {
        pointer-events:auto; list-style:none; cursor:pointer; position:absolute; left:0; top:50%;
        transform:translateY(-50%); width:2.45rem; min-height:8.5rem;
        display:flex; align-items:center; justify-content:center;
        writing-mode:vertical-rl; text-orientation:mixed; letter-spacing:.22em;
        background:linear-gradient(160deg,rgba(20,61,147,.92),rgba(6,14,32,.95));
        border:1px solid rgba(241,207,114,.42); border-left:none; border-radius:0 14px 14px 0;
        box-shadow:8px 0 28px rgba(0,0,0,.35); color:#ffe9ac;
        font-family:'DM Mono',monospace; font-size:.72rem; font-weight:500; text-transform:uppercase;
      }
      details.public-edge-drawer > summary::-webkit-details-marker { display:none; }
      details.public-edge-drawer > summary:hover { background:linear-gradient(160deg,#245fca,#102452); }
      details.public-edge-drawer[open] > summary { left:14.6rem; border-radius:14px 0 0 14px; border-left:1px solid rgba(241,207,114,.42); border-right:none; }
      .edge-drawer-panel {
        pointer-events:auto; position:absolute; left:0; top:0; bottom:0; width:14.6rem;
        overflow-y:auto; padding:1.1rem .95rem 2rem;
        background:linear-gradient(180deg,rgba(9,20,44,.97),rgba(4,9,21,.98));
        border-right:1px solid rgba(241,207,114,.3); box-shadow:14px 0 45px rgba(0,0,0,.45);
      }
      .edge-drawer-title { color:#f1cf72; font-family:'Playfair Display',serif; font-size:1.05rem; margin-bottom:.15rem; }
      .edge-drawer-sub { color:#a7bbe6; font-family:'DM Mono',monospace; font-size:.62rem; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.9rem; }
      .edge-drawer-group { color:#c9d6f0; font-family:'DM Mono',monospace; font-size:.62rem; letter-spacing:.14em; text-transform:uppercase; margin:1rem 0 .45rem; padding-bottom:.3rem; border-bottom:1px solid rgba(121,149,203,.22); }
      .edge-drawer-panel a {
        display:block; padding:.48rem .6rem; margin:.2rem 0; border-radius:9px;
        color:#e8eeff; text-decoration:none; font-family:'DM Sans',sans-serif; font-size:.84rem;
        border:1px solid transparent; transition:all .15s ease;
      }
      .edge-drawer-panel a:hover { background:rgba(36,95,202,.28); border-color:rgba(241,207,114,.4); color:#fff4cc; }
      @media (max-width:1399px) { details.public-edge-drawer { display:none; } }
      .hero-copy { color:#b7c5df; font-size:.94rem; max-width:760px; margin-top:.65rem; line-height:1.6; }
      .stat-row { display:flex; gap:.62rem; flex-wrap:wrap; margin-top:1rem; }
      .stat-chip { display:inline-flex; align-items:center; gap:.42rem; padding:.42rem .72rem; border:1px solid rgba(118,154,230,.22); border-radius:999px; background:rgba(16,36,81,.52); color:#dfe8fb; font-size:.74rem; }
      .stat-chip b { color:var(--gold2); font-weight:700; }

      .legal-warning { display:flex; align-items:flex-start; gap:.85rem; margin:0 0 1rem; padding:.88rem 1.04rem; border:1px solid rgba(212,168,74,.56); border-left:4px solid #d4a84a; border-radius:13px; background:linear-gradient(135deg,rgba(52,39,13,.88),rgba(10,18,37,.87)); color:#ece4c9; font-size:.84rem; line-height:1.5; box-shadow:0 10px 30px rgba(0,0,0,.2); }
      .legal-warning strong { color:#f2cb67; } .warning-icon { color:#f2cb67; font-size:1.25rem; }
      .workspace-label { color:#dce7ff; font-family:'DM Mono',monospace; font-size:.96rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin-bottom:.55rem; text-shadow:0 1px 10px rgba(0,0,0,.22); }

      .admin-portal { position:relative; overflow:hidden; padding:1.45rem 1.6rem; margin:0 0 1.15rem; border:1px solid rgba(241,207,114,.36); border-radius:20px; background:linear-gradient(135deg,rgba(23,50,108,.78),rgba(8,16,33,.92)); box-shadow:0 18px 46px rgba(0,0,0,.32); }
      .admin-portal::after { content:""; position:absolute; width:220px; height:220px; top:-105px; right:-65px; border-radius:50%; background:radial-gradient(circle,rgba(241,207,114,.22),transparent 68%); pointer-events:none; }
      .admin-kicker { color:#f1cf72; font-family:'DM Mono',monospace; font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; }
      .admin-title { position:relative; z-index:1; color:#fff9e5; font-family:'Playfair Display',serif; font-size:1.95rem; font-weight:800; margin:.22rem 0 .35rem; }
      .admin-copy { position:relative; z-index:1; color:#c7d5f1; font-size:.88rem; line-height:1.5; max-width:740px; }
      .admin-meta { display:flex; align-items:center; gap:.6rem; flex-wrap:wrap; margin-top:.85rem; position:relative; z-index:1; }
      .role-pill { display:inline-flex; align-items:center; gap:.35rem; padding:.3rem .7rem; border-radius:999px; border:1px solid rgba(241,207,114,.45); background:rgba(241,207,114,.14); color:#fff1c1; font-family:'DM Mono',monospace; font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; }
      .session-pill { display:inline-flex; align-items:center; padding:.3rem .7rem; border-radius:999px; border:1px solid rgba(118,154,230,.28); background:rgba(16,36,81,.55); color:#cfe0ff; font-size:.74rem; }
      .authority-pill { display:inline-flex; align-items:center; padding:.3rem .7rem; border-radius:999px; border:1px solid rgba(255,225,138,.55); background:linear-gradient(110deg,rgba(132,92,20,.55),rgba(72,48,10,.55)); color:#ffe9ac; font-family:'DM Mono',monospace; font-size:.68rem; letter-spacing:.06em; text-transform:uppercase; }
      .console-card { position:relative; overflow:hidden; margin:.2rem 0 1rem; padding:1.15rem 1.3rem; border:1px solid rgba(241,207,114,.42); border-radius:18px; background:linear-gradient(135deg,rgba(63,45,12,.72),rgba(10,18,36,.9)); }
      .console-card h3 { color:#ffeab0; font-family:'Playfair Display',serif; margin:.1rem 0 .4rem; }
      .console-card p { color:#d8dccb; font-size:.88rem; line-height:1.55; margin:.25rem 0; }

      [data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,rgba(12,21,41,.75),rgba(5,10,21,.82)); border:1px solid rgba(113,150,224,.21) !important; border-radius:17px !important; box-shadow:0 14px 42px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.025); padding:.25rem; }
      [data-testid="stTextArea"] label, [data-testid="stTextInput"] label { color:#dbe7ff; font-weight:600; font-size:.9rem; }
      .stTextArea textarea, .stTextInput input { background:rgba(4,10,22,.88); border:1px solid #6483c6; border-radius:12px; color:#f4f7ff; }
      .stTextArea textarea { font-size:1rem; padding:1rem 1.05rem; line-height:1.55; box-shadow:inset 0 1px 10px rgba(0,0,0,.18); }
      .classifier-primary { color:#f4e6b0; font-size:1.06rem; font-weight:800; letter-spacing:.01em; margin:.15rem 0 .8rem; }
      .stTextArea textarea::placeholder, .stTextInput input::placeholder { color:#7e93b7; }
      .stTextArea textarea:focus, .stTextInput input:focus { border-color:#6393ee; box-shadow:0 0 0 3px rgba(72,126,255,.16),0 8px 24px rgba(0,0,0,.16); }

      .stButton > button, [data-testid="stPopover"] > button { background:linear-gradient(110deg,#143d93,#245fca); border:1px solid rgba(154,186,247,.20); border-radius:12px; box-shadow:0 10px 25px rgba(17,51,122,.32); color:white; font-weight:700; min-height:2.75rem; transition:all .18s ease; }
      .stButton > button:hover, [data-testid="stPopover"] > button:hover { background:linear-gradient(110deg,#173e94,#2d6bd7); transform:translateY(-1px); border-color:rgba(241,216,141,.65); color:white; }
      [data-testid="stFormSubmitButton"] > button, [data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stPopover"] button { background:linear-gradient(110deg,#143d93,#245fca) !important; border:1px solid rgba(154,186,247,.20) !important; border-radius:12px; color:white !important; font-weight:700; }
      [data-testid="stFormSubmitButton"] > button:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover, [data-testid="stPopover"] button:hover { background:linear-gradient(110deg,#173e94,#2d6bd7) !important; border-color:rgba(241,216,141,.65) !important; }
      [data-baseweb="tab-highlight"] { background:#f1cf72 !important; }
      [data-testid="stSlider"] [role="slider"] { background:#245fca !important; }
      .stButton > button:focus-visible, .stTextArea textarea:focus-visible, [data-baseweb="select"]:focus-within { outline:3px solid #ffe18a !important; outline-offset:3px; }

      [data-testid="stTabs"] [role="tablist"] { gap:.45rem; border-bottom:1px solid rgba(121,149,203,.2); padding-bottom:.35rem; }
      [data-testid="stTabs"] [role="tab"] { border-radius:10px; padding:.45rem .9rem; color:#c6d5f2; font-weight:600; }
      [data-testid="stTabs"] [aria-selected="true"] { background:rgba(36,95,202,.28); color:#fff4cc !important; border:1px solid rgba(241,207,114,.35); }

      [data-testid="stDialog"] [role="dialog"] { background:linear-gradient(155deg,#0c1730,#060c1a); border:1px solid rgba(241,207,114,.32); border-radius:18px; color:#f4f7ff; }
      .result-note { color:#dce8ff; line-height:1.55; font-size:.9rem; }
      .allegation-card { border-left:3px solid var(--gold); padding:.75rem .9rem; background:rgba(16,36,81,.45); border-radius:0 12px 12px 0; margin:.45rem 0; }
      [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(27,61,129,.23),rgba(9,18,36,.44)); border:1px solid rgba(114,151,232,.20); border-radius:12px; padding:.62rem .82rem; }
      [data-testid="stMetricLabel"] { color:#a7bbe6; font-size:.74rem; } [data-testid="stMetricValue"] { color:#f0d889; font-family:'DM Mono',monospace; font-size:1.25rem; }
      [data-testid="stExpander"] { border:1px solid rgba(108,143,214,.20); border-radius:14px; background:rgba(8,14,28,.48); }
      [data-testid="stAlert"] { border-radius:12px; } hr { border-color:rgba(121,149,203,.16) !important; }

      /* UI refinements — feedback cards, escalation guide, section headers */
      .feedback-card-head { display:flex; align-items:center; justify-content:space-between; gap:.5rem; margin:.1rem 0 .35rem; }
      .review-card-label { color:#f1cf72; font-family:'DM Mono',monospace; font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; margin-top:.55rem; }
      .escalation-radio [role="radiogroup"] { gap:.6rem; }
      .escalation-radio [role="radio"] { border-radius:10px !important; }
      .section-header { display:flex; align-items:center; gap:.55rem; margin:.7rem 0 .45rem; }
      .section-header .icon { color:#f1cf72; font-size:1.1rem; flex-shrink:0; }
      .section-header .title { color:#fff9e5; font-family:'Playfair Display',serif; font-size:1.35rem; font-weight:700; letter-spacing:.02em; }
      .section-header .sub { color:#9fb2d4; font-size:.8rem; font-family:'DM Mono',monospace; margin-left:auto; }
      .action-row { display:flex; gap:.5rem; margin-top:.2rem; }
      .soft-caption { color:#8a9ab3; font-family:'DM Mono',monospace; font-size:.72rem; letter-spacing:.06em; }

      /* Sample complaint chips */
      .st-key-sample_0 button, .st-key-sample_1 button, .st-key-sample_2 button, .st-key-sample_3 button {
        background:linear-gradient(110deg,#143d93,#245fca) !important;
        border:1px solid rgba(154,186,247,.20) !important;
        color:white !important;
        font-size:.82rem !important;
        font-weight:600 !important;
        min-height:2.5rem !important;
        border-radius:10px !important;
        text-align:left !important;
        padding:.55rem .8rem !important;
        white-space:normal !important;
      }
      .st-key-sample_0 button:hover, .st-key-sample_1 button:hover,
      .st-key-sample_2 button:hover, .st-key-sample_3 button:hover {
        background:linear-gradient(110deg,#173e94,#2d6bd7) !important;
        border-color:rgba(241,216,141,.65) !important;
      }

      /* Why-this-section breakdown */
      .term-row { display:flex; flex-wrap:wrap; gap:.35rem; margin:.2rem 0 .55rem; }
      .term-pill { display:inline-flex; align-items:center; padding:.18rem .55rem; border-radius:999px; border:1px solid rgba(241,207,114,.45); background:rgba(241,207,114,.12); color:#ffe9ac; font-family:'DM Mono',monospace; font-size:.68rem; }
      .evidence-text { line-height:1.8; font-size:.92rem; color:#e8eeff; background:rgba(4,10,22,.62); border:1px solid rgba(100,131,198,.28); border-radius:12px; padding:.85rem 1rem; }
      .evidence-text mark { background:rgba(241,207,114,.32); color:#fff6d8; border-radius:4px; padding:0 .18rem; box-shadow:inset 0 0 0 1px rgba(241,207,114,.42); }
      .why-formula { color:#b9c7e4; font-family:'DM Mono',monospace; font-size:.7rem; letter-spacing:.03em; margin-top:.2rem; }

      /* BNS lookup rows */
      .bns-lookup-row {
        border:1px solid rgba(100,131,198,.25);
        border-radius:10px;
        padding:.55rem .75rem;
        margin:.35rem 0;
        background:rgba(4,10,22,.55);
        color:#f4f7ff;
        font-size:.88rem;
      }

      /* Lawyer recommendation card */
      .lawyer-card {
        position:relative; overflow:hidden; margin:1rem 0 1.2rem;
        padding:1.2rem 1.4rem 1.1rem; border:1px solid rgba(241,207,114,.42);
        border-radius:18px;
        background:linear-gradient(135deg,rgba(12,21,41,.78),rgba(6,12,26,.88));
        box-shadow:0 16px 46px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.03);
      }
      .lawyer-head { display:flex; align-items:center; gap:.7rem; margin-bottom:.75rem; }
      .lawyer-icon { width:2.1rem; height:2.1rem; border-radius:10px; display:grid; place-items:center;
        background:linear-gradient(135deg,#143d93,#245fca); color:#fff; font-size:1.15rem;
        box-shadow:0 6px 18px rgba(17,51,122,.35); flex-shrink:0; }
      .lawyer-kicker { color:#d8b85f; font-family:'DM Mono',monospace; font-size:.66rem;
        letter-spacing:.16em; text-transform:uppercase; margin:0 0 .25rem; }
      .lawyer-title { color:#fcfbf5; font-family:'Playfair Display',serif; font-size:1.35rem;
        font-weight:800; line-height:1.15; margin:0; letter-spacing:.02em; }
      .lawyer-why { color:#dce8ff; font-size:.88rem; line-height:1.6; margin:.5rem 0 0; }
      .lawyer-foot { color:#a7bbe6; font-size:.74rem; margin-top:.8rem; font-family:'DM Mono',monospace;
        letter-spacing:.05em; }

      @media (max-width:640px) { .block-container{padding:.8rem .75rem 3rem;} .hero{padding:1.2rem;} .hero-title{font-size:1.65rem;} .judex-name{font-size:1.9rem;} .stButton > button{min-height:3rem;font-size:.96rem;} [data-testid="stMetric"]{margin-bottom:.5rem;} }
    </style>
    """.replace("__BG__", JUDEX_BG),
    unsafe_allow_html=True,
)

# Distinct purple / obsidian theme injected only while admin0 is in the
# Control Room. Public analyser and other admin roles keep the royal blue look.
SUPERADMIN_THEME_CSS = """
<style>
  :root { --gold:#c084fc; --gold2:#e9d5ff; --blue:#a855f7; --text:#f5edff; --muted:#c4b5fd; }
  [data-testid="stAppViewContainer"]::before {
    background:
      radial-gradient(circle at 14% 10%, rgba(147,51,234,.28), transparent 34%),
      radial-gradient(circle at 86% 16%, rgba(88,28,135,.24), transparent 32%),
      radial-gradient(circle at 50% 92%, rgba(76,29,149,.16), transparent 46%),
      linear-gradient(180deg, #0b0514 0%, #07030e 55%, #040208 100%) !important;
  }
  h1,h2,h3,h4,p,label,span { color:#f3e8ff; }
  .judex-mark { background:radial-gradient(circle at 30% 25%, rgba(109,40,217,.78), rgba(12,5,24,.95)) !important;
    box-shadow:0 8px 28px rgba(60,12,110,.6), 0 0 22px rgba(192,132,252,.28) !important; }
  .judex-name { color:#f5e8ff !important; }
  .judex-tagline { color:#c9a9f5 !important; }
  .judex-divider-line { background:linear-gradient(90deg, rgba(192,132,252,.8), rgba(192,132,252,.25)) !important; }
  .judex-divider-line.right { background:linear-gradient(90deg, rgba(192,132,252,.25), rgba(192,132,252,.8)) !important; }
  .judex-diamond { background:#c084fc !important; }

  .admin-portal, .superadmin-portal {
    border:1px solid rgba(168,85,247,.48) !important;
    background:linear-gradient(135deg, rgba(59,20,104,.78), rgba(10,4,20,.95)) !important;
    box-shadow:0 22px 55px rgba(0,0,0,.45), inset 0 1px rgba(216,180,254,.08) !important;
  }
  .admin-portal::after { background:radial-gradient(circle, rgba(192,132,252,.28), transparent 68%) !important; }
  .admin-kicker { color:#d8b4fe !important; }
  .admin-title { color:#faf0ff !important; text-shadow:0 0 26px rgba(168,85,247,.35); }
  .admin-copy { color:#d9c8f2 !important; }
  .role-pill { border-color:rgba(192,132,252,.55) !important; background:rgba(147,51,234,.22) !important; color:#f3dcff !important; }
  .session-pill { border-color:rgba(168,85,247,.32) !important; background:rgba(46,16,82,.55) !important; color:#d8b4fe !important; }
  .authority-pill { border-color:rgba(216,180,254,.65) !important;
    background:linear-gradient(110deg,rgba(109,40,217,.65),rgba(59,7,100,.65)) !important; color:#f5e8ff !important; }
  .console-card { border:1px solid rgba(192,132,252,.42) !important;
    background:linear-gradient(135deg,rgba(74,29,128,.62),rgba(9,4,20,.94)) !important; }
  .console-card h3 { color:#ead4ff !important; }
  .console-card p { color:#d6c6ee !important; }

  [data-testid="stVerticalBlockBorderWrapper"] {
    background:linear-gradient(145deg,rgba(24,11,42,.82),rgba(7,3,15,.92)) !important;
    border:1px solid rgba(168,85,247,.28) !important;
  }
  [data-testid="stTextArea"] label, [data-testid="stTextInput"] label { color:#e9d5ff !important; }
  .stTextArea textarea, .stTextInput input { background:rgba(10,5,20,.94) !important;
    border:1px solid #7e22ce !important; color:#f7efff !important; }
  .stTextArea textarea::placeholder, .stTextInput input::placeholder { color:#9b82c4 !important; }
  .stTextArea textarea:focus, .stTextInput input:focus { border-color:#c084fc !important;
    box-shadow:0 0 0 3px rgba(168,85,247,.22), 0 8px 24px rgba(0,0,0,.3) !important; }
  [data-baseweb="select"] > div { background-color:#160b29 !important; border-color:rgba(168,85,247,.45) !important; color:#f3e8ff !important; }

  .stButton > button, [data-testid="stPopover"] > button {
    background:linear-gradient(110deg,#5b21b6,#9333ea) !important;
    border:1px solid rgba(216,180,254,.32) !important;
    box-shadow:0 10px 26px rgba(88,28,135,.42) !important; color:#fff !important; }
  .stButton > button:hover, [data-testid="stPopover"] > button:hover {
    background:linear-gradient(110deg,#6d28d9,#a855f7) !important;
    border-color:rgba(233,213,255,.75) !important; color:#fff !important; }
  [data-testid="stFormSubmitButton"] > button, [data-testid="stBaseButton-primaryFormSubmit"],
  [data-testid="stPopover"] button { background:linear-gradient(110deg,#5b21b6,#9333ea) !important;
    border:1px solid rgba(216,180,254,.32) !important; border-radius:12px; color:#fff !important; }
  [data-testid="stFormSubmitButton"] > button:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover,
  [data-testid="stPopover"] button:hover { background:linear-gradient(110deg,#6d28d9,#a855f7) !important;
    border-color:rgba(233,213,255,.75) !important; }
  [data-baseweb="tab-highlight"] { background:#c084fc !important; }
  [data-testid="stSlider"] [role="slider"] { background:#9333ea !important; }
  .stButton > button:focus-visible, .stTextArea textarea:focus-visible,
  [data-baseweb="select"]:focus-within { outline:3px solid #d8b4fe !important; }

  [data-testid="stTabs"] [role="tablist"] { border-bottom:1px solid rgba(168,85,247,.28) !important; }
  [data-testid="stTabs"] [role="tab"] { color:#c9b4e8 !important; }
  [data-testid="stTabs"] [aria-selected="true"] {
    background:rgba(147,51,234,.3) !important; color:#faf0ff !important;
    border:1px solid rgba(192,132,252,.55) !important; }
  [data-testid="stDialog"] [role="dialog"] { background:linear-gradient(155deg,#180b2b,#080312) !important;
    border:1px solid rgba(192,132,252,.42) !important; color:#f5edff !important; }
  [data-testid="stExpander"] { border:1px solid rgba(168,85,247,.3) !important; background:rgba(18,8,32,.68) !important; }
  [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(88,28,135,.28),rgba(12,5,24,.68)) !important;
    border:1px solid rgba(168,85,247,.32) !important; }
  [data-testid="stMetricLabel"] { color:#c4b5fd !important; }
  [data-testid="stMetricValue"] { color:#e9d5ff !important; }
  [data-testid="stAlert"] { border-radius:12px; }
  hr { border-color:rgba(168,85,247,.24) !important; }
  pre, code, [data-testid="stCode"] { background:#0b0514 !important; color:#e9d5ff !important;
    border:1px solid rgba(168,85,247,.28) !important; border-radius:12px !important; }
  [data-testid="stDataFrame"] { border:1px solid rgba(168,85,247,.25) !important; border-radius:12px !important; }
  .review-card-label, .section-header .icon, .section-header .title, .soft-caption { color:#d8b4fe !important; }
  .feedback-card-head { color:#e9d5ff !important; }
  .bns-lookup-row, .lawyer-card, .lawyer-title, .lawyer-why, .lawyer-kicker { border-color:rgba(168,85,247,.35) !important; color:#f3e8ff !important; }
  .evidence-text mark { background:rgba(192,132,252,.36) !important; color:#fdf4ff !important;
    box-shadow:inset 0 0 0 1px rgba(216,180,254,.5) !important; }
  .term-pill { border-color:rgba(192,132,252,.5) !important;
    background:rgba(147,51,234,.2) !important; color:#f3dcff !important; }
</style>
"""


#: Persistent left navigation rail for the Control Room; replaces the centre
#: horizontal section picker on narrow screens while keeping the fixed rail for
#: desktop widths. Sections render from admin_active_tab directly (st.tabs cannot
#: be driven programmatically, which made rail clicks look dead).
ADMIN_RAIL_CSS = """
<style>
  @media (min-width:1400px) {
    .st-key-admin_left_rail {
      position:fixed !important; left:1rem; top:50%; transform:translateY(-50%);
      width:13rem; z-index:80; padding:.75rem; border-radius:16px;
      background:linear-gradient(160deg,rgba(10,24,52,.96),rgba(4,9,21,.97));
      border:1px solid rgba(241,207,114,.3); box-shadow:0 18px 50px rgba(0,0,0,.45);
    }
    .st-key-admin_left_rail .stButton > button {
      text-align:left !important; font-size:.82rem !important; min-height:2.15rem !important;
      padding:.4rem .7rem !important; border-radius:10px !important; margin:.18rem 0 !important;
      background:rgba(20,61,147,.32) !important; border:1px solid rgba(154,186,247,.24) !important;
      color:#e8eeff !important; box-shadow:none !important;
    }
    .st-key-admin_left_rail .stButton > button:hover {
      background:rgba(36,95,202,.45) !important; border-color:rgba(241,207,114,.55) !important;
    }
    .st-key-admin_left_rail .stButton > button[kind="primary"] {
      background:linear-gradient(110deg,#143d93,#245fca) !important;
      border-color:rgba(241,207,114,.75) !important; color:#fff4cc !important;
    }
    .st-key-admin_section_picker { display:none !important; }
    .block-container { padding-left:15.5rem !important; }
  }
  @media (max-width:1399px) {
    .st-key-admin_left_rail { display:none !important; }
  }
</style>
"""

ADMIN_RAIL_SUPERADMIN_CSS = """
<style>
  @media (min-width:1400px) {
    .st-key-admin_left_rail {
      background:linear-gradient(160deg,rgba(24,11,43,.96),rgba(8,3,18,.97)) !important;
      border-color:rgba(192,132,252,.4) !important;
    }
    .st-key-admin_left_rail .stButton > button {
      background:rgba(88,28,135,.28) !important; border-color:rgba(168,85,247,.3) !important;
      color:#f3e8ff !important;
    }
    .st-key-admin_left_rail .stButton > button:hover {
      background:rgba(147,51,234,.4) !important; border-color:rgba(216,180,254,.6) !important;
    }
    .st-key-admin_left_rail .stButton > button[kind="primary"] {
      background:linear-gradient(110deg,#5b21b6,#9333ea) !important;
      border-color:rgba(216,180,254,.8) !important; color:#faf0ff !important;
    }
  }
</style>
"""


def _database_target() -> str | Path:
    if os.getenv("JUDEX_DB_PATH"):
        return DATABASE_PATH
    return configured_secret("JUDEX_DATABASE_URL") or configured_secret("DATABASE_URL") or DATABASE_PATH


def get_repository() -> FeedbackRepository:
    return FeedbackRepository(_database_target())


def get_auth_repository() -> AdminAuthRepository:
    return AdminAuthRepository(_database_target())


def configured_secret(name: str) -> str | None:
    """Read local environment first, then Streamlit's deployment secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        configured = st.secrets.get(name)
    except (AttributeError, FileNotFoundError, KeyError, StreamlitSecretNotFoundError):
        return None
    return str(configured) if configured else None


def get_llm_client() -> LLMClient | None:
    """Build the optional LLM client from env/secrets, or None when not configured."""
    model = configured_secret("JUDEX_LLM_MODEL")
    if not model:
        return None
    return LLMClient(
        model=model,
        base_url=configured_secret("JUDEX_LLM_BASE_URL") or "http://localhost:11434/v1",
        api_key=configured_secret("JUDEX_LLM_API_KEY") or "",
    )


def bootstrap_configured_admins(auth: AdminAuthRepository) -> None:
    """Provision configured admins from env or deployment secrets once per session."""
    if st.session_state.get("_admins_bootstrapped"):
        return
    primary_username = configured_secret("JUDEX_ADMIN_USERNAME") or "admin0"
    primary_password = configured_secret("JUDEX_ADMIN_PASSWORD")
    primary_hash = configured_secret("JUDEX_ADMIN_PASSWORD_HASH")
    if primary_hash:
        auth.configure_admin_hash(primary_username, primary_hash)
    elif primary_password:
        auth.ensure_admin(primary_username, primary_password)

    for ordinal in ("SECOND", "THIRD", "FOURTH"):
        username = configured_secret(f"JUDEX_{ordinal}_ADMIN_USERNAME")
        password = configured_secret(f"JUDEX_{ordinal}_ADMIN_PASSWORD")
        if username and password:
            auth.ensure_admin(username, password)
    # Named accounts may predate the hierarchy; repair them once so that
    # deliberate role changes made later in the console are preserved.
    auth.ensure_named_admin_hierarchy()
    st.session_state["_admins_bootstrapped"] = True


def _clear_admin_session() -> None:
    for key in (
        "admin_session_expires_at",
        "admin_username",
        "admin_role",
        "what_if_profile",
    ):
        st.session_state.pop(key, None)
    st.session_state["view_mode"] = "analyser"


def _start_admin_session(username: str, role: str | None) -> None:
    st.session_state["admin_session_expires_at"] = (
        time.time() + AdminAuthRepository.SESSION_MINUTES * 60
    )
    st.session_state["admin_username"] = username.strip().lower()
    st.session_state["admin_role"] = role or "reviewer"
    st.session_state["view_mode"] = "admin"


def _active_admin_session(auth: AdminAuthRepository) -> tuple[str, str] | None:
    expires_at = st.session_state.get("admin_session_expires_at", 0.0)
    username = st.session_state.get("admin_username")
    if not username or expires_at <= time.time():
        if username:
            _clear_admin_session()
            st.session_state["_session_expired_notice"] = True
        return None
    live_role = auth.get_active_role(str(username))
    if live_role is None:
        _clear_admin_session()
        return None
    st.session_state["admin_role"] = live_role
    st.session_state["admin_session_expires_at"] = time.time() + auth.SESSION_MINUTES * 60
    return str(username), live_role


@st.cache_data(show_spinner=False)
def curated_data_signature() -> str:
    """Cheap content signature for the bundled curated datasets."""
    digest = hashlib.sha256()
    for path in (CURATED_TRAINING_PATH, CURATED_HF_SUPPLEMENT_PATH):
        if path.exists():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


@st.cache_data(show_spinner=False, ttl=30)
def load_custom_rules_map() -> dict[int, tuple[tuple[str, float], ...]]:
    """Active admin-authored fact-pattern rules, refreshed shortly after edits."""
    try:
        rows = get_auth_repository().list_custom_rules(enabled_only=True)
    except Exception:
        return {}
    grouped: dict[int, list[tuple[str, float]]] = {}
    for row in rows:
        grouped.setdefault(int(row["section_number"]), []).append(
            (str(row["phrase"]), float(row["weight"]))
        )
    return {number: tuple(items) for number, items in grouped.items()}


@st.cache_resource(show_spinner=False)
def train_engine(
    approved_section_examples: tuple[tuple[str, int], ...],
    approved_classifier_examples: tuple[tuple[str, str], ...],
    curated_version: str,
    custom_rules: dict[int, tuple[tuple[str, float], ...]],
) -> JudexEngine:
    """Cache the learner and rebuild it only when reviewed training data changes.

    Curated training is read inside this cached function so Streamlit does not
    hash ~29,000 tuples on every call just to look up the cache key.
    """

    return JudexEngine(
        BNSMatcher(
            approved_examples=approved_section_examples,
            curated_examples=load_curated_training(),
            curated_signature=curated_version,
            extra_rules=custom_rules,
        ),
        approved_classifier_examples=approved_classifier_examples,
    )


@st.cache_data(show_spinner=False)
def load_curated_training() -> tuple[tuple[str, int], ...]:
    rows = []
    for path in (CURATED_TRAINING_PATH, CURATED_HF_SUPPLEMENT_PATH):
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8", newline="") as f:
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
        curated_data_signature(),
        load_custom_rules_map(),
    )


# ---------------------------------------------------------------------------
# Escalation guide — whom to contact and what steps to take, by scenario
# ---------------------------------------------------------------------------

ESCALATION_SCENARIOS: tuple[dict[str, object], ...] = (
    {
        "id": "violent",
        "label": "⚠️ Serious / violent offense",
        "when": "Complaint suggests violence, threat, assault, or immediate danger to a person.",
        "contact": "Police — 100 (emergency) · 112 (universal emergency) · nearest police station",
        "steps": (
            "Preserve the complaint exactly as received — do not edit or delete it.",
            "Call 100 or 112 immediately if there is an ongoing threat to life or safety.",
            "Share the complaint text and any details with the responding officer.",
            "Note the FIR/diary number and officer's name for follow-up.",
        ),
    },
    {
        "id": "cyber",
        "label": "💻 Cyber fraud / financial crime",
        "when": "Complaint involves online fraud, phishing, unauthorized transactions, or identity theft.",
        "contact": "Cyber Crime Cell — cybercrime.gov.in · your bank's fraud helpline · 1930 (financial fraud helpline)",
        "steps": (
            "Do not share OTPs, passwords, or PAN/Aadhaar details with anyone claiming to help.",
            "Freeze or block the affected bank account/card immediately via your bank's helpline.",
            "File a complaint at cybercrime.gov.in with screenshots and transaction IDs.",
            "Change passwords on all linked email and banking accounts.",
        ),
    },
    {
        "id": "domestic",
        "label": "🚺 Domestic abuse / women's safety",
        "when": "Complaint involves domestic violence, harassment, or abuse against women or children.",
        "contact": "Women's helpline — 181 · 112 (emergency) · local women's protection officer",
        "steps": (
            "Contact 181 (women's helpline) or 112 (emergency) for immediate assistance.",
            "Reach out to a local women's shelter or protection officer for safe housing.",
            "Document incidents with dates, times, and any evidence (messages, photos).",
            "Consider filing a complaint under the Protection of Women from Domestic Violence Act.",
        ),
    },
    {
        "id": "general",
        "label": "❓ General / not sure",
        "when": "Complaint is unclear, minor, or you are unsure which authority applies.",
        "contact": "District Legal Services Authority · local police station (non-emergency) · 112",
        "steps": (
            "Record the complaint details and any supporting evidence in writing.",
            "Visit or call the local police station for guidance on the correct process.",
            "Contact the District Legal Services Authority for free legal aid and advice.",
            "Escalate to a senior officer if no response is received within 7 days.",
        ),
    },
)


def render_escalation_guide() -> None:
    """Scenario-based escalation card: whom to contact and what steps to take."""
    st.markdown("#### 📞 Escalation — whom to contact & what to do")
    st.caption(
        "The right contact and steps depend on the situation. Pick the scenario that fits, "
        "then follow the steps below."
    )
    scenario_options = [s["label"] for s in ESCALATION_SCENARIOS]
    choice = st.radio(
        "What kind of situation is this?",
        scenario_options,
        index=0,
        key="escalation_scenario_choice",
        horizontal=True,
        label_visibility="collapsed",
    )
    scenario = next(s for s in ESCALATION_SCENARIOS if s["label"] == choice)
    st.markdown(
        f"""
        <div style='border:1px solid rgba(241,207,114,.35); border-radius:16px;
             padding:1rem 1.25rem; margin:.5rem 0;
             background:linear-gradient(135deg,rgba(23,42,90,.72),rgba(6,14,30,.88));
             box-shadow:0 12px 36px rgba(0,0,0,.28);'>
          <div style='color:#f1cf72; font-family:\"DM Mono\",monospace; font-size:.72rem;
               letter-spacing:.12em; text-transform:uppercase; margin-bottom:.35rem;'>
            {scenario['when']}
          </div>
          <div style='display:flex; align-items:flex-start; gap:.75rem; margin:.25rem 0 .5rem;'>
            <span style='color:#ffeab0; font-weight:800;'>📞 Contact:</span>
            <div style='color:#c7d5f1; font-size:.9rem;'>{scenario['contact']}</div>
          </div>
          <div style='margin-top:.45rem;'>
            <div style='color:#f1cf72; font-family:\"DM Mono\",monospace; font-size:.72rem;
                 letter-spacing:.12em; text-transform:uppercase; margin-bottom:.3rem;'>
            Suggested steps
            </div>
            <ol style='color:#c7d5f1; font-size:.88rem; line-height:1.6; margin:.1rem 0 0 1.1rem; padding:0;'>
        """,
        unsafe_allow_html=True,
    )
    for step in scenario["steps"]:
        st.markdown(f"<li style='margin-bottom:.25rem;'>{step}</li>", unsafe_allow_html=True)
    st.markdown("</ol></div>", unsafe_allow_html=True)
    st.caption("If someone is in immediate danger, call 112 or your local emergency number first.")


# ---------------------------------------------------------------------------
# Superadmin What-if Lab
# ---------------------------------------------------------------------------

WHAT_IF_CASES_PATH = ROOT / "tests" / "data" / "evaluation_cases.csv"


@st.cache_resource(show_spinner=False)
def lab_topic_classifier() -> TopicClassifier:
    """Build the complaint classifier once for the sandbox harness."""
    return TopicClassifier()


@st.cache_data(show_spinner=False)
def what_if_report(
    rule_weight: float,
    semantic_weight: float,
    learned_weight: float,
    classifier_weight: float,
    min_confidence: int,
    runner_up_gap: int,
) -> tuple[dict[str, float | int], tuple[dict[str, object], ...]]:
    """Evaluate a temporary scoring profile on the 23 held-out section cases.

    Nothing here writes to the production matcher, the feedback database, or
    the cached live engine.
    """
    if not WHAT_IF_CASES_PATH.exists():
        return {}, ()
    rows: list[dict[str, str]] = []
    with open(WHAT_IF_CASES_PATH, "r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    matcher = BNSMatcher(
        profile=ScoringProfile(
            rule_weight=float(rule_weight),
            semantic_weight=float(semantic_weight),
            learned_weight=float(learned_weight),
            classifier_weight=float(classifier_weight),
            min_confidence=int(min_confidence),
            runner_up_gap=int(runner_up_gap),
        )
    )
    classifier = lab_topic_classifier()
    classifier_sections = {item.name: item.section_numbers for item in CLASSIFIERS}
    case_rows: list[dict[str, object]] = []
    top_1_hits = top_3_hits = uncertain = uncertain_hits = 0
    for row in rows:
        complaint = (row.get("complaint") or "").strip()
        section = (row.get("section") or "").strip()
        if not complaint or not section.isdigit():
            continue
        expected = int(section)
        probabilities = classifier.probabilities(complaint)
        ranked = matcher.rank(
            complaint,
            limit=3,
            classifier_probabilities=probabilities,
            classifier_sections=classifier_sections,
        )
        if not ranked:
            continue
        predicted = ranked[0].section.number
        top_1 = predicted == expected
        top_3 = expected in {item.section.number for item in ranked}
        confident = matcher.is_confident(ranked[0], ranked[1] if len(ranked) > 1 else None)
        top_1_hits += int(top_1)
        top_3_hits += int(top_3)
        uncertain += int(not confident)
        uncertain_hits += int((not confident) and top_1)
        case_rows.append(
            {
                "Complaint": complaint,
                "Expected": f"Section {expected}",
                "Model top": f"Section {predicted} — {ranked[0].section.title}",
                "Top-1": "✓" if top_1 else "✗",
                "Top-3": "✓" if top_3 else "✗",
                "Confident": "Yes" if confident else "No",
            }
        )
    total = len(case_rows)
    summary: dict[str, float | int] = {
        "total": total,
        "top1": top_1_hits / total if total else 0.0,
        "top3": top_3_hits / total if total else 0.0,
        "uncertain": uncertain / total if total else 0.0,
        "uncertain_correct": uncertain_hits / uncertain if uncertain else 0.0,
    }
    return summary, tuple(case_rows)


def render_what_if_lab() -> None:
    """Superadmin-only sandbox for weights and confidence gates."""
    with st.expander("🧪 What-if Lab · tweak the ranking, break nothing", expanded=False):
        st.caption(
            "Runs a temporary matcher against the same 23 held-out section cases used "
            "by the evaluation board. This sandbox adds category routing to every case, "
            "so its baseline can differ slightly from the production evaluation."
        )
        st.markdown("**Scoring weights**")
        weight_cols = st.columns(4)
        rule_weight = weight_cols[0].slider("Rules", 0.0, 1.0, 0.54, 0.01, key="lab_rule")
        semantic_weight = weight_cols[1].slider(
            "Semantic", 0.0, 1.0, 0.18, 0.01, key="lab_semantic"
        )
        learned_weight = weight_cols[2].slider(
            "Learned", 0.0, 1.0, 0.16, 0.01, key="lab_learned"
        )
        classifier_weight = weight_cols[3].slider(
            "Category", 0.0, 1.0, 0.12, 0.01, key="lab_classifier"
        )
        threshold_cols = st.columns(2)
        min_confidence = threshold_cols[0].slider(
            "Confidence floor", 0, 90, 50, 1, key="lab_floor",
            help="Below this score, Judex withholds a confident section result.",
        )
        runner_up_gap = threshold_cols[1].slider(
            "Runner-up gap", 0, 30, 7, 1, key="lab_gap",
            help="A result closer than this to the runner-up is treated as ambiguous.",
        )
        weight_sum = rule_weight + semantic_weight + learned_weight + classifier_weight
        st.caption(f"Weight sum: {weight_sum:.2f}. Production defaults sum to 1.00.")
        run_col, reset_col = st.columns([2, 1])
        if run_col.button("Run what-if experiment", key="run_what_if", use_container_width=True):
            st.session_state["what_if_profile"] = (
                round(rule_weight, 2),
                round(semantic_weight, 2),
                round(learned_weight, 2),
                round(classifier_weight, 2),
                int(min_confidence),
                int(runner_up_gap),
            )
        if reset_col.button("Clear result", key="clear_what_if", use_container_width=True):
            st.session_state.pop("what_if_profile", None)
        profile = st.session_state.get("what_if_profile")
        if not profile:
            st.info("Set the sliders and run an experiment. Production is untouched.")
            return
        with st.spinner("Running the sandbox against 23 held-out cases..."):
            summary, case_rows = what_if_report(*profile)
            baseline, _ = what_if_report(0.54, 0.18, 0.16, 0.12, 50, 7)
        if not summary:
            st.error("The held-out sandbox file is missing or empty.")
            return
        st.caption(
            "Showing profile "
            f"rules {profile[0]:.2f} · semantic {profile[1]:.2f} · learned {profile[2]:.2f} · "
            f"category {profile[3]:.2f} · floor {profile[4]} · gap {profile[5]}."
        )
        metrics = st.columns(5)
        metrics[0].metric(
            "Top-1",
            f"{summary['top1']:.1%}",
            delta=f"{(summary['top1'] - baseline.get('top1', 0)) * 100:+.1f} pts",
        )
        metrics[1].metric(
            "Top-3",
            f"{summary['top3']:.1%}",
            delta=f"{(summary['top3'] - baseline.get('top3', 0)) * 100:+.1f} pts",
        )
        metrics[2].metric("Cases", int(summary["total"]))
        metrics[3].metric(
            "Uncertain",
            f"{summary['uncertain']:.1%}",
            delta=f"{(summary['uncertain'] - baseline.get('uncertain', 0)) * 100:+.1f} pts",
            delta_color="inverse",
        )
        metrics[4].metric(
            "Correct when uncertain",
            f"{summary['uncertain_correct']:.1%}",
        )
        st.dataframe(pd.DataFrame(case_rows), hide_index=True, use_container_width=True)
        st.caption(
            "Sandbox only. These sliders do not modify BNSMatcher defaults, the live "
            "engine, or the feedback database."
        )


def highlight_terms(text: str, terms: tuple[str, ...]) -> str:
    """Escape complaint text and wrap matched evidence terms in <mark>."""
    if not text:
        return ""
    cleaned: list[str] = []
    for term in terms:
        value = term.split(":", 1)[1].strip() if term.lower().startswith("section title:") else term
        value = value.strip()
        if len(value) >= 3:
            cleaned.append(value)
    cleaned = sorted(set(cleaned), key=len, reverse=True)
    if not cleaned:
        return html.escape(text)
    pattern = re.compile("|".join(re.escape(item) for item in cleaned), re.IGNORECASE)
    parts: list[str] = []
    last = 0
    for found in pattern.finditer(text):
        parts.append(html.escape(text[last:found.start()]))
        parts.append(f"<mark>{html.escape(found.group(0))}</mark>")
        last = found.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)


def render_signal_breakdown(
    match: Match, profile: ScoringProfile, input_text: str, rank: int
) -> None:
    """Show the four ranking signals, matched terms, and highlighted evidence."""
    signals = (
        ("⚖️", "Rule / Keyword Score", match.keyword_score, profile.rule_weight),
        ("🧭", "Semantic Similarity", match.semantic_score, profile.semantic_weight),
        ("🎓", "Learned Feedback Score", match.learned_score, profile.learned_weight),
        ("🧠", "Stage-1 Classifier Signal", match.classifier_score, profile.classifier_weight),
    )
    weighted_total = sum(raw * weight for _, _, raw, weight in signals)
    with st.expander(
        "❓ Why this section? · live signal breakdown",
        expanded=rank == 1,
    ):
        st.caption(
            "These are the four signals that produced this ranking. A signal's "
            "weighted points are its raw score multiplied by its production weight."
        )
        for icon, label, raw, weight in signals:
            contribution = raw * weight
            label_col, meta_col, points_col = st.columns([2.6, 1.3, 0.9])
            label_col.markdown(f"{icon} **{label}**")
            meta_col.caption(f"raw {raw:.3f} × weight {weight:.2f}")
            points_col.markdown(f"**{contribution * 100:.1f} pts**")
            st.progress(min(1.0, max(0.0, raw)))
        st.markdown(
            f"<div class='why-formula'>Weighted signals: {weighted_total * 100:.1f} pts → "
            f"evidence strength {match.confidence}% (routing and phrase boosts applied, "
            f"capped at 99%). Ranking signal only, not a legal probability.</div>",
            unsafe_allow_html=True,
        )
        if match.matched_terms:
            st.markdown("**Matched terms**")
            st.markdown(
                "<div class='term-row'>"
                + "".join(
                    f"<span class='term-pill'>{html.escape(term)}</span>"
                    for term in match.matched_terms
                )
                + "</div>",
                unsafe_allow_html=True,
            )
        if input_text.strip():
            st.markdown("**Your complaint, with this section's matched terms highlighted**")
            st.markdown(
                f"<div class='evidence-text'>{highlight_terms(input_text, match.matched_terms)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                "Submit the complaint first to see its matched terms highlighted in the text."
            )


def render_match(
    match: Match,
    rank: int,
    input_text: str = "",
    profile: ScoringProfile | None = None,
) -> None:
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
        render_signal_breakdown(match, profile or ScoringProfile(), input_text, rank)
        info = get_bns_procedural_info(match.section)
        with st.expander("Plain-language BNS details"):
            st.markdown(
                f"- **Punishment:** {info.punishment}\n"
                f"- **Cognizable:** {info.cognizable} · **Bailable:** {info.bailable}\n"
                f"- **Compoundable:** {info.compoundable} · **Triable by:** {info.triable_by}"
            )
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
            "BNS section": [f"{item.section.number} - {item.section.title}" for item in results],
            "Confidence": [item.confidence for item in results],
            "Rule": [round(item.keyword_score, 3) for item in results],
            "Semantic": [round(item.semantic_score, 3) for item in results],
            "Learned": [round(item.learned_score, 3) for item in results],
            "Classifier": [round(item.classifier_score, 3) for item in results],
        }
    )
    with st.expander("Compare possible sections"):
        _royal_bar_chart(comparison, "BNS section", "Confidence", "BNS candidate comparison")
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        st.caption(
            "Rule, semantic, learned, and classifier are the four weighted signals; "
            "confidence also includes routing and phrase boosts."
        )


def render_ai_explanation(narrative: str, top_classifier: str, results: list[Match]) -> None:
    """Optional LLM explainer over the deterministic shortlist.

    Hidden entirely unless an LLM is configured. The model only sees the
    candidate sections above and its output is validated before display, so
    the core Judex result never depends on it.
    """
    client = get_llm_client()
    if client is None or not client.available or not results:
        return
    with st.expander("🤖 AI explanation (optional · may be wrong · verify with official BNS)"):
        st.caption(
            "A language model explains and re-ranks the shortlist above. It can make mistakes and "
            "is not legal advice. Personal identifiers are redacted before any text is sent."
        )
        consent = st.checkbox(
            "I agree to send this complaint's redacted text to the configured AI service.",
            key="llm_consent",
        )
        if not st.button("Explain these results", key="llm_explain_btn"):
            return
        if not consent:
            st.warning("Tick the consent box first.")
            return
        with st.spinner("Asking the AI to explain the shortlist..."):
            explanation = client.explain(
                narrative,
                [item.section for item in results],
                top_classifier,
            )
        if explanation is None:
            st.info("The AI service is unavailable right now. The Judex results above are unaffected.")
            return
        for item in explanation.ranked:
            section = SECTION_BY_NUMBER.get(item.section)
            title = section.title if section is not None else ""
            st.markdown(f"- **BNS Section {item.section}** {title} — {item.reason}")
        if explanation.uncertain:
            st.warning(
                "The AI is not confident about this shortlist. Add more facts (threats, injury, "
                "property, relationship, where it happened)."
            )
        if explanation.missing_facts:
            st.caption("Details the AI says are missing: " + "; ".join(explanation.missing_facts))
        st.caption(f"Generated by {explanation.model}. It cannot add sections outside the shortlist.")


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


# ---------------------------------------------------------------------------
# Scenario-based "whom to contact & what to do" guidance.
# Shown after the BNS result so the user knows the concrete next steps.
# ---------------------------------------------------------------------------

SCENARIO_GUIDANCE: dict[str, dict[str, object]] = {
    "Theft": {
        "contacts": "Local Police Station · Dial 112 (Emergency) · Cyber Crime Cell (if phone/laptop was stolen online)",
        "steps": (
            "Visit the nearest police station and file a First Information Report (FIR).",
            "Share the IMEI number, purchase bill, and photos of the stolen item.",
            "If a phone was stolen, block the SIM and ask your service provider to trace the IMEI.",
            "Change passwords for accounts linked to the stolen device.",
        ),
    },
    "Cyber Fraud": {
        "contacts": "National Cyber Crime Reporting Portal (cybercrime.gov.in) · Dial 1930 (Cyber Helpline) · Your bank's fraud desk",
        "steps": (
            "Report immediately on the National Cyber Crime Reporting Portal or call 1930.",
            "Inform your bank and ask them to block/freeze the affected account or card.",
            "Save screenshots, transaction IDs, UPI references, and the fraudster's number/link as evidence.",
            "Do not share OTPs, passwords, or PAN/Aadhaar with anyone claiming to help recover funds.",
        ),
    },
    "Cyberbullying": {
        "contacts": "Cyber Crime Cell · Dial 1930 · School/college anti-ragging or grievance cell",
        "steps": (
            "Do not reply to or engage with the bully; block and report the account on the platform.",
            "Take screenshots of messages, posts, and profiles as evidence.",
            "File a complaint with the Cyber Crime Cell or call 1930.",
            "If it involves a classmate or colleague, inform your school, college, or workplace grievance cell.",
        ),
    },
    "Identity Theft": {
        "contacts": "Cyber Crime Cell · Dial 1930 · Your bank · Credit bureau (to flag your report)",
        "steps": (
            "Report impersonation to the Cyber Crime Cell or call 1930.",
            "Alert your bank and request a freeze on suspicious accounts or cards.",
            "Report the fake profile/account to the platform where it was created.",
            "Monitor your credit report and Aadhaar/bank activity for misuse.",
        ),
    },
    "Harassment": {
        "contacts": "Local Police Station · Women's Helpline 181 (if applicable) · Dial 112 (Emergency)",
        "steps": (
            "File a police complaint; share messages, call logs, and dates of repeated contact.",
            "Block the person on all platforms and avoid further engagement.",
            "If you feel unsafe, call 112 or go to the nearest police station immediately.",
            "Women can also call the Women's Helpline at 181 for support.",
        ),
    },
    "Physical Assault": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Nearest hospital",
        "steps": (
            "Call 112 or go to the nearest police station immediately to file an FIR.",
            "Seek medical care and obtain a medico-legal report documenting injuries.",
            "Preserve evidence: photos of injuries, clothing, and any weapon involved.",
            "Identify witnesses and record their contact details.",
        ),
    },
    "Financial Scam": {
        "contacts": "National Cyber Crime Reporting Portal · Dial 1930 · Your bank · Local Police Station",
        "steps": (
            "Report the scam on the National Cyber Crime Reporting Portal or call 1930.",
            "Contact your bank immediately to stop or reverse any unauthorized payment.",
            "Keep records of the offer, messages, payment receipts, and the scammer's details.",
            "File a police complaint if a large sum is involved.",
        ),
    },
    "Online Abuse": {
        "contacts": "Cyber Crime Cell · Dial 1930 · Platform abuse team (report the post/account)",
        "steps": (
            "Report the abusive post/account to the platform and block the user.",
            "Take screenshots of harmful content and the offender's profile as evidence.",
            "File a complaint with the Cyber Crime Cell or call 1930.",
            "Avoid sharing the abusive content further.",
        ),
    },
    "Robbery & Snatching": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Nearest hospital (if injured)",
        "steps": (
            "Call 112 or go to the nearest police station immediately to file an FIR.",
            "Describe the suspects, vehicle, and direction of escape to the police.",
            "Seek medical care if injured and get a medico-legal report.",
            "List stolen items with serial numbers or identifying marks for the report.",
        ),
    },
    "Extortion": {
        "contacts": "Local Police Station · Dial 112 (Emergency) · Cyber Crime Cell (if online blackmail)",
        "steps": (
            "Do not pay — payment encourages further demands. Report to the police immediately.",
            "Save all threats, messages, call recordings, and the extortionist's contact details.",
            "If it's online blackmail, also report to the Cyber Crime Cell or call 1930.",
            "Inform a trusted person and avoid meeting the extorter alone.",
        ),
    },
    "Cheating": {
        "contacts": "Local Police Station · Consumer Helpline 1915 (if a purchase/service) · Cyber Crime Cell (if online)",
        "steps": (
            "File a police complaint with evidence of the false promise and payment proof.",
            "Keep contracts, receipts, messages, and the cheater's contact details.",
            "If it was a purchase or service, also call the Consumer Helpline at 1915.",
            "Avoid making further payments to the same person or entity.",
        ),
    },
    "Cheating by Personation": {
        "contacts": "Local Police Station · Cyber Crime Cell · Dial 1930 (if online impersonation)",
        "steps": (
            "Report impersonation to the police; provide proof of who the person pretended to be.",
            "Report the fake profile/account to the platform and block it.",
            "Save all messages, call records, and payment evidence as proof.",
            "Alert your contacts so they are not also deceived.",
        ),
    },
    "Criminal Breach of Trust": {
        "contacts": "Local Police Station · Your employer's HR/legal team (if employment-related)",
        "steps": (
            "File a police complaint with evidence of what was entrusted and how it was misused.",
            "Keep the agreement, receipts, messages, and records of the entrusted property/money.",
            "If an employee is involved, inform your employer's HR or legal team.",
            "Demand return of the property in writing before approaching the police.",
        ),
    },
    "Property Damage": {
        "contacts": "Local Police Station · Dial 112 (Emergency, if fire/ongoing damage) · Fire department",
        "steps": (
            "File a police complaint; photograph the damaged property from multiple angles.",
            "If there is a fire or ongoing danger, call 112 or the fire department immediately.",
            "Get repair estimates and preserve any remnants of the damaged item as evidence.",
            "Identify witnesses or CCTV footage from the area.",
        ),
    },
    "Trespass & House-Breaking": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Nearest hospital (if injured)",
        "steps": (
            "Call 112 or go to the nearest police station immediately to file an FIR.",
            "Do not touch or clean anything at the scene until police arrive (preserve evidence).",
            "Photograph broken locks, doors, windows, and any signs of forced entry.",
            "List missing or damaged items and share CCTV footage if available.",
        ),
    },
    "Forgery & False Documents": {
        "contacts": "Local Police Station · Cyber Crime Cell (if forged electronic record) · Relevant authority (bank/registry)",
        "steps": (
            "File a police complaint with the forged document and the genuine version for comparison.",
            "Inform the authority that issued or holds the genuine record (bank, registry, employer).",
            "If it's an electronic record, also report to the Cyber Crime Cell or call 1930.",
            "Monitor your accounts and documents for further misuse.",
        ),
    },
    "Criminal Intimidation": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Women's Helpline 181 (if applicable)",
        "steps": (
            "File a police complaint; save all threats — messages, calls, voice notes, emails.",
            "Block the person and avoid responding to threats.",
            "If you fear for your safety, call 112 or go to the nearest police station immediately.",
            "Women can also call the Women's Helpline at 181.",
        ),
    },
    "Sexual Offence": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Women's Helpline 181 · Nearest hospital",
        "steps": (
            "Call 112 or go to the nearest police station immediately to file an FIR.",
            "Seek medical care at once and request a medico-legal examination.",
            "Do not bathe or change clothes before the medical exam if possible — preserve evidence.",
            "Women can call the Women's Helpline at 181 for counselling and support.",
        ),
    },
    "Kidnapping & Abduction": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Child Helpline 1098 (if a child)",
        "steps": (
            "Call 112 and go to the nearest police station immediately — time is critical.",
            "Share the victim's photo, description, clothing, and any vehicle details.",
            "If a child is involved, also call Child Helpline at 1098.",
            "Provide any ransom demands, messages, or call recordings to the police.",
        ),
    },
    "Wrongful Restraint & Confinement": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Nearest hospital",
        "steps": (
            "Call 112 or go to the nearest police station immediately to file an FIR.",
            "Seek medical care and get a report documenting any injuries or confinement.",
            "Preserve evidence: location, time, who confined you, and any messages exchanged.",
            "Identify witnesses and record their contact details.",
        ),
    },
    "Attempted Murder": {
        "contacts": "Dial 112 (Emergency) · Local Police Station · Nearest hospital",
        "steps": (
            "Call 112 immediately — this is a life-threatening emergency.",
            "Go to the nearest hospital for urgent medical care and a medico-legal report.",
            "Go to the nearest police station to file an FIR as soon as possible.",
            "Preserve the weapon, clothing, and scene; identify any witnesses.",
        ),
    },
    "Public Mischief & Harmful Statements": {
        "contacts": "Local Police Station · Cyber Crime Cell (if spread online) · Dial 1930",
        "steps": (
            "File a police complaint with evidence of the false statement and its source.",
            "If it spread online, take screenshots and report to the Cyber Crime Cell or call 1930.",
            "Do not share or amplify the false information further.",
            "Note the date, time, and platform where the statement appeared.",
        ),
    },
    "Dowry Death & Matrimonial Cruelty": {
        "contacts": "Women's Helpline 181 · Local Police Station · Dial 112 (Emergency) · Women's protection cell",
        "steps": (
            "Call 112 or go to the nearest police station immediately if there is danger to life.",
            "Women can call the Women's Helpline at 181 for counselling, shelter, and legal support.",
            "Preserve evidence: messages, call records, medical reports, and dowry-related demands.",
            "Contact a women's protection cell or a lawyer for guidance on filing a complaint.",
        ),
    },
    "Offence Against Public Servant": {
        "contacts": "Local Police Station · Dial 112 (Emergency) · Concerned department's senior officer",
        "steps": (
            "File a police complaint describing the officer's conduct and the incident.",
            "Note the officer's name, designation, department, date, time, and location.",
            "Preserve any recordings, photographs, or witness statements.",
            "You may also report to the senior officer of the concerned department.",
        ),
    },
    "No Crime / Self-Defense": {
        "contacts": "Local Police Station (for clarification) · Civil court / lawyer (for civil disputes)",
        "steps": (
            "No BNS offence appears to apply; this may be a civil matter or lawful self-defense.",
            "If it is a civil dispute (money, property, contract), consult a lawyer or civil court.",
            "If you are unsure, visit the local police station for guidance on the correct forum.",
            "No criminal complaint is needed unless an offence is later identified.",
        ),
    },
}


def render_contact_and_steps_guidance(top_classifier: str) -> None:
    """Show scenario-specific whom-to-contact and steps after the BNS result."""
    guidance = SCENARIO_GUIDANCE.get(top_classifier)
    if not guidance:
        return
    st.divider()
    st.markdown(
        """
        <style>
          .guidance-card { position:relative; overflow:hidden; margin:1rem 0 1.2rem; padding:1.2rem 1.4rem 1.1rem; border:1px solid rgba(241,207,114,.42); border-radius:18px; background:linear-gradient(135deg,rgba(12,21,41,.78),rgba(6,12,26,.88)); box-shadow:0 16px 46px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.03); }
          .guidance-card::after { content:""; position:absolute; width:210px; height:210px; top:-70px; right:-55px; border-radius:50%; background:radial-gradient(circle,rgba(241,207,114,.18),transparent 68%); pointer-events:none; }
          .guidance-head { display:flex; align-items:center; gap:.7rem; margin-bottom:.75rem; }
          .guidance-icon { width:2.1rem; height:2.1rem; border-radius:10px; display:grid; place-items:center; background:linear-gradient(135deg,#143d93,#245fca); color:#fff; font-size:1.15rem; box-shadow:0 6px 18px rgba(17,51,122,.35); flex-shrink:0; }
          .guidance-title { color:#fcfbf5; font-family:'Playfair Display',serif; font-size:1.35rem; font-weight:800; line-height:1.15; margin:0; letter-spacing:.02em; }
          .guidance-kicker { color:#d8b85f; font-family:'DM Mono',monospace; font-size:.66rem; letter-spacing:.16em; text-transform:uppercase; margin:0 0 .25rem; }
          .guidance-contacts { color:#ffeab0; font-weight:700; font-size:.92rem; margin-bottom:.5rem; }
          .guidance-steps { color:#dce8ff; font-size:.88rem; line-height:1.7; margin:0; padding-left:1.1rem; }
          .guidance-steps li { margin-bottom:.5rem; }
          .guidance-foot { color:#a7bbe6; font-size:.74rem; margin-top:.8rem; font-family:'DM Mono',monospace; letter-spacing:.05em; }
        </style>
        <div class='guidance-card'>
          <div class='guidance-head'>
            <div class='guidance-icon'>🛡️</div>
            <div>
              <div class='guidance-kicker'>What to do next · scenario-specific</div>
              <h2 class='guidance-title'>Whom to contact &amp; steps to take</h2>
            </div>
          </div>
          <div class='guidance-contacts'>📞 Contact: {contacts}</div>
          <ul class='guidance-steps'>
            {steps}
          </ul>
          <div class='guidance-foot'>General guidance only — not legal advice. For urgent danger, call 112 or visit your nearest police station.</div>
        </div>
        """.replace(
            "{contacts}", str(guidance["contacts"])
        ).replace(
            "{steps}",
            "".join(f"<li>{step}</li>" for step in guidance["steps"]),
        ),
        unsafe_allow_html=True,
    )


def render_feedback(
    repository: FeedbackRepository,
    input_text: str,
    suggested_classifier: str,
    suggested_section: int | None,
) -> None:
    st.markdown(
        """
        <style>
          .feedback-card { position:relative; overflow:hidden; margin:1.1rem 0 1.4rem; padding:1.25rem 1.45rem 1.1rem; border:1px solid rgba(241,207,114,.42); border-radius:18px; background:linear-gradient(135deg,rgba(12,21,41,.78),rgba(6,12,26,.88)); box-shadow:0 16px 46px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.03); }
          .feedback-card::after { content:""; position:absolute; width:210px; height:210px; top:-70px; right:-55px; border-radius:50%; background:radial-gradient(circle,rgba(241,207,114,.14),transparent 68%); pointer-events:none; }
          .feedback-head { display:flex; align-items:center; gap:.7rem; margin-bottom:.85rem; }
          .feedback-icon { width:2rem; height:2rem; border-radius:10px; display:grid; place-items:center; background:linear-gradient(135deg,#143d93,#245fca); color:#fff; font-size:1.1rem; box-shadow:0 6px 18px rgba(17,51,122,.35); flex-shrink:0; }
          .feedback-title { color:#fcfbf5; font-family:'Playfair Display',serif; font-size:1.3rem; font-weight:800; line-height:1.15; margin:0; letter-spacing:.02em; }
          .feedback-kicker { color:#d8b85f; font-family:'DM Mono',monospace; font-size:.66rem; letter-spacing:.16em; text-transform:uppercase; margin:0 0 .2rem; }
          .feedback-foot { color:#9fb0d2; font-size:.78rem; line-height:1.5; margin-top:.85rem; font-family:'DM Mono',monospace; letter-spacing:.04em; }
          .feedback-section-label { color:#f1cf72; font-family:'DM Mono',monospace; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin:.6rem 0 .35rem; display:block; }
          .stForm { border:0 !important; background:transparent !important; padding:0 !important; box-shadow:none !important; }
        </style>
        <div class='feedback-card'>
          <div class='feedback-head'>
            <div class='feedback-icon'>📝</div>
            <div>
              <div class='feedback-kicker'>Help Judex improve</div>
              <h2 class='feedback-title'>Was this result helpful?</h2>
            </div>
          </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Feedback is stored as pending. Sensitive identifiers (phone, email, OTP, Aadhaar, account numbers) are automatically masked before saving."
    )
    classifier_options = {item.name: item.name for item in CLASSIFIERS}
    options = {f"Section {item.number} — {item.title}": item.number for item in SECTIONS}
    suggested_label = next(
        (label for label, number in options.items() if number == suggested_section),
        next(iter(options)),
    )
    with st.form("feedback_form", clear_on_submit=True):
        st.markdown('<span class="feedback-section-label">1 · Complaint category</span>', unsafe_allow_html=True)
        classifier_verdict = st.radio(
            "Was the complaint category correct?", ("Correct", "Incorrect"), horizontal=True
        )
        selected_classifier = st.selectbox(
            "Correct complaint category", list(classifier_options),
            index=list(classifier_options).index(suggested_classifier),
        )
        st.markdown('<span class="feedback-section-label">2 · BNS section match</span>', unsafe_allow_html=True)
        verdict = st.radio("Was the BNS section correct?", ("Correct", "Incorrect"), horizontal=True)
        selected_label = st.selectbox(
            "Correct BNS section", list(options), index=list(options).index(suggested_label)
        )
        submitted = st.form_submit_button("Submit feedback", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if submitted:
        selected_section = options[selected_label]
        repository.submit(
            input_text=redact_pii(input_text),
            suggested_section=suggested_section,
            selected_section=selected_section,
            verdict=verdict.lower(),
            suggested_classifier=suggested_classifier,
            selected_classifier=selected_classifier,
            classifier_verdict=classifier_verdict.lower(),
        )
        st.success("Thanks. Your feedback is awaiting admin review.")


@st.dialog("Judex Admin Portal")
def open_admin_login_dialog() -> None:
    """Modal login or first-time setup accessible directly from the website."""
    auth = get_auth_repository()
    if not auth.has_users():
        st.info(
            "No administrator account exists yet on this deployment. "
            "Create the initial admin account below to enable feedback review."
        )
        with st.form("first_admin_setup"):
            username = st.text_input("Admin username", placeholder="e.g. admin")
            password = st.text_input(
                "Password", type="password"
            )
            confirm = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button(
                "Create Admin & Sign In", type="primary", use_container_width=True
            )
        if submitted:
            normalized = auth.validate_username(username)
            password_error = auth.validate_password(password)
            if not normalized:
                st.error("Username must be 2-32 characters (letters, digits, ., _, -).")
            elif password_error:
                st.error(password_error)
            elif password != confirm:
                st.error("Passwords do not match.")
            elif auth.bootstrap_admin(normalized, password):
                auth.audit(normalized, "admin_bootstrapped")
                _start_admin_session(normalized, "admin")
                st.rerun()
            else:
                st.error("An admin account already exists. Please sign in instead.")
        return

    st.caption("Sign in with your administrator or reviewer account.")
    with st.form("admin_login_form"):
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
    if submitted:
        authenticated, role, message = auth.authenticate(username, password)
        if authenticated:
            _start_admin_session(username, role)
            st.rerun()
        else:
            st.error(message)


def _render_feedback_card(
    row,
    repository: FeedbackRepository,
    auth: AdminAuthRepository,
    username: str,
    actions: tuple[tuple[str, str, str], ...],
    key_prefix: str,
    allow_edit: bool = False,
) -> None:
    """Render one feedback review card with configurable status transition buttons."""
    status = str(row["status"]).upper()
    status_color = {
        "PENDING": "#f1cf72",
        "APPROVED": "#63e39a",
        "REJECTED": "#ff7b7b",
    }.get(status, "#c7d5f1")
    suggested = (
        f"Section {row['suggested_section']}"
        if row["suggested_section"] is not None
        else "No suggested section"
    )
    selected = SECTION_BY_NUMBER.get(row["selected_section"])
    selected_text = (
        f"Section {selected.number} — {selected.title}"
        if selected is not None
        else f"Section {row['selected_section']}"
    )
    with st.container(border=True):
        st.markdown(
            f"""
            <div style='display:flex; align-items:center; justify-content:space-between;
                 gap:.5rem; margin:.1rem 0 .35rem;'>
              <span style='color:#c7d5f1; font-family:\"DM Mono\",monospace; font-size:.72rem;
                   letter-spacing:.08em;'>ITEM #{row['id']}</span>
              <span style='color:{status_color}; font-weight:800; font-size:.78rem;
                   padding:.1rem .5rem; border:1px solid {status_color}40; border-radius:999px;
                   text-transform:uppercase; letter-spacing:.05em;'>{status}</span>
              <span style='color:#8a9ab3; font-family:\"DM Mono\",monospace; font-size:.7rem;
                   letter-spacing:.06em;'>{row['created_at']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style='border:1px solid rgba(100,131,198,.30); border-radius:12px;
                 padding:.75rem .9rem; background:rgba(4,10,22,.65); margin:.25rem 0 .5rem;
                 font-family:\"DM Sans\",sans-serif; color:#f4f7ff; line-height:1.5; font-size:.92rem;'>
            {row["input_text"]}
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption(
                f"👤 User verdict: {row['verdict']}   ·   🔍 Suggested: {suggested}"
            )
        with c_right:
            st.caption(f"✅ Selected: {selected_text}")
        st.caption(
            f"⚖️ Classifier: {row['suggested_classifier'] or '—'} → "
            f"{row['selected_classifier'] or '—'} ({row['classifier_verdict'] or '—'})"
        )
        st.divider()
        cols = st.columns(len(actions))
        for col, (label, target_status, audit_action) in zip(cols, actions):
            if col.button(
                label,
                key=f"{key_prefix}_{audit_action}_{row['id']}",
                use_container_width=True,
            ):
                repository.set_status(row["id"], target_status)
                auth.audit(username, audit_action, f"feedback_id={row['id']}")
                st.rerun()
        if allow_edit:
            with st.expander(f"Correct labels before approving #{row['id']}"):
                section_options = {
                    f"Section {item.number} — {item.title}": item.number for item in SECTIONS
                }
                current_label = next(
                    (
                        label
                        for label, number in section_options.items()
                        if number == row["selected_section"]
                    ),
                    next(iter(section_options)),
                )
                classifier_names = [item.name for item in CLASSIFIERS]
                current_classifier = row["selected_classifier"] or classifier_names[0]
                with st.form(key=f"correct_form_{key_prefix}_{row['id']}"):
                    corrected_label = st.selectbox(
                        "Correct BNS section",
                        list(section_options),
                        index=list(section_options).index(current_label),
                        key=f"correct_section_{key_prefix}_{row['id']}",
                    )
                    corrected_classifier = st.selectbox(
                        "Correct complaint category",
                        classifier_names,
                        index=(
                            classifier_names.index(current_classifier)
                            if current_classifier in classifier_names
                            else 0
                        ),
                        key=f"correct_classifier_{key_prefix}_{row['id']}",
                    )
                    corrected = st.form_submit_button(
                        "Save correction & approve", use_container_width=True
                    )
                if corrected:
                    repository.update_and_approve(
                        int(row["id"]),
                        section_options[corrected_label],
                        corrected_classifier,
                    )
                    auth.audit(
                        username,
                        "feedback_corrected_and_approved",
                        f"feedback_id={row['id']}",
                    )
                    st.rerun()


def _render_note_card(
    note,
    auth: AdminAuthRepository,
    username: str,
    superuser: bool,
) -> None:
    """Render one shared Note Wall card with author-only/superadmin deletion."""
    note_id = int(note["id"])
    author_id = note["author"]
    author_label = admin_display_name(author_id)
    with st.container(border=True):
        st.caption(f"{author_label} ({author_id}) · {note['created_at']}")
        st.write(note["content"])
        if author_id == username or superuser:
            if st.button("Delete", key=f"delete_note_{note_id}", use_container_width=True):
                ok, msg = auth.delete_note(note_id, username, is_super=superuser)
                if ok:
                    st.rerun()
                else:
                    st.error(msg)


def _download_csv(label: str, rows: list[dict], file_name: str, key: str) -> None:
    """Offer a filtered CSV export from an admin-only workspace."""
    st.download_button(
        label,
        data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        key=key,
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Library (Reading Room) – superadmin only, max 3 PDF books
# ---------------------------------------------------------------------------

def _library_init(repository: FeedbackRepository) -> None:
    """Create the library_books table if it does not already exist."""
    pk = (
        "SERIAL PRIMARY KEY"
        if repository._is_postgres
        else "INTEGER PRIMARY KEY AUTOINCREMENT"
    )
    blob = "BYTEA" if repository._is_postgres else "BLOB"
    with repository._connect() as connection:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS library_books (
                id {pk},
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                pdf_bytes {blob} NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                uploader_username TEXT NOT NULL
            )
            """
        )


def _library_list(repository: FeedbackRepository) -> list[dict]:
    """Return library book metadata (no PDF bytes) as a list of dicts."""
    with repository._connect() as connection:
        rows = connection.execute(
            "SELECT id, title, filename, uploaded_at, uploader_username "
            "FROM library_books ORDER BY uploaded_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def _library_upload(
    repository: FeedbackRepository,
    title: str,
    pdf_bytes: bytes,
    uploader_username: str,
) -> bool:
    """Upload a new book. Returns True on success, False if at the cap."""
    if _library_count(repository) >= LIBRARY_MAX_BOOKS:
        return False
    with repository._connect() as connection:
        connection.execute(
            "INSERT INTO library_books (title, filename, pdf_bytes, uploader_username) "
            "VALUES (?, ?, ?, ?)",
            (title, f"{title.replace(' ', '_')}.pdf", pdf_bytes, uploader_username),
        )
    return True


def _library_delete(repository: FeedbackRepository, book_id: int) -> bool:
    """Delete a book by its id. Returns True if a row was removed."""
    with repository._connect() as connection:
        cursor = connection.execute(
            "DELETE FROM library_books WHERE id = ?", (book_id,)
        )
    return bool(cursor.rowcount)


def _library_count(repository: FeedbackRepository) -> int:
    """Return the current number of library books."""
    with repository._connect() as connection:
        row = connection.execute("SELECT COUNT(*) AS c FROM library_books").fetchone()
    return int(row["c"])


def _library_get_pdf(repository: FeedbackRepository, book_id: int) -> bytes | None:
    """Return the raw PDF bytes for a given book id, or None."""
    with repository._connect() as connection:
        row = connection.execute(
            "SELECT pdf_bytes FROM library_books WHERE id = ?", (book_id,)
        ).fetchone()
    if row is None or row["pdf_bytes"] is None:
        return None
    return bytes(row["pdf_bytes"])


def render_reading_room(
    repository: FeedbackRepository, auth: AdminAuthRepository, username: str
) -> None:
    """Superadmin-only PDF library: upload up to LIBRARY_MAX_BOOKS books and read them."""
    import base64

    st.markdown(
        """
        <div class='console-card'>
          <h3>📚 Reading Room</h3>
          <p>Your private PDF shelf. Up to <b>3 books</b>, uploaded from the console and
          stored with the app database. Delete one to make room for another.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    books = _library_list(repository)
    count = len(books)
    st.caption(f"Library: {count}/{LIBRARY_MAX_BOOKS} books")

    # ---- Upload (only when there is a free slot) ----
    if count < LIBRARY_MAX_BOOKS:
        uploaded = st.file_uploader(
            "Add a PDF book",
            type=["pdf"],
            key="library_upload_file",
            help=f"PDF only · max {LIBRARY_MAX_FILE_BYTES // 1_000_000} MB per book.",
        )
        title = st.text_input(
            "Book title",
            key="library_upload_title",
            placeholder="e.g. Chemistry QRPs",
        )
        if st.button(
            "Add to library",
            key="library_upload_btn",
            type="primary",
            disabled=uploaded is None or not title.strip(),
        ):
            pdf_bytes = uploaded.getvalue()
            if len(pdf_bytes) > LIBRARY_MAX_FILE_BYTES:
                st.error("That PDF is too large.")
            elif not pdf_bytes[:5].startswith(b"%PDF"):
                st.error("That file does not look like a PDF.")
            elif not _library_upload(
                repository, title.strip(), pdf_bytes, username
            ):
                st.error("Library is full — delete a book first.")
            else:
                auth.audit(
                    username,
                    "library_book_uploaded",
                    f"title={title.strip()} size={len(pdf_bytes)}",
                )
                st.success(f"Added “{title.strip()}”.")
                st.rerun()
    else:
        st.info(
            f"Library full ({LIBRARY_MAX_BOOKS}/{LIBRARY_MAX_BOOKS}) — "
            "delete one to add another."
        )

    if not books:
        st.caption("No books yet. Upload your first PDF above.")
        return

    # ---- Reader ----
    options = {f"{b['title']}  ·  {b['filename']}": b["id"] for b in books}
    selected_label = st.selectbox(
        "Read",
        list(options.keys()),
        key="library_reader_select",
    )
    book_id = options[selected_label]
    pdf_bytes = _library_get_pdf(repository, book_id)
    if pdf_bytes is None:
        st.error("Could not load that book.")
        return

    reader_col, delete_col = st.columns([4, 1])
    with delete_col:
        if st.button(
            "🗑️ Delete book",
            key=f"library_delete_{book_id}",
            use_container_width=True,
        ):
            _library_delete(repository, book_id)
            auth.audit(username, "library_book_deleted", f"id={book_id}")
            st.session_state.pop("library_reader_select", None)
            st.success("Book deleted.")
            st.rerun()

    try:
        st.pdf(pdf_bytes, height=780, key=f"library_pdf_{book_id}")
    except Exception:
        # Fallback: browser's built-in PDF viewer via a data URI.
        b64 = base64.b64encode(pdf_bytes).decode()
        st.components.v1.html(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            'width="100%" height="780" style="border:0"></iframe>',
            height=780,
        )
    st.caption("Zoom, search and page navigation live inside the viewer.")


def render_admin_overview(repository: FeedbackRepository) -> None:
    """Show review workload and feedback trends without exposing raw narratives."""
    st.subheader("Workspace overview")
    summary = repository.status_summary()
    total = sum(summary.values())
    metrics = st.columns(5)
    metrics[0].metric("Awaiting review", summary["pending"])
    metrics[1].metric("Approved", summary["approved"])
    metrics[2].metric("Rejected", summary["rejected"])
    metrics[3].metric("Approval rate", f"{(summary['approved'] / total):.0%}" if total else "—")
    metrics[4].metric("Total submissions", total)

    if total == 0:
        st.info("No feedback has been submitted yet. Trends appear here once reviews start coming in.")
        return

    chart_col, verdict_col = st.columns([3, 2])
    with chart_col:
        st.caption("Feedback received · last 14 days")
        activity = pd.DataFrame(
            repository.activity_by_day(14), columns=["Day", "Submissions"]
        ).set_index("Day")
        st.bar_chart(activity)
    with verdict_col:
        st.caption("User verdicts on BNS suggestions")
        verdicts = repository.verdict_breakdown()
        if verdicts:
            st.bar_chart(
                pd.DataFrame(verdicts, columns=["Verdict", "Count"]).set_index("Verdict")
            )
        else:
            st.caption("No verdict data yet.")

    st.markdown("**Approved training signals**")
    section_col, classifier_col = st.columns(2)
    for column, repo_column, heading in (
        (section_col, "selected_section", "Most approved BNS sections"),
        (classifier_col, "selected_classifier", "Most approved complaint categories"),
    ):
        with column:
            st.caption(heading)
            rows = repository.breakdown(repo_column, limit=8)
            if rows:
                st.dataframe(
                    pd.DataFrame(rows, columns=["Label", "Approvals"]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No approved examples yet.")


# ---------------------------------------------------------------------------
# Superadmin-only Code & Example Studio
# ---------------------------------------------------------------------------

STUDIO_TEXT_SUFFIXES = frozenset({".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".json", ".csv"})
STUDIO_EXCLUDED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "venv", "data", "assets"})
STUDIO_MAX_FILE_BYTES = 250_000

# --- Library (Reading Room) constants ---
LIBRARY_MAX_BOOKS = 3
LIBRARY_TEXT_SUFFIXES = frozenset({".pdf"})
LIBRARY_MAX_FILE_BYTES = 50_000_000  # 50 MB per book


def _studio_project_files() -> list[str]:
    """List readable text source files inside the project (never secrets or datasets)."""
    root = ROOT.resolve()
    files: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in STUDIO_TEXT_SUFFIXES:
            continue
        if "secret" in path.name.lower():
            continue
        try:
            relative = path.resolve().relative_to(root)
            if any(
                part in STUDIO_EXCLUDED_DIRS or part.startswith(".")
                for part in relative.parts
            ):
                continue
            if path.stat().st_size > STUDIO_MAX_FILE_BYTES:
                continue
        except (OSError, ValueError):
            continue
        files.append(relative.as_posix())
    return sorted(files)


def render_code_viewer() -> None:
    """Read-only, line-numbered source viewer with Python syntax highlighting."""
    files = _studio_project_files()
    if not files:
        st.info("No readable project source files were found.")
        return
    default = "judex/engine.py" if "judex/engine.py" in files else files[0]
    selected = st.selectbox(
        "Project file",
        files,
        index=files.index(default),
        key="studio_code_file",
        help="Read-only view of the deployed source. Nothing here can be edited.",
    )
    path = (ROOT / selected).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        st.error("Invalid project file path.")
        return
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        st.error(f"Could not read {selected}: {exc}")
        return
    st.caption(f"Read-only · {selected} · {len(source.splitlines())} lines")
    st.code(
        source,
        language="python" if path.suffix.lower() == ".py" else None,
        line_numbers=True,
    )


def render_example_studio(
    repository: FeedbackRepository, auth: AdminAuthRepository, username: str
) -> None:
    """Persist a curated example directly as an approved training record."""
    st.caption(
        "Add a new training example as an approved record in the live feedback "
        "store (SQLite locally, Neon PostgreSQL in deployment). Both the BNS "
        "matcher and the stage-1 classifier pick it up immediately — no redeploy."
    )
    category_names = [item.name for item in CLASSIFIERS]
    section_options = [f"{section.number} — {section.title}" for section in SECTIONS]
    with st.form("studio_example_form", clear_on_submit=True):
        text = st.text_area(
            "Complaint text",
            height=140,
            key="studio_example_text",
            placeholder="Describe the incident in plain language, with the key facts and evidence.",
        )
        category = st.selectbox(
            "Complaint category",
            category_names,
            key="studio_example_category",
        )
        section_choice = st.selectbox(
            "BNS section",
            section_options,
            key="studio_example_section",
        )
        submitted = st.form_submit_button(
            "Add approved example",
            type="primary",
            use_container_width=True,
            key="studio_example_submit",
        )
    if submitted:
        clean_text = (text or "").strip()
        if len(clean_text) < 12:
            st.error("Please enter at least 12 characters of complaint text.")
            return
        section_number = int(section_choice.split(" — ", 1)[0])
        try:
            repository.add_approved_example(clean_text, section_number, category)
        except Exception as exc:
            st.error(f"Could not save the approved example: {exc}")
            return
        auth.audit(
            username,
            "studio_example_added",
            f"section={section_number} category={category}",
        )
        st.success(
            f"Saved approved example for BNS Section {section_number} ({category}). "
            "The live engine now includes it."
        )
        st.rerun()
    st.caption(
        f"Approved training records: {repository.count_by_status('approved')} · "
        f"curated starter examples: {len(load_curated_training())}"
    )


def render_live_test_runner(repository: FeedbackRepository) -> None:
    """Inspect raw classifier probabilities and BNS score breakdown live."""
    narrative = st.text_area(
        "Test complaint narrative",
        height=140,
        key="studio_test_narrative",
        placeholder="Paste any complaint narrative to inspect the live engine's internal signals.",
    )
    if not narrative.strip():
        st.info("Enter a complaint narrative to see raw classifier probabilities and BNS scores.")
        return
    engine = build_engine(repository)
    analysis = engine.analyse(narrative)

    st.markdown("**Stage-1 classifier probabilities**")
    prob_rows = [
        {"Category": name, "Probability (%)": round(prob * 100, 2)}
        for name, prob in sorted(
            analysis.classifier_probabilities.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if prob > 0
    ]
    if prob_rows:
        prob_df = pd.DataFrame(prob_rows)
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
        st.bar_chart(prob_df.head(8).set_index("Category"), height=220)
    else:
        st.caption("No stage-1 category signal for this text.")

    st.markdown("**Top BNS section matches & score breakdown**")
    if not analysis.section_matches:
        st.info("No BNS section was surfaced for this narrative.")
        return
    match_rows = [
        {
            "Section": match.section.number,
            "Title": match.section.title,
            "Confidence": match.confidence,
            "Keyword": round(match.keyword_score, 3),
            "Semantic": round(match.semantic_score, 3),
            "Learned": round(match.learned_score, 3),
            "Classifier": round(match.classifier_score, 3),
            "Matched terms": ", ".join(match.matched_terms),
        }
        for match in analysis.section_matches[:10]
    ]
    st.dataframe(pd.DataFrame(match_rows), hide_index=True, use_container_width=True)
    st.caption(
        "Keyword, semantic, learned, and classifier values are internal routing "
        "signals (evidence strength), not a legal conclusion."
    )


def render_custom_rules_editor(auth: AdminAuthRepository, username: str) -> None:
    """Admin0-only editor for deterministic BNS fact-pattern rules."""
    rules = auth.list_custom_rules()
    active_count = sum(1 for row in rules if row["enabled"])
    builtin_count = sum(len(pairs) for pairs in RULES.values())
    st.caption(
        f"{len(rules)} custom rule(s) ({active_count} active) · {builtin_count} built-in "
        "fact-pattern rules. Changes persist in the live store, are audit-logged, and "
        "rebuild the engine immediately without a redeploy."
    )
    st.caption(
        "Phrases are matched as plain text with word boundaries and feed the rule/keyword "
        "signal (weight 1–12). The confidence floor and runner-up gap still apply; use the "
        "Live test runner to verify the effect."
    )
    section_options = [f"{section.number} — {section.title}" for section in SECTIONS]
    with st.form("custom_rule_form", clear_on_submit=True):
        choice = st.selectbox("BNS section", section_options, key="custom_rule_section")
        phrase = st.text_input(
            "Fact phrase",
            placeholder="e.g. demanded ransom through a forged police notice",
            key="custom_rule_phrase",
            max_chars=120,
        )
        weight = st.slider("Rule weight", 1.0, 12.0, 7.0, 0.5, key="custom_rule_weight")
        submitted = st.form_submit_button(
            "Add custom rule",
            type="primary",
            use_container_width=True,
            key="custom_rule_submit",
        )
    if submitted:
        section_number = int(choice.split(" — ", 1)[0])
        ok, msg = auth.add_custom_rule(section_number, phrase, weight, actor=username)
        if ok:
            load_custom_rules_map.clear()
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    st.markdown("**Active & saved custom rules**")
    if not rules:
        st.info("No custom rules yet. Baseline catalogue rules are in effect.")
        return
    for row in rules:
        rule_id = int(row["id"])
        enabled = bool(row["enabled"])
        cols = st.columns([3.2, 0.8, 0.8])
        cols[0].caption(
            f"Section {row['section_number']} · “{row['phrase']}” · "
            f"weight {float(row['weight']):g} (by {row['created_by']})"
        )
        toggle_label = "Disable" if enabled else "Enable"
        if cols[1].button(
            toggle_label, key=f"custom_rule_toggle_{rule_id}", use_container_width=True
        ):
            ok, msg = auth.set_custom_rule_enabled(rule_id, not enabled, actor=username)
            if ok:
                load_custom_rules_map.clear()
                st.rerun()
            else:
                st.error(msg)
        if cols[2].button(
            "Delete", key=f"custom_rule_delete_{rule_id}", use_container_width=True
        ):
            ok, msg = auth.delete_custom_rule(rule_id, actor=username)
            if ok:
                load_custom_rules_map.clear()
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
    st.divider()
    confirm = st.checkbox(
        "I understand this removes all custom rules and restores baseline rules",
        key="custom_rules_clear_confirm",
    )
    if st.button(
        "Reset to baseline rules",
        key="custom_rules_clear",
        disabled=not confirm,
        use_container_width=True,
    ):
        ok, msg = auth.clear_custom_rules(actor=username)
        if ok:
            load_custom_rules_map.clear()
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)


def render_code_and_example_studio(
    repository: FeedbackRepository, auth: AdminAuthRepository, username: str
) -> None:
    """Superadmin-only source viewer, example studio, test runner, and rule editor."""
    st.markdown(
        """
        <div class='console-card'>
          <h3>Code & Example Studio</h3>
          <p>Read the deployed source, add approved training examples, edit live fact-pattern
          rules, and inspect the engine's raw signals without leaving the Control Room.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    studio_tabs = st.tabs(
        [
            "Read-only code viewer",
            "Live example studio",
            "Live test runner",
            "Custom rules editor",
        ]
    )
    with studio_tabs[0]:
        render_code_viewer()
    with studio_tabs[1]:
        render_example_studio(repository, auth, username)
    with studio_tabs[2]:
        render_live_test_runner(repository)
    with studio_tabs[3]:
        render_custom_rules_editor(auth, username)


def render_admin_workspace(
    repository: FeedbackRepository, auth: AdminAuthRepository, username: str, role: str
) -> None:
    """Dedicated full-width Control Room separated from the public analyser UI."""
    pending_count = repository.count_by_status("pending")
    users = auth.list_users()
    named = admin_display_name(username)
    superuser = is_superadmin(username, role)
    authority = " · Highest authority" if superuser else ""
    if superuser:
        st.markdown(SUPERADMIN_THEME_CSS, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class='admin-portal{' superadmin-portal' if superuser else ''}'>
          <div class='admin-kicker'>{'Supreme authority console' if superuser else 'Protected workspace'}</div>
          <div class='admin-title'>Judex Control Room{' · Royal Console' if superuser else ''}</div>
          <div class='admin-copy'>Review submitted feedback, inspect held-out model evaluation, and manage team access without interfering with the public complaint analyser.</div>
          <div class='admin-meta'>
            <span class='role-pill'>{role} · {named} ({username}){authority}</span>
            <span class='session-pill'>Inactivity timeout: {auth.SESSION_MINUTES} min</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_names = [
        "Overview",
        f"Review Queue ({pending_count})",
        "Reviewed History",
        "Model Evaluation",
        "Team & Security",
        "Notes",
    ]
    if superuser:
        tab_names.append("Superadmin Console")
        tab_names.append("Reading Room")

    # Desktop navigation lives in a fixed left rail; native tabs remain for
    # narrow screens, keyboard navigation, and per-section widget state.
    active_tab = st.session_state.setdefault("admin_active_tab", "Overview")
    if active_tab not in tab_names:
        if str(active_tab).startswith("Review Queue"):
            active_tab = next(
                (name for name in tab_names if name.startswith("Review Queue")), "Overview"
            )
        else:
            active_tab = "Overview"
        # Write the normalised value back: the section picker below reads this
        # key as widget state and rejects values outside its options.
        st.session_state["admin_active_tab"] = active_tab
    st.markdown(ADMIN_RAIL_CSS, unsafe_allow_html=True)
    if superuser:
        st.markdown(ADMIN_RAIL_SUPERADMIN_CSS, unsafe_allow_html=True)
    with st.container(key="admin_left_rail", gap="xsmall"):
        for index, label in enumerate(tab_names):
            if st.button(
                label,
                key=f"admin_rail_nav_{index}",
                type="primary" if label == active_tab else "secondary",
                use_container_width=True,
            ):
                st.session_state["admin_active_tab"] = label
                st.rerun()

    # Sections render directly from admin_active_tab below. A horizontal
    # picker (hidden by CSS on desktop, where the fixed rail is shown) keeps
    # narrow screens navigable. Driving st.tabs programmatically does not
    # work across Streamlit versions, which made the rail buttons appear dead.
    with st.container(key="admin_section_picker", gap="xsmall"):
        st.radio(
            "Section",
            tab_names,
            key="admin_active_tab",
            horizontal=True,
            label_visibility="collapsed",
        )

    if active_tab == "Overview":
        render_admin_overview(repository)

    if active_tab.startswith("Review Queue"):
        with st.expander("📞 Escalation — whom to contact & what to do", expanded=False):
            render_escalation_guide()
        queue_search = st.text_input(
            "Search review queue",
            key="queue_search_input",
            placeholder="Search complaint text or complaint category",
        )
        low_conf_only = st.checkbox(
            "Low-confidence / disagreed only",
            value=False,
            key="queue_low_conf_only",
        )
        pending_rows = (
            repository.search(queue_search, status="pending", limit=500)
            if queue_search.strip()
            else repository.pending()
        )
        if low_conf_only:
            pending_rows = [
                r
                for r in pending_rows
                if r["suggested_section"] is None
                or r["verdict"] == "incorrect"
                or r["classifier_verdict"] == "incorrect"
            ]
        if not pending_rows:
            st.success("Review queue is clear. No feedback is waiting for review.")
        else:
            with st.expander("Bulk review selected items"):
                choices = {f"#{row['id']}": int(row["id"]) for row in pending_rows}
                selected = st.multiselect(
                    "Select feedback items",
                    list(choices),
                    key="queue_bulk_selection",
                    help="Choose several items to approve or reject in one action.",
                )
                approve_col, reject_col = st.columns(2)
                if approve_col.button(
                    "Approve selected",
                    key="queue_bulk_approve",
                    disabled=not selected,
                    use_container_width=True,
                ):
                    changed = repository.bulk_set_status(
                        [choices[label] for label in selected], "approved"
                    )
                    auth.audit(username, "feedback_bulk_approved", f"count={changed}")
                    st.success(f"Approved {changed} item(s) for training.")
                    st.rerun()
                if reject_col.button(
                    "Reject selected",
                    key="queue_bulk_reject",
                    disabled=not selected,
                    use_container_width=True,
                ):
                    changed = repository.bulk_set_status(
                        [choices[label] for label in selected], "rejected"
                    )
                    auth.audit(username, "feedback_bulk_rejected", f"count={changed}")
                    st.success(f"Rejected {changed} item(s).")
                    st.rerun()
            st.caption(f"Showing {len(pending_rows)} pending item(s).")
            queue_actions = [
                ("Approve", "approved", "feedback_approved"),
                ("Reject", "rejected", "feedback_rejected"),
            ]
            if superuser:
                queue_actions.append(
                    ("Final judgment", "approved", "feedback_final_judgment")
                )
            for row in pending_rows:
                _render_feedback_card(
                    row,
                    repository,
                    auth,
                    username,
                    actions=tuple(queue_actions),
                    key_prefix="queue",
                    allow_edit=role_at_least(role, "admin"),
                )

    if active_tab == "Reviewed History":
        filter_status = st.radio(
            "Filter history",
            ("approved", "rejected"),
            format_func=lambda s: "Approved for training" if s == "approved" else "Rejected",
            horizontal=True,
        )
        history_search = st.text_input(
            "Search history",
            key="history_search_input",
            placeholder="Search complaint text or complaint category",
        )
        history_rows = (
            repository.search(history_search, status=filter_status, limit=100)
            if history_search.strip()
            else repository.list_by_status(filter_status, limit=100)
        )
        st.caption(f"Showing {len(history_rows)} {filter_status} record(s).")
        if filter_status == "approved" and history_rows:
            dl_left, dl_right = st.columns(2)
            with dl_left:
                _download_csv(
                    "Download filtered CSV",
                    [dict(row) for row in history_rows],
                    f"judex_{filter_status}_feedback.csv",
                    f"download_{filter_status}_history",
                )
            with dl_right:
                training_export = [
                    {
                        "complaint": row["input_text"],
                        "section": row["selected_section"],
                        "section_title": (
                            SECTION_BY_NUMBER[row["selected_section"]].title
                            if row["selected_section"] in SECTION_BY_NUMBER
                            else ""
                        ),
                        "source": "admin_approved_feedback",
                        "group": f"{row['selected_section']}:feedback:{row['id']}",
                    }
                    for row in history_rows
                ]
                _download_csv(
                    "Export training CSV",
                    training_export,
                    "judex_approved_training_export.csv",
                    "download_approved_training_csv",
                )
        else:
            _download_csv(
                "Download filtered CSV",
                [dict(row) for row in history_rows],
                f"judex_{filter_status}_feedback.csv",
                f"download_{filter_status}_history",
            )
        if not history_rows:
            st.info(f"No {filter_status} feedback records yet.")
        else:
            next_actions = (
                (
                    ("⏸️ SUSPENDED", "pending", "feedback_requeued"),
                    ("⚖️ OVERRULED", "rejected", "feedback_rejected"),
                )
                if filter_status == "approved"
                else (
                    ("🔨 APPROVED", "approved", "feedback_approved"),
                    ("⏸️ SUSPENDED", "pending", "feedback_requeued"),
                )
            )
            for row in history_rows:
                _render_feedback_card(
                    row,
                    repository,
                    auth,
                    username,
                    actions=next_actions,
                    key_prefix=f"hist_{filter_status}",
                    allow_edit=role_at_least(role, "admin"),
                )

    if active_tab == "Model Evaluation":
        render_evaluation_dashboard()

    if active_tab == "Team & Security":
        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Change my password")
            with st.form("change_own_password_form", clear_on_submit=True):
                current_pw = st.text_input("Current password", type="password")
                new_pw = st.text_input(
                    "New password", type="password"
                )
                confirm_pw = st.text_input("Confirm new password", type="password")
                pw_submit = st.form_submit_button("Update password", use_container_width=True)
            if pw_submit:
                if new_pw != confirm_pw:
                    st.error("New passwords do not match.")
                else:
                    ok, msg = auth.change_own_password(username, current_pw, new_pw)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

        with right_col:
            st.subheader("Account directory")
            if not role_at_least(role, "admin"):
                st.info("Only administrators can create or manage team accounts.")
            else:
                allowed_roles = ("reviewer", "admin") if superuser else ("reviewer",)
                with st.form("create_user_form", clear_on_submit=True):
                    new_user = st.text_input("New username", placeholder="e.g. reviewer1")
                    new_role = st.selectbox("Role", allowed_roles)
                    temp_pw = st.text_input(
                        "Initial password", type="password"
                    )
                    create_submit = st.form_submit_button("Create account", use_container_width=True)
                if create_submit:
                    ok, msg = auth.create_user(new_user, temp_pw, role=new_role, actor=username)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        st.divider()
        st.subheader("Registered accounts")
        for account in users:
            acc_name = account["username"]
            is_active = bool(account["active"])
            display = account["display_name"] or admin_display_name(acc_name)
            c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.2, 1.4])
            c1.write(f"**{display}** _(`{acc_name}`)_" + (" _(you)_" if acc_name == username else ""))
            c2.caption(account["role"].upper())
            c3.caption("Active" if is_active else "Disabled")
            can_toggle = (
                acc_name != username
                and role_at_least(role, "admin")
                and (not role_at_least(account["role"], "admin") or superuser)
            )
            if can_toggle:
                btn_label = "Disable" if is_active else "Enable"
                if c4.button(btn_label, key=f"toggle_user_{acc_name}", use_container_width=True):
                    ok, msg = auth.set_user_active(acc_name, not is_active, actor=username)
                    if ok:
                        st.rerun()
                    else:
                        st.error(msg)

        st.divider()
        st.subheader("Recent security & review audit log")
        log_filter_cols = st.columns(2)
        action_filter = log_filter_cols[0].text_input("Filter by action", key="audit_action_filter")
        actor_filter = log_filter_cols[1].text_input("Filter by username", key="audit_user_filter")
        logs = auth.audit_logs(
            action=action_filter or None, username=actor_filter or None, limit=100
        )
        if logs:
            st.dataframe(
                pd.DataFrame([dict(entry) for entry in logs]),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No audit events recorded yet.")

    if active_tab == "Notes":
        st.subheader("The Note Wall")
        st.caption("Shared paper trail for admins and reviewers. Everyone can read and post notes.")
        with st.form("add_admin_note_form", clear_on_submit=True):
            note_text = st.text_area(
                "New note",
                placeholder="Write a note for the team...",
                height=100,
            )
            post_note = st.form_submit_button("Post note", type="primary")
        if post_note:
            ok, msg = auth.add_note(username, note_text)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        notes = auth.list_notes(limit=100)
        if not notes:
            st.info("No notes yet. Post the first one above.")
        else:
            for note in notes:
                _render_note_card(note, auth, username, superuser)

    if superuser and active_tab == "Superadmin Console":
        st.markdown(
            """
            <div class='console-card'>
              <h3>Highest-authority console</h3>
              <p>Reserved for <b>J Nagul (admin0)</b>. The named admin accounts below keep fixed
              authority levels: <b>admin0</b> is the only superadmin, while admin1–admin3 are
              administrators. Nobody in the panel can promote another account to superadmin.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Named leadership directory")
        directory_rows = []
        for account_name, profile in ADMIN_DIRECTORY.items():
            account = auth.get_user(account_name)
            directory_rows.append(
                {
                    "Name": profile["display_name"],
                    "Username": account_name,
                    "Authority": profile["role"],
                    "Status": "Active" if account and account["active"] else "Not provisioned",
                }
            )
        st.dataframe(pd.DataFrame(directory_rows), hide_index=True, use_container_width=True)

        st.subheader("Team administration")
        reset_col, role_col = st.columns(2)
        with reset_col:
            st.markdown("**Reset another account's password**")
            with st.form("superadmin_reset_form", clear_on_submit=True):
                reset_target = st.selectbox(
                    "Account",
                    [a["username"] for a in users if a["username"] != username] or ["—"],
                    key="superadmin_reset_target",
                )
                reset_pw = st.text_input(
                    "New password", type="password", key="superadmin_reset_password"
                )
                reset_submit = st.form_submit_button("Reset password", use_container_width=True)
            if reset_submit:
                ok, msg = auth.reset_user_password(reset_target, reset_pw, actor=username)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        with role_col:
            st.markdown("**Promote or demote an administrator**")
            with st.form("superadmin_role_form", clear_on_submit=True):
                role_target = st.selectbox(
                    "Account",
                    [a["username"] for a in users if a["username"] != username] or ["—"],
                    key="superadmin_role_target",
                )
                new_role = st.selectbox("Role", ("admin", "reviewer"), key="superadmin_new_role")
                role_submit = st.form_submit_button("Update role", use_container_width=True)
            if role_submit:
                ok, msg = auth.set_user_role(role_target, new_role, actor=username)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        st.divider()
        render_what_if_lab()

        if superuser and is_superadmin(username):
            st.divider()
            render_code_and_example_studio(repository, auth, username)

        st.divider()
        st.subheader("Data & audit exports")
        export_col, maintenance_col = st.columns(2)
        with export_col:
            st.caption("Exclusive to the highest-authority administrator.")
            _download_csv(
                "Export all feedback",
                [dict(row) for row in repository.all_records(limit=5000)],
                "judex_all_feedback.csv",
                "download_all_feedback",
            )
            _download_csv(
                "Export full audit log",
                [dict(row) for row in auth.audit_logs(limit=5000)],
                "judex_audit_log.csv",
                "download_audit_log",
            )
        with maintenance_col:
            st.caption("Data maintenance")
            confirmed = st.checkbox(
                "I understand this permanently deletes all rejected feedback",
                key="confirm_rejected_purge",
            )
            if st.button(
                "Purge rejected feedback",
                key="purge_rejected",
                disabled=not confirmed,
                use_container_width=True,
            ):
                removed = repository.delete_by_status("rejected")
                auth.audit(username, "rejected_feedback_purged", f"count={removed}")
                st.success(f"Permanently removed {removed} rejected record(s).")
                st.rerun()

        st.caption(
            f"System snapshot: {len(SECTIONS)} BNS sections · {len(CLASSIFIERS)} complaint "
            f"categories · {len(load_curated_training())} curated training examples."
        )

    if superuser and active_tab == "Reading Room":
        render_reading_room(repository, auth, username)


def render_about_popover() -> None:
    with st.popover("About", use_container_width=True):
        st.caption("How Judex learns")
        st.write(
            "Judex combines weighted keywords, text similarity, and a small ML "
            "classifier trained only on admin-approved feedback."
        )
        st.caption(f"Catalogue: {len(SECTIONS)} BNS sections · curated complaint training enabled.")
        st.markdown(f"[Official BNS source]({OFFICIAL_BNS_URL})")


def render_topbar(
    repository: FeedbackRepository,
    auth: AdminAuthRepository,
    session: tuple[str, str] | None,
) -> None:
    brand_html = """
        <div class="topbar">
          <div class="judex-brand">
            <div class="judex-mark" aria-label="Judex legal guide">
              <svg width="52" height="52" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
                <circle cx="50" cy="50" r="46" stroke="#f1cf72" stroke-width="2.6"/>
                <circle cx="50" cy="50" r="41" stroke="#f1cf72" stroke-width="1.3" stroke-opacity="0.78"/>
                <circle cx="50" cy="21" r="3.4" fill="#fff0b8"/>
                <rect x="48.3" y="23.5" width="3.4" height="53" fill="#f1cf72"/>
                <rect x="37" y="76" width="26" height="3.2" rx="1.2" fill="#f1cf72"/>
                <rect x="42" y="72.5" width="16" height="3.2" rx="1" fill="#fff0b8"/>
                <rect x="24" y="29" width="52" height="2.8" rx="1.4" fill="#f1cf72"/>
                <path d="M27 31.8 L19 52 L35 52 Z" stroke="#fff0b8" stroke-width="2.1" stroke-linejoin="round" fill="none"/>
                <path d="M17.5 52 C17.5 58.2 36.5 58.2 36.5 52 Z" fill="#f1cf72"/>
                <path d="M73 31.8 L65 52 L81 52 Z" stroke="#fff0b8" stroke-width="2.1" stroke-linejoin="round" fill="none"/>
                <path d="M63.5 52 C63.5 58.2 82.5 58.2 82.5 52 Z" fill="#f1cf72"/>
              </svg>
            </div>
            <div>
              <div class="judex-name">JUDEX</div>
              <div class="judex-tagline">BNS SECTION DISCOVERY</div>
              <div class="judex-divider">
                <span class="judex-divider-line"></span>
                <span class="judex-diamond"></span>
                <span class="judex-divider-line right"></span>
              </div>
            </div>
          </div>
        </div>
    """
    if session is None:
        left, mid, right = st.columns([6.6, 1.1, 1.6])
        with left:
            st.markdown(brand_html, unsafe_allow_html=True)
        with mid:
            render_about_popover()
        with right:
            if st.button("Admin Login", key="open_admin_login", use_container_width=True):
                open_admin_login_dialog()
        return

    username, _ = session
    pending_count = repository.count_by_status("pending")
    in_admin = st.session_state.get("view_mode") == "admin"
    left, nav_col, about_col, logout_col = st.columns([5.3, 2.0, 1.0, 1.1])
    with left:
        st.markdown(brand_html, unsafe_allow_html=True)
    with nav_col:
        toggle_label = "← Complaint Analyser" if in_admin else f"Control Room ({pending_count})"
        if st.button(toggle_label, key="toggle_workspace_view", use_container_width=True):
            st.session_state["view_mode"] = "analyser" if in_admin else "admin"
            st.rerun()
    with about_col:
        render_about_popover()
    with logout_col:
        if st.button("Log out", key="topbar_logout", use_container_width=True):
            auth.audit(username, "logout")
            _clear_admin_session()
            st.rerun()


# ---------------------------------------------------------------------------
# One-click sample complaints for the public analyser
# ---------------------------------------------------------------------------

SAMPLE_COMPLAINTS: tuple[dict[str, str], ...] = (
    {
        "label": "📱 UPI / Bank OTP Scam",
        "text": (
            "Someone called me claiming to be my bank manager and said my account "
            "was suspended. They asked for the OTP that came on my phone. I shared it "
            "and within minutes ₹45,000 was transferred out of my account. When I tried "
            "to call them back, the number was switched off."
        ),
    },
    {
        "label": "📞 Phone Theft",
        "text": (
            "My mobile phone was snatched while I was walking home last night. Two "
            "people on a motorcycle grabbed it from my hand and rode away. I have the "
            "IMEI number and purchase bill. I need to file a police complaint and block "
            "my SIM."
        ),
    },
    {
        "label": "🛡️ Self-Defense",
        "text": (
            "A stranger tried to snatch my bag on the street. I pushed them away and "
            "they fell and got a minor bruise. I only used force to protect myself and "
            "my belongings. I did not intend to hurt anyone seriously."
        ),
    },
    {
        "label": "💬 Criminal Intimidation",
        "text": (
            "My neighbour has been sending me threatening messages for the past week, "
            "saying they will harm my family if I do not sell them my plot at a low "
            "price. I am scared for my safety and have saved all the messages as proof."
        ),
    },
)

# ---------------------------------------------------------------------------
# Lawyer recommendations by complaint category
# ---------------------------------------------------------------------------

LAWYER_RECOMMENDATIONS: dict[str, dict[str, str]] = {
    "Theft": {
        "type": "Criminal lawyer",
        "why": "For filing an FIR, dealing with stolen property, and recovering goods.",
    },
    "Cyber Fraud": {
        "type": "Cyber / IT lawyer",
        "why": "For online fraud, UPI scams, and reporting on cybercrime.gov.in.",
    },
    "Cyberbullying": {
        "type": "Cyber / IT lawyer",
        "why": "For online harassment, abusive content, and platform complaints.",
    },
    "Identity Theft": {
        "type": "Cyber / IT lawyer",
        "why": "For impersonation, fake accounts, and identity misuse.",
    },
    "Harassment": {
        "type": "Criminal lawyer",
        "why": "For repeated unwanted contact and harassment complaints.",
    },
    "Physical Assault": {
        "type": "Criminal lawyer",
        "why": "For violent offence cases and medico-legal documentation.",
    },
    "Financial Scam": {
        "type": "Criminal / Consumer lawyer",
        "why": "For fraud, unauthorized payments, and bank disputes.",
    },
    "Online Abuse": {
        "type": "Cyber / IT lawyer",
        "why": "For abusive posts, doxxing, and online threat reports.",
    },
    "Robbery & Snatching": {
        "type": "Criminal lawyer",
        "why": "For snatching/robbery FIRs and stolen-item recovery.",
    },
    "Extortion": {
        "type": "Criminal lawyer",
        "why": "For blackmail, threats, and extortion cases.",
    },
    "Cheating": {
        "type": "Criminal / Consumer lawyer",
        "why": "For false promises, fraud, and consumer disputes (call 1915).",
    },
    "Cheating by Personation": {
        "type": "Cyber / Criminal lawyer",
        "why": "For impersonation and fake-profile fraud.",
    },
    "Criminal Breach of Trust": {
        "type": "Criminal lawyer",
        "why": "For misuse of entrusted property or money.",
    },
    "Property Damage": {
        "type": "Property / Criminal lawyer",
        "why": "For damage to property and compensation claims.",
    },
    "Trespass & House-Breaking": {
        "type": "Criminal lawyer",
        "why": "For unlawful entry and forced-entry complaints.",
    },
    "Forgery & False Documents": {
        "type": "Criminal / Civil lawyer",
        "why": "For forged documents and false records.",
    },
    "Criminal Intimidation": {
        "type": "Criminal lawyer",
        "why": "For threats and intimidation complaints.",
    },
    "Sexual Offence": {
        "type": "Criminal lawyer",
        "why": "For sexual offence cases (POCSO if a minor is involved).",
    },
    "Kidnapping & Abduction": {
        "type": "Criminal lawyer",
        "why": "For kidnapping/abduction — time-critical, call 112 immediately.",
    },
    "Wrongful Restraint & Confinement": {
        "type": "Criminal lawyer",
        "why": "For unlawful confinement cases.",
    },
    "Attempted Murder": {
        "type": "Criminal lawyer",
        "why": "For life-threatening offences — emergency legal aid.",
    },
    "Public Mischief & Harmful Statements": {
        "type": "Criminal / Cyber lawyer",
        "why": "For false statements and harmful public claims.",
    },
    "Dowry Death & Matrimonial Cruelty": {
        "type": "Family lawyer",
        "why": "For dowry-related and matrimonial cruelty cases.",
    },
    "No Crime / Self-Defense": {
        "type": "Civil / General lawyer",
        "why": "For civil disputes or confirming lawful self-defense. "
        "No criminal complaint needed unless an offence is identified.",
    },
}


def _render_preset_buttons(
    presets: tuple[dict[str, str], ...],
    key_prefix: str,
    label: str,
    help_text: str,
) -> None:
    st.markdown(f'<div class="workspace-label">{label}</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for index, preset in enumerate(presets):
        with cols[index % 4]:
            if st.button(
                preset["label"],
                key=f"{key_prefix}_{index}",
                use_container_width=True,
                help=help_text,
            ):
                st.session_state["_sample_chosen"] = preset["text"]
                st.rerun()


def render_sample_chips() -> None:
    """Render clickable sample-complaint chips below the incident text box."""
    _render_preset_buttons(
        SAMPLE_COMPLAINTS,
        "sample",
        "Try a sample complaint",
        "Click to load this example into the box above.",
    )


def render_bns_lookup() -> None:
    """Compact BNS section catalogue search."""
    with st.expander("🔎 Quick BNS Section Lookup", expanded=False):
        st.caption(
            "Look up any Bharatiya Nyaya Sanhita section by number or keyword. "
            "This is for reference only — not legal advice."
        )
        query = st.text_input(
            "Search BNS sections",
            placeholder="e.g. 303, cheating, defamation, theft",
            key="bns_lookup_query",
            label_visibility="collapsed",
        )
        if query.strip():
            q = query.strip().lower()
            matches = []
            for section in SECTIONS:
                score = 0
                if q.isdigit() and section.number == int(q):
                    score = 100
                if q in section.title.lower():
                    score = max(score, 80)
                if q in section.category.lower():
                    score = max(score, 60)
                for term in section.keywords:
                    if q in term.lower():
                        score = max(score, 40)
                if score > 0:
                    matches.append((score, section))
            matches.sort(key=lambda x: (-x[0], x[1].number))
            if matches:
                for _, section in matches[:20]:
                    st.markdown(
                        f"<div class='bns-lookup-row'>"
                        f"<strong>Section {section.number}</strong> · {section.title}<br>"
                        f"<small style='color:#9fb2d4'>{section.category}</small>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No BNS sections matched your search.")
        else:
            st.info("Type a section number (e.g. 303) or keyword (e.g. cheating) to search.")


def render_lawyer_recommendation(top_classifier: str) -> None:
    """Recommend a lawyer type based on the detected complaint category."""
    rec = LAWYER_RECOMMENDATIONS.get(top_classifier)
    if not rec:
        return
    st.markdown(
        f"""
        <div class='lawyer-card'>
          <div class='lawyer-head'>
            <div class='lawyer-icon'>⚖️</div>
            <div>
              <div class='lawyer-kicker'>Suggested legal help</div>
              <h2 class='lawyer-title'>Consult a {rec['type']}</h2>
            </div>
          </div>
          <div class='lawyer-why'>{rec['why']}</div>
          <div class='lawyer-foot'>
            Judex is an information helper, not a law firm. Always consult a qualified
            legal professional before acting on any result.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_download_summary(
    input_text: str,
    top_classifier: str,
    results: list,
    best: object | None,
) -> None:
    """Offer a downloadable complaint & BNS summary (.md)."""
    lines: list[str] = []
    lines.append("# Judex — Complaint & BNS Summary")
    lines.append("")
    lines.append(f"Generated: {_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")
    lines.append("## Incident Description")
    lines.append("")
    lines.append(input_text.strip())
    lines.append("")
    lines.append("## Detected Category")
    lines.append("")
    lines.append(f"- **Category:** {top_classifier}")
    lines.append("")
    lines.append("## Matched BNS Section(s)")
    lines.append("")
    if results:
        for index, result in enumerate(results, start=1):
            lines.append(
                f"{index}. **BNS Section {result.section.number}** — {result.section.title}"
            )
            lines.append(f"   - Evidence strength: {result.confidence}%")
            if result.matched_terms:
                lines.append(f"   - Matched terms: {', '.join(result.matched_terms)}")
            lines.append("")
    else:
        lines.append("- No BNS section matched confidently.")
        lines.append("")
    lines.append("## Legal Notice")
    lines.append("")
    lines.append(
        "Judex is a classification and information helper only. It is not a substitute "
        "for a lawyer and does not provide a definitive determination of which BNS "
        "provision applies. Please consult a qualified legal professional for legal advice."
    )
    lines.append("")
    lines.append("---")
    lines.append("*This summary was generated by Judex and is not a legal document.*")

    content = "\n".join(lines)
    st.download_button(
        "📄 Download Summary (.md)",
        data=content,
        file_name=f"judex_summary_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        use_container_width=True,
        key="download_summary",
    )


PUBLIC_LEFT_DRAWER_HTML = """
<details class="public-edge-drawer" aria-label="Quick tools and navigation">
  <summary>☰ Quick tools</summary>
  <div class="edge-drawer-panel">
    <div class="edge-drawer-title">Quick tools</div>
    <div class="edge-drawer-sub">Judex · BNS Helper</div>
    <div class="edge-drawer-group">Navigate</div>
    <a href="#page-top">↑ Top</a>
    <a href="#analyse-box">⚖️ Analyse</a>
    <a href="#sample-chips">✨ Samples</a>
    <a href="#guided-intake">📝 Guided intake</a>
    <a href="#results">📊 Results</a>
    <a href="#bns-lookup">🔎 BNS lookup</a>
    <div class="edge-drawer-group">Helper</div>
    <a href="#legal-notice">⚠️ Legal notice</a>
    <a href="#helplines">🚨 Helplines</a>
    <a href="#evidence-checklist">✅ Evidence checklist</a>
    <a href="#summary-download">📄 Download summary</a>
  </div>
</details>
"""


def _anchor(name: str) -> None:
    """Invisible scroll target for the click-to-open left drawer."""
    st.markdown(f'<div id="{name}" class="anchor-point"></div>', unsafe_allow_html=True)


def render_analyser_workspace(repository: FeedbackRepository) -> None:
    st.markdown(PUBLIC_LEFT_DRAWER_HTML, unsafe_allow_html=True)
    _anchor("page-top")
    if "analyser_input_widget" not in st.session_state:
        st.session_state["analyser_input_widget"] = ""

    chosen_sample = st.session_state.pop("_sample_chosen", None)
    if chosen_sample:
        st.session_state["analyser_input_widget"] = chosen_sample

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

    _anchor("legal-notice")
    _anchor("guided-intake")
    st.markdown('<div class="workspace-label">Describe the incident</div>', unsafe_allow_html=True)
    with st.expander("Guided intake (optional) — build your description step by step"):
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            g_what = st.text_input("What happened?", placeholder="e.g. Someone took my phone / asked for OTP", key="guided_what")
            g_when_where = st.text_input("When & where?", placeholder="e.g. Yesterday evening at the metro station", key="guided_when_where")
            g_who = st.text_input("Who was involved?", placeholder="e.g. Unknown caller / neighbour", key="guided_who")
        with g_col2:
            g_loss = st.text_input("Money, property, or injury?", placeholder="e.g. Rs 15,000 via UPI / bruised arm", key="guided_loss")
            g_threat = st.text_input("Threats or force used?", placeholder="e.g. Threatened to leak photos", key="guided_threat")
            g_evidence = st.text_input("Evidence available?", placeholder="e.g. Screenshots, transaction ID, CCTV", key="guided_evidence")
        if st.button("Fill description from answers", key="guided_fill_btn", use_container_width=True):
            parts = [
                f"{g_what.strip()}." if g_what.strip() else "",
                f"It happened {g_when_where.strip()}." if g_when_where.strip() else "",
                f"Involved: {g_who.strip()}." if g_who.strip() else "",
                f"Loss or injury: {g_loss.strip()}." if g_loss.strip() else "",
                f"Threats or force: {g_threat.strip()}." if g_threat.strip() else "",
                f"Evidence: {g_evidence.strip()}." if g_evidence.strip() else "",
            ]
            composed = " ".join(p for p in parts if p).strip()
            if composed:
                st.session_state["analyser_input_widget"] = composed
                st.rerun()
            else:
                st.warning("Fill at least one field above first.")

    _anchor("analyse-box")
    with st.container(border=True):
        input_text = st.text_area(
            "Describe what happened",
            placeholder="Example: Someone called claiming to be my bank manager, asked for my OTP, and money was transferred from my account. They then threatened me when I tried to complain.",
            height=140,
            key="analyser_input_widget",
            help="Avoid sharing Aadhaar numbers, bank account details, passwords, OTPs, addresses, or other sensitive identifiers.",
        )
        _anchor("sample-chips")
        render_sample_chips()
        st.caption(
            "Tip: Write the actions, property or money involved, threats/force, and any online account or message. Do not include passwords, OTPs, or full account numbers."
        )
        analyse = st.button("Analyse complaint  →", type="primary", use_container_width=True)
        if analyse:
            if len(input_text.strip()) < 12:
                st.error("Please enter a little more detail (at least 12 characters).")
            else:
                engine = build_engine(repository)
                analysis = engine.analyse(input_text)
                st.session_state["latest_analysis"] = analysis
                st.session_state["latest_input_text"] = input_text
                history = list(st.session_state.get("analysis_history", []))
                top_cat = max(
                    analysis.classifier_probabilities,
                    key=analysis.classifier_probabilities.get,
                )
                top_sec = (
                    f"BNS {analysis.section_matches[0].section.number} ({analysis.section_matches[0].confidence}%)"
                    if analysis.section_matches
                    else "None"
                )
                history.insert(
                    0,
                    {
                        "snippet": input_text.strip()[:90],
                        "category": top_cat,
                        "top_section": top_sec,
                    },
                )
                st.session_state["analysis_history"] = history[:5]

    history = st.session_state.get("analysis_history", [])
    if history:
        with st.expander(f"Session history & comparison ({len(history)})"):
            st.dataframe(pd.DataFrame(history), hide_index=True, use_container_width=True)
            if st.button("Clear session history", key="clear_analysis_history"):
                st.session_state.pop("analysis_history", None)
                st.rerun()

    analysis = st.session_state.get("latest_analysis")
    top_classifier = ""
    results = []
    best = None
    _anchor("results")
    if analysis is not None:
        results = analysis.section_matches
        best = results[0] if results else None
        top_classifier = max(
            analysis.classifier_probabilities,
            key=analysis.classifier_probabilities.get,
        )
        render_classifier_graph(analysis.classifier_probabilities)
        render_related_allegations(analysis)
        matcher = build_engine(repository).matcher
        if top_classifier == "No Crime / Self-Defense" and not results:
            st.info(
                "No BNS offence identified — this narrative appears to describe lawful "
                "self-defense or a non-criminal situation."
            )
        elif not matcher.is_confident(best, results[1] if len(results) > 1 else None):
            st.info(
                "Judex could not confidently identify a supported BNS section from this "
                "description. Add facts such as the action, threats/force used, property, "
                "relationship, or injury."
            )
            if results:
                with st.expander("Show low-confidence possibilities"):
                    for index, result in enumerate(results, start=1):
                        render_match(
                            result,
                            index,
                            st.session_state.get("latest_input_text", ""),
                            matcher.profile,
                        )
        else:
            st.success("Judex found the following possible BNS match(es).")
            for index, result in enumerate(results, start=1):
                render_match(
                    result,
                    index,
                    st.session_state.get("latest_input_text", ""),
                    matcher.profile,
                )
            render_candidate_comparison(results)
        render_ai_explanation(
            st.session_state.get("latest_input_text", ""),
            top_classifier,
            results,
        )
        render_contact_and_steps_guidance(top_classifier)
        latest_text = st.session_state.get("latest_input_text", "")
        is_urgent, helplines = detect_safety_helplines(latest_text, top_classifier)
        if is_urgent:
            st.error(
                "Immediate safety notice: If someone is in immediate danger, injured, or a minor is at risk, "
                "call Emergency Services (**112**) or Childline (**1098**) right away."
            )
        with st.expander("Helplines & reporting portals", expanded=is_urgent):
            for label, detail in helplines:
                st.markdown(f"- **{label}:** {detail}")

        draft_md = build_complaint_draft(latest_text, top_classifier, results)
        with st.expander("Written complaint draft & evidence checklist"):
            st.markdown(draft_md)
            st.download_button(
                "Download complaint draft (.md)",
                data=draft_md.encode("utf-8"),
                file_name="judex_complaint_draft.md",
                mime="text/markdown",
                key="download_complaint_draft",
                use_container_width=True,
            )
        render_feedback(
            repository,
            st.session_state["latest_input_text"],
            top_classifier,
            best.section.number if best is not None else None,
        )

    _anchor("helplines")
    _anchor("evidence-checklist")
    st.divider()
    render_lawyer_recommendation(top_classifier)
    _anchor("summary-download")
    render_download_summary(
        st.session_state.get("latest_input_text", ""),
        top_classifier,
        results,
        best,
    )
    _anchor("bns-lookup")
    render_bns_lookup()


def main() -> None:
    repository = get_repository()
    # Initialise the library table so uploads work out of the box.
    _library_init(repository)
    # Anonymous public visitors do not need an auth database connection once
    # initial admin provisioning has completed.
    needs_auth = not st.session_state.get("_admins_bootstrapped") or bool(
        st.session_state.get("admin_username")
    )
    auth = get_auth_repository() if needs_auth else None
    session = None
    if auth is not None:
        bootstrap_configured_admins(auth)
        session = _active_admin_session(auth)
    if st.session_state.pop("_session_expired_notice", False):
        st.warning("Your admin session expired after inactivity. Sign in again to continue.")

    render_topbar(repository, auth, session)

    if session is not None and st.session_state.get("view_mode") == "admin":
        username, role = session
        render_admin_workspace(repository, auth, username, role)
    else:
        render_analyser_workspace(repository)


main()
