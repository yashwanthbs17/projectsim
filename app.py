"""ProjectSim: hybrid NLP project-topic similarity checker (Streamlit)."""
from __future__ import annotations

import html
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from corpus import records
from engine import (SimilarityEngine, alpha_sweep, best_threshold, calibrated_bands,
                    log_submission, preprocess, read_log, verdict_for)
from eval_pairs import PAIRS

st.set_page_config(page_title="ProjectSim", page_icon="🔎", layout="wide")

INK, LAV, MINT, PEACH = "#2E2A3B", "#B9A9E8", "#7FC4A6", "#F3C6A5"
VERDICT_STYLE = {  # background, text colour, hint
    "Similar": ("#F8D9DE", "#8E2F42"),
    "Needs Review": ("#FCEBCF", "#8A5513"),
    "Not Similar": ("#D6EFE3", "#226B4B"),
}
DEFAULTS = {"alpha": 0.65, "t_review": 0.65, "t_similar": 0.85, "top_k": 5}
EXAMPLES = [
    "Student Attendance System using Face Recognition",
    "Face-based Marking of Class Presence",
    "AES-based Image Encryption",
]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Lora:wght@500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
h1, h2, h3 { font-family: 'Lora', Georgia, serif !important; color: #2E2A3B; letter-spacing: -0.01em; }
.block-container { padding-top: 2.2rem; max-width: 1150px; }
.sub { color: #6B6680; margin: -0.4rem 0 1.4rem 0; font-size: 1.02rem; }
.verdict { border-radius: 14px; padding: 1.1rem 1.3rem; margin: 0.4rem 0 1.2rem 0; }
.verdict .vl { font-family: 'Lora', Georgia, serif; font-size: 1.7rem; font-weight: 600; line-height: 1.2; }
.verdict .va { font-weight: 600; margin-top: 0.15rem; }
.verdict .vs { margin-top: 0.45rem; opacity: 0.9; font-size: 0.95rem; }
.mcard { background: #fff; border: 1px solid #E7E2F1; border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 0.7rem; }
.mhead { display: flex; justify-content: space-between; gap: 0.8rem; align-items: baseline; margin-bottom: 0.5rem; }
.mtitle { font-weight: 600; color: #2E2A3B; }
.chip { display: inline-block; border-radius: 999px; padding: 0.12rem 0.65rem; font-size: 0.8rem; margin: 0.15rem 0.3rem 0.15rem 0; }
.chip.year { background: #EFEAFA; color: #5B4A99; white-space: nowrap; }
.chip.term { background: #D6EFE3; color: #226B4B; }
.chip.tok { background: #EFEAFA; color: #4B3E80; }
.chip.w { background: #FCEBCF; color: #7A4A0F; }
.meter { display: grid; grid-template-columns: 78px 1fr 44px; gap: 0.6rem; align-items: center; margin: 0.18rem 0; font-size: 0.85rem; color: #4A4560; }
.mt { height: 8px; background: #F1EEF7; border-radius: 99px; overflow: hidden; }
.mf { height: 100%; border-radius: 99px; }
.mv { text-align: right; font-variant-numeric: tabular-nums; }
.step { background: #fff; border: 1px solid #E7E2F1; border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 0.7rem; }
.step h4 { margin: 0 0 0.35rem 0; font-family: 'Lora', Georgia, serif; color: #2E2A3B; }
.step p { margin: 0.2rem 0; color: #4A4560; }
.formula { background: #F6F3FC; border-radius: 10px; padding: 0.6rem 0.9rem; font-family: ui-monospace, Menlo, Consolas, monospace; color: #3B3260; }
.note { background: #FCEBCF; color: #6F4410; border-radius: 10px; padding: 0.6rem 0.9rem; font-size: 0.92rem; margin: 0.4rem 0 0.8rem 0; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- state
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("submitted", None)
st.session_state.setdefault("title_in", "")


@st.cache_resource(show_spinner="Loading models and building the index...")
def get_engine(use_sbert: bool) -> SimilarityEngine:
    return SimilarityEngine(records(), use_sbert=use_sbert)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def apply_bands(rev: float, sim: float):
    st.session_state["t_review"], st.session_state["t_similar"] = round(rev, 2), round(sim, 2)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Scoring settings")
    backend_choice = st.radio("Semantic model", ["SBERT (all-MiniLM-L6-v2)", "LSA stand-in (offline demo)"], index=0)
    engine = get_engine(backend_choice.startswith("SBERT"))
    if engine.backend == "sbert":
        st.success(engine.backend_note)
    else:
        st.warning(engine.backend_note + ". Scores are only indicative until SBERT loads.")

    st.slider("α (weight on semantic score)", 0.0, 1.0, step=0.05, key="alpha",
              help="S = α·semantic + (1 − α)·lexical. Tune it in the Evaluation tab.")
    st.slider("Needs Review from", 0.0, 1.0, step=0.01, key="t_review")
    st.slider("Similar from", 0.0, 1.0, step=0.01, key="t_similar")
    if st.session_state["t_review"] > st.session_state["t_similar"]:
        st.error("'Needs Review' must not be higher than 'Similar'.")
    st.slider("Matches to show", 3, 10, key="top_k")
    st.button("Reset to slide values", on_click=reset_defaults)
    st.caption("Initial bands come from the Phase I slides. Calibrate them on faculty labels in the Evaluation tab.")

alpha, t_rev, t_sim, top_k = (st.session_state[k] for k in ("alpha", "t_review", "t_similar", "top_k"))

# ---------------------------------------------------------------- helpers
def meter(label: str, val: float, color: str) -> str:
    return (f'<div class="meter"><span>{label}</span><div class="mt"><div class="mf" '
            f'style="width:{max(0, min(1, val)) * 100:.0f}%;background:{color}"></div></div>'
            f'<span class="mv">{val:.2f}</span></div>')


def run_check(title: str, abstract: str = ""):
    st.session_state["submitted"] = (title.strip(), abstract.strip())
    ms = engine.search(title, abstract, alpha, 1)
    if ms:
        v, _ = verdict_for(ms[0].hybrid, t_rev, t_sim)
        log_submission(title.strip(), abstract.strip(), alpha, ms[0].title, ms[0].hybrid, v)


def use_example(t: str):
    st.session_state["title_in"] = t
    run_check(t)


# ---------------------------------------------------------------- header
st.markdown("# ProjectSim")
st.markdown('<div class="sub">Check whether a project topic has been done before, using lexical and semantic matching together.</div>',
            unsafe_allow_html=True)

tab_check, tab_how, tab_eval, tab_data = st.tabs(["Check a title", "How it works", "Evaluation", "Corpus and log"])

# ================================================================ TAB 1
with tab_check:
    with st.form("check_form", clear_on_submit=False):
        title = st.text_input("Proposed project title", key="title_in",
                              placeholder="e.g. Automated Attendance Marking using Facial Recognition")
        with st.expander("Add a short abstract (optional)"):
            abstract = st.text_area("Abstract", height=90, label_visibility="collapsed",
                                    placeholder="Two or three sentences. It adjusts the score slightly; the corpus holds titles only.")
        submitted = st.form_submit_button("Check title", type="primary")
    if submitted:
        if not title.strip():
            st.warning("Enter a project title to check.")
        else:
            run_check(title, abstract)

    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for c, ex in zip(cols, EXAMPLES):
        c.button(ex, key=f"ex_{ex}", on_click=use_example, args=(ex,), width="stretch")

    sub = st.session_state["submitted"]
    if sub:
        q_title, q_abs = sub
        if not preprocess(q_title):
            st.info("This title has no meaningful words after cleaning. Add more descriptive words.")
        else:
            matches = engine.search(q_title, q_abs, alpha, top_k)
            top = matches[0]
            verdict, action = verdict_for(top.hybrid, t_rev, t_sim)
            bg, fg = VERDICT_STYLE[verdict]
            st.markdown(
                f'<div class="verdict" style="background:{bg};color:{fg}">'
                f'<div class="vl">{verdict}</div><div class="va">Suggested action: {action}</div>'
                f'<div class="vs">Closest match: {html.escape(top.title)} ({html.escape(top.year)}), score {top.hybrid:.2f}</div></div>',
                unsafe_allow_html=True,
            )
            if verdict == "Not Similar" and top.semantic >= 0.7:
                st.markdown('<div class="note">The semantic score is high but the combined score is below your bands. '
                            'The bands may be set too high for this model. Calibrate them in the Evaluation tab.</div>',
                            unsafe_allow_html=True)

            left, right = st.columns([3, 2], gap="large")
            with left:
                st.markdown(f"#### Top {len(matches)} matches")
                for i, m in enumerate(matches, 1):
                    terms = "".join(f'<span class="chip term">{html.escape(t)}</span>' for t in m.shared) \
                        or '<span style="color:#8A859C;font-size:0.85rem">No shared words. This match comes from meaning alone.</span>'
                    st.markdown(
                        f'<div class="mcard"><div class="mhead"><span class="mtitle">{i}. {html.escape(m.title)}</span>'
                        f'<span class="chip year">{html.escape(m.year)}</span></div>'
                        f'{meter("Hybrid", m.hybrid, "#7FC4A6")}{meter("Semantic", m.semantic, "#B9A9E8")}'
                        f'{meter("Lexical", m.lexical, "#F3C6A5")}<div style="margin-top:0.4rem">{terms}</div></div>',
                        unsafe_allow_html=True,
                    )
            with right:
                st.markdown("#### Score breakdown")
                short = [(m.title[:26] + "…") if len(m.title) > 27 else m.title for m in matches]
                fig = go.Figure()
                for name, vals, col in (("Semantic", [m.semantic for m in matches], LAV),
                                        ("Lexical", [m.lexical for m in matches], PEACH),
                                        ("Hybrid", [m.hybrid for m in matches], MINT)):
                    fig.add_bar(y=short, x=vals, name=name, orientation="h", marker_color=col)
                fig.update_layout(barmode="group", height=120 + 62 * len(matches), margin=dict(l=0, r=0, t=10, b=0),
                                  yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], gridcolor="#EFEAFA"),
                                  plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                  legend=dict(orientation="h", y=-0.12), font=dict(color=INK))
                st.plotly_chart(fig, width="stretch")
                st.caption(f"α = {alpha:.2f}. Review from {t_rev:.2f}, Similar from {t_sim:.2f}.")

# ================================================================ TAB 2
with tab_how:
    st.markdown("### Follow one title through the pipeline")
    demo = st.text_input("Title to trace", value=(st.session_state["submitted"] or ("", ""))[0] or EXAMPLES[1], key="trace")
    if preprocess(demo):
        info = engine.explain(demo)
        ms = engine.search(demo, "", alpha, 1)
        m = ms[0]
        verdict, action = verdict_for(m.hybrid, t_rev, t_sim)
        toks = "".join(f'<span class="chip tok">{html.escape(t)}</span>' for t in info["tokens"])
        wts = "".join(f'<span class="chip w">{html.escape(t)} {w:.2f}</span>' for t, w in info["weights"])
        vec = engine.encode([demo])[0][:6]
        st.markdown(f'<div class="step"><h4>1. Preprocess</h4><p>Lowercase, expand abbreviations, drop stopwords and generic words, reduce words to their root.</p>'
                    f'<p><b>Expanded:</b> {html.escape(info["expanded"])}</p>{toks}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="step"><h4>2. TF-IDF (lexical)</h4><p>Each word gets a weight: how often it appears in the title × how rare it is across all past titles. '
                    f'Unigrams and bigrams are used. Weights for this title:</p>{wts}'
                    f'<p>Cosine similarity with each past title measures the overlap of these weighted words.</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="step"><h4>3. SBERT (semantic)</h4><p>The model turns the sentence into a vector of {info["dim"]} numbers. '
                    f'Titles with similar meaning get similar vectors, even with different words. '
                    f'First six numbers: <code>{", ".join(f"{x:.3f}" for x in vec)}</code></p>'
                    f'<p>Backend in use: <b>{html.escape(engine.backend_note)}</b></p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="step"><h4>4. Fuse</h4><p>For the closest title, <b>{html.escape(m.title)}</b>:</p>'
                    f'<div class="formula">S = {alpha:.2f} × {m.semantic:.2f} + {1 - alpha:.2f} × {m.lexical:.2f} = {m.hybrid:.2f}</div></div>',
                    unsafe_allow_html=True)
        bg, fg = VERDICT_STYLE[verdict]
        st.markdown(f'<div class="step"><h4>5. Decide</h4><p>Not Similar below {t_rev:.2f}. Needs Review from {t_rev:.2f}. Similar from {t_sim:.2f}.</p>'
                    f'<p><span class="chip" style="background:{bg};color:{fg};font-weight:600">{verdict}: {action}</span></p></div>',
                    unsafe_allow_html=True)
    else:
        st.info("Enter a title with meaningful words to trace it.")

# ================================================================ TAB 3
@st.cache_data(show_spinner=False)
def pair_scores_cached(backend: str, pairs: tuple):
    return engine.pair_scores(list(pairs))


with tab_eval:
    st.markdown("### Evaluate against labelled pairs")
    st.markdown('<div class="note">The built-in 40 pairs are <b>placeholders drafted by the developers</b>. '
                'Upload faculty-labelled pairs for real results. Tuning α and measuring F1 on the same pairs is optimistic, '
                'so keep a separate test split for the final report.</div>', unsafe_allow_html=True)
    up = st.file_uploader("Faculty-labelled pairs (CSV with columns title_a, title_b, label; label 1 = repeat, 0 = different)", type="csv")
    pairs = PAIRS
    if up is not None:
        try:
            df_up = pd.read_csv(io.BytesIO(up.getvalue()))
            assert {"title_a", "title_b", "label"} <= set(df_up.columns)
            pairs = [(str(a), str(b), int(l)) for a, b, l in zip(df_up.title_a, df_up.title_b, df_up.label)]
            assert len(set(l for _, _, l in pairs)) == 2, "need both label 0 and label 1"
        except Exception as e:
            st.error(f"Could not read the file: {e}. Expected columns: title_a, title_b, label (0 or 1).")
            pairs = PAIRS

    lex, sem = pair_scores_cached(engine.backend, tuple(pairs))
    y = np.array([p[2] for p in pairs])
    hyb = alpha * sem + (1 - alpha) * lex

    rows = []
    for name, s in (("TF-IDF only (α = 0)", lex), ("Semantic only (α = 1)", sem), (f"Hybrid (α = {alpha:.2f})", hyb)):
        b = best_threshold(s, y)
        rows.append({"Method": name, "Best threshold": round(b["t"], 3), "Precision": round(b["p"], 3),
                     "Recall": round(b["r"], 3), "F1": round(b["f1"], 3)})
    st.markdown(f"#### Method comparison ({len(pairs)} pairs, semantic model: {engine.backend.upper()})")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    sweep = pd.DataFrame(alpha_sweep(lex, sem, y))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### F1 for every α")
        best_a = sweep.loc[sweep["f1"].idxmax()]
        f = go.Figure(go.Scatter(x=sweep["alpha"], y=sweep["f1"], mode="lines+markers", line=dict(color="#7C6BC4"),
                                 marker=dict(color="#7C6BC4")))
        f.add_vline(x=alpha, line_dash="dot", line_color="#B9A9E8", annotation_text="current α")
        f.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0), xaxis_title="α", yaxis_title="best F1",
                        yaxis=dict(range=[0, 1.02], gridcolor="#EFEAFA"), plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
        st.plotly_chart(f, width="stretch")
        st.caption(f"Highest F1 on this set: {best_a['f1']:.3f} at α = {best_a['alpha']:.2f}. "
                   "A flat curve means α matters little for these pairs.")
    with c2:
        st.markdown("#### Score spread by true label")
        long = pd.DataFrame({
            "Score": np.concatenate([lex, sem, hyb]),
            "Method": ["TF-IDF"] * len(y) + ["Semantic"] * len(y) + ["Hybrid"] * len(y),
            "Label": np.tile(np.where(y == 1, "Repeat", "Different"), 3),
        })
        bx = px.box(long, x="Method", y="Score", color="Label", color_discrete_map={"Repeat": MINT, "Different": "#E8A8B4"})
        bx.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0), plot_bgcolor="rgba(0,0,0,0)",
                         paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#EFEAFA"), font=dict(color=INK))
        st.plotly_chart(bx, width="stretch")
        st.caption("The more the two boxes overlap, the harder it is to pick a threshold.")

    rev, sim = calibrated_bands(hyb, y)
    st.markdown("#### Calibrated bands")
    st.write(f"For α = {alpha:.2f}: **Similar from {sim:.2f}** (best F1) and **Needs Review from {rev:.2f}** "
             "(lowest score that still catches at least 95% of repeats).")
    st.button("Apply these bands to the checker", on_click=apply_bands, args=(rev, sim))

    with st.expander("Show all pairs with their scores"):
        st.dataframe(pd.DataFrame({"Title A": [p[0] for p in pairs], "Title B": [p[1] for p in pairs],
                                   "Label": y, "Lexical": lex.round(3), "Semantic": sem.round(3), "Hybrid": hyb.round(3)}),
                     hide_index=True, width="stretch")

# ================================================================ TAB 4
with tab_data:
    recs = pd.DataFrame(records())
    a, b, c = st.columns(3)
    a.metric("Past titles", len(recs))
    b.metric("Academic years", recs["year"].nunique())
    c.metric("Vocabulary (TF-IDF terms)", engine.X.shape[1])
    per_year = recs.groupby("year", sort=True).size().reset_index(name="Titles")
    yc = px.bar(per_year, x="year", y="Titles", color_discrete_sequence=[LAV])
    yc.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, plot_bgcolor="rgba(0,0,0,0)",
                     paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#EFEAFA"), font=dict(color=INK))
    st.plotly_chart(yc, width="stretch")
    q = st.text_input("Search past titles", placeholder="Type a word, e.g. blockchain")
    view = recs[recs["title"].str.contains(q, case=False, regex=False)] if q else recs
    st.dataframe(view.rename(columns={"id": "ID", "year": "Year", "title": "Title"}), hide_index=True,
                 width="stretch", height=300)
    st.markdown("#### Submission log")
    log = read_log()
    if log:
        st.dataframe(pd.DataFrame(log, columns=["Time", "Submitted title", "Closest match", "Score", "Verdict"]).round({"Score": 2}),
                     hide_index=True, width="stretch")
    else:
        st.caption("No checks yet. Titles you check on the first tab are logged here.")
