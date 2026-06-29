from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
from datetime import datetime
import json

import pandas as pd
import streamlit as st

from matching_engine import (
    ALUMNI_ALIASES,
    DEFAULT_WEIGHTS,
    MISSING,
    STUDENT_ALIASES,
    WEIGHT_LABELS,
    auto_map_columns,
    build_model_card,
    run_matching,
    summarize_data_quality,
)
from export_utils import build_export_workbook

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = APP_DIR / "sample_data"
STUDENT_SAMPLE = SAMPLE_DIR / "Student test group mentoring 6-15-26.xlsx"
ALUMNI_SAMPLE = SAMPLE_DIR / "Alumni test group mentoring 6-15-26.xlsx"
PRESET_FILE = APP_DIR / "saved_scoring_presets.json"

BUILT_IN_PRESETS: Dict[str, Dict] = {
    "Balanced review": {
        "description": "Balanced default with interests now weighted more than major.",
        "weights": {
            "semantic_similarity": 25,
            "interest_overlap": 30,
            "other_interest_overlap": 15,
            "major_alignment": 10,
            "class_fit": 10,
            "mentor_readiness": 10,
        },
    },
    "Interest-first mentoring": {
        "description": "Best for feedback that shared interests and other interests should matter more than major.",
        "weights": {
            "semantic_similarity": 20,
            "interest_overlap": 40,
            "other_interest_overlap": 20,
            "major_alignment": 5,
            "class_fit": 7,
            "mentor_readiness": 8,
        },
    },
    "Semantic AI heavy": {
        "description": "Best when written goals/background should drive matching more than checklist overlap.",
        "weights": {
            "semantic_similarity": 45,
            "interest_overlap": 25,
            "other_interest_overlap": 10,
            "major_alignment": 7,
            "class_fit": 5,
            "mentor_readiness": 8,
        },
    },
    "Major/class requirements strict": {
        "description": "Best when major and class preferences should be treated as strong requirements.",
        "weights": {
            "semantic_similarity": 15,
            "interest_overlap": 25,
            "other_interest_overlap": 10,
            "major_alignment": 25,
            "class_fit": 15,
            "mentor_readiness": 10,
        },
    },
    "Exploratory networking": {
        "description": "Best for broad career conversations where readiness and interests matter most.",
        "weights": {
            "semantic_similarity": 20,
            "interest_overlap": 32,
            "other_interest_overlap": 18,
            "major_alignment": 5,
            "class_fit": 5,
            "mentor_readiness": 20,
        },
    },
}

st.set_page_config(
    page_title="IST MatchHub",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
  --psu-navy: #1E407C;
  --psu-blue: #2E69B3;
  --sky: #E8F1FC;
  --mint: #ECFDF3;
  --amber: #FFF7ED;
  --rose: #FEF3F2;
  --ink: #101828;
  --muted: #667085;
  --line: #E5E7EB;
  --bg: #F7F9FC;
}
html, body, [class*="css"] {font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;}
.block-container {padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1380px;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #FFFFFF 0%, #F7F9FC 100%); border-right: 1px solid #E5E7EB;}
.hero {
  padding: 1.55rem 1.65rem;
  border-radius: 24px;
  background:
    radial-gradient(circle at top right, rgba(255,255,255,.34), transparent 28%),
    linear-gradient(135deg, #1E407C 0%, #2E69B3 68%, #7AA7D9 100%);
  color: white;
  margin-bottom: .95rem;
  box-shadow: 0 16px 36px rgba(30,64,124,.18);
}
.hero h1 {font-size: 2.35rem; line-height: 1.05; margin: 0 0 .45rem 0; letter-spacing: -.035em;}
.hero p {font-size: 1.05rem; margin: 0; opacity: .96; max-width: 900px;}
.step-row {display:flex; gap:.55rem; flex-wrap:wrap; margin: .75rem 0 1rem 0;}
.step-pill {display:inline-flex; align-items:center; gap:.35rem; padding:.42rem .72rem; border-radius:999px; font-size:.85rem; background:#FFFFFF; border:1px solid #E5E7EB; color:#1E407C; font-weight:700; box-shadow: 0 4px 14px rgba(16,24,40,.04);}
.card {border: 1px solid var(--line); background: white; border-radius: 20px; padding: 1.05rem 1.15rem; box-shadow: 0 8px 24px rgba(16,24,40,.055); margin-bottom: .85rem;}
.soft-card {border: 1px solid #D6E6F6; background: linear-gradient(180deg, #FFFFFF 0%, #F8FBFF 100%); border-radius: 20px; padding: 1.05rem 1.15rem; margin-bottom: .85rem;}
.model-card {border-left: 5px solid #1E407C; background:#FFFFFF; border-radius: 16px; padding:1rem 1.1rem; box-shadow: 0 6px 18px rgba(16,24,40,.045); margin-bottom:.75rem;}
.metric-card {border:1px solid #E5E7EB; border-radius:18px; padding:1rem 1.1rem; background:#FFFFFF; box-shadow: 0 8px 20px rgba(16,24,40,.045);}
.metric-card .label {font-size:.75rem; color:#667085; text-transform:uppercase; letter-spacing:.055em; font-weight:800;}
.metric-card .value {font-size:1.75rem; color:#101828; font-weight:850; margin-top:.15rem;}
.metric-card .hint {font-size:.82rem; color:#667085; margin-top:.15rem;}
.badge {display:inline-block; padding:.25rem .58rem; border-radius:999px; font-size:.78rem; background:#E8F1FC; color:#1E407C; font-weight:750; margin:.12rem .25rem .12rem 0;}
.badge-green {background:#ECFDF3; color:#027A48;}
.badge-amber {background:#FFF7ED; color:#B54708;}
.badge-red {background:#FEF3F2; color:#B42318;}
.small-muted {color:#667085; font-size:.9rem;}
.section-title {font-size:1.2rem; font-weight:850; color:#101828; margin:.45rem 0 .15rem 0;}
.section-subtitle {color:#667085; font-size:.94rem; margin-top:0;}
.match-card {border: 1px solid #E5E7EB; border-radius: 22px; padding: 1.05rem 1.15rem; background: #FFFFFF; box-shadow: 0 8px 26px rgba(16,24,40,.055); margin-bottom: 1rem;}
.match-title {font-size:1.08rem; font-weight:850; color:#101828; margin-bottom:.25rem;}
.score-bubble {display:inline-block; min-width:68px; text-align:center; padding:.45rem .65rem; border-radius: 999px; color:white; font-weight:850; background:#1E407C;}
.hr {height:1px; background:#E5E7EB; margin:.8rem 0;}
div[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden;}
.stButton > button {border-radius: 12px; font-weight: 750;}
[data-testid="stFileUploader"] section {border-radius: 16px; border:1px dashed #B8CCE4; background:#F8FBFF;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def load_saved_presets() -> Dict[str, Dict]:
    """Load locally saved scoring presets from the app folder.

    In Colab this persists during the current runtime. The app also lets staff
    download/upload JSON presets so a preset can be reused later.
    """
    if not PRESET_FILE.exists():
        return {}
    try:
        data = json.loads(PRESET_FILE.read_text())
        if isinstance(data, dict):
            cleaned = {}
            for name, preset in data.items():
                if isinstance(preset, dict) and isinstance(preset.get("weights"), dict):
                    cleaned[str(name)] = preset
            return cleaned
    except Exception:
        return {}
    return {}


def save_scoring_preset(name: str, weights: Dict[str, float], description: str = "Custom staff-created preset") -> None:
    presets = load_saved_presets()
    presets[name] = {
        "description": description,
        "weights": {k: float(v) for k, v in weights.items()},
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    PRESET_FILE.write_text(json.dumps(presets, indent=2))


def apply_weights_to_session(weights: Dict[str, float]) -> None:
    for key, value in weights.items():
        st.session_state[f"weight_{key}"] = int(round(float(value)))


def active_slider_weights() -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for key, default in DEFAULT_WEIGHTS.items():
        weights[key] = float(st.session_state.get(f"weight_{key}", default))
    return weights


def preset_json_bytes(name: str, weights: Dict[str, float], description: str) -> bytes:
    payload = {
        "name": name,
        "description": description,
        "weights": {k: float(v) for k, v in weights.items()},
        "created_by": "IST MatchHub",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def read_excel_any(file_or_path, label: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(file_or_path)
        df = df.dropna(how="all").reset_index(drop=True)
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception as exc:
        st.error(f"Could not read {label}. Make sure it is a valid Excel file. Details: {type(exc).__name__}: {exc}")
        return pd.DataFrame()


def render_metric_cards(metrics: Dict[str, object]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        with col:
            if isinstance(value, tuple):
                main, hint = value
            else:
                main, hint = value, ""
            st.markdown(
                f"<div class='metric-card'><div class='label'>{label}</div><div class='value'>{main}</div><div class='hint'>{hint}</div></div>",
                unsafe_allow_html=True,
            )


def render_page_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>IST MatchHub</h1>
          <p>A clean, explainable, AI-assisted matching workspace for student–alumni mentoring. Upload spreadsheets, tune scoring presets, review transparent recommendations, and export a staff-ready workbook.</p>
        </div>
        <div class="step-row">
          <span class="step-pill">1 Upload</span>
          <span class="step-pill">2 Auto-map fields</span>
          <span class="step-pill">3 Tune scoring</span>
          <span class="step-pill">4 Review explanations</span>
          <span class="step-pill">5 Export workbook</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_settings() -> Dict:
    st.sidebar.markdown("### IST MatchHub")
    st.sidebar.caption("Staff-friendly prototype · no API keys required")

    st.sidebar.markdown("#### 1) Matching setup")
    mode_label = st.sidebar.radio(
        "Matching mode",
        ["Capacity mode — recommended", "One-to-one demo mode"],
        index=0,
        help="Capacity mode reads the alumni Mentor # field. One-to-one mode limits every alum to one student.",
    )
    nlp_label = st.sidebar.radio(
        "NLP engine",
        ["Simple + reliable: TF-IDF", "More semantic: Sentence Transformers"],
        index=0,
        help="TF-IDF works immediately. Sentence Transformers is optional and may take longer because it downloads a model.",
    )

    saved_presets = load_saved_presets()
    all_presets = {**BUILT_IN_PRESETS, **saved_presets}
    st.sidebar.markdown("#### 2) Scoring preset")
    preset_names = list(all_presets.keys())
    default_preset = "Interest-first mentoring" if "Interest-first mentoring" in preset_names else preset_names[0]
    selected_preset = st.sidebar.selectbox(
        "Choose a scoring preset",
        preset_names,
        index=preset_names.index(default_preset),
        help="Presets change the weighting of NLP, interests, major, class, and mentor readiness.",
    )
    preset = all_presets[selected_preset]
    st.sidebar.caption(preset.get("description", ""))

    apply_cols = st.sidebar.columns(2)
    with apply_cols[0]:
        if st.button("Apply preset", use_container_width=True):
            apply_weights_to_session(preset.get("weights", DEFAULT_WEIGHTS))
            st.session_state["active_preset_name"] = selected_preset
            st.rerun()
    with apply_cols[1]:
        st.download_button(
            "Download preset",
            data=preset_json_bytes(selected_preset, preset.get("weights", DEFAULT_WEIGHTS), preset.get("description", "")),
            file_name=f"{selected_preset.lower().replace(' ', '_').replace('/', '_')}_preset.json",
            mime="application/json",
            use_container_width=True,
        )

    uploaded_preset = st.sidebar.file_uploader("Upload preset JSON", type=["json"], key="preset_upload")
    if uploaded_preset is not None:
        try:
            data = json.loads(uploaded_preset.getvalue().decode("utf-8"))
            name = str(data.get("name", "Uploaded preset")).strip() or "Uploaded preset"
            weights_from_file = data.get("weights", {})
            if not isinstance(weights_from_file, dict):
                raise ValueError("Preset file needs a weights object.")
            apply_weights_to_session(weights_from_file)
            save_scoring_preset(name, weights_from_file, data.get("description", "Uploaded scoring preset"))
            st.sidebar.success(f"Loaded preset: {name}")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Could not load preset JSON: {type(exc).__name__}: {exc}")

    with st.sidebar.expander("Tweak scoring weights", expanded=True):
        st.caption("Drag these to tune the model. They do not need to add to 100; the app normalizes them automatically.")
        minimum_score = st.slider("Minimum score to accept", 0, 100, 0, 5)
        top_n = st.slider("Alternatives per student", 1, 8, 3)
        st.markdown("##### Score weights")
        weights = {}
        for key, default in DEFAULT_WEIGHTS.items():
            if f"weight_{key}" not in st.session_state:
                st.session_state[f"weight_{key}"] = int(default)
            weights[key] = float(
                st.slider(
                    WEIGHT_LABELS.get(key, key),
                    0,
                    100,
                    int(st.session_state[f"weight_{key}"]),
                    5,
                    key=f"weight_{key}",
                    help=signal_explanation(key),
                )
            )
        raw_total = sum(weights.values())
        interest_total = weights.get("interest_overlap", 0) + weights.get("other_interest_overlap", 0)
        st.caption(f"Raw total: {raw_total:.0f}. Interest-based signals currently receive {interest_total:.0f} raw points before normalization.")

        custom_name = st.text_input("Save current weights as", value="", placeholder="Example: Fall 2026 interest-heavy")
        if st.button("Save preset", use_container_width=True):
            if custom_name.strip():
                save_scoring_preset(custom_name.strip(), weights)
                st.success(f"Saved preset: {custom_name.strip()}")
            else:
                st.warning("Give the preset a name before saving.")

    with st.sidebar.expander("Large data controls", expanded=False):
        st.caption("Use these if future registration files become large. Small pilots should score all pairs for maximum accuracy.")
        large_data_mode = st.toggle("Large data mode", value=False, help="Limits full structured scoring to the top candidate alumni per student.")
        candidate_limit = st.slider(
            "Candidate alumni scored per student",
            10,
            300,
            75,
            5,
            disabled=not large_data_mode,
            help="In large data mode, each student is fully scored against only this many top NLP candidate alumni.",
        )

    with st.sidebar.expander("Privacy + review note", expanded=False):
        st.write(
            "Uploaded files are processed in the running app session. This prototype does not save files to a database. "
            "Saved scoring presets are small JSON settings files, not registration data. The output is a recommendation layer, not an automatic final decision."
        )

    active_preset = st.session_state.get("active_preset_name", selected_preset)
    return {
        "one_to_one": mode_label.startswith("One-to-one"),
        "mode_label": mode_label,
        "method": "sentence-transformers" if nlp_label.startswith("More") else "tfidf",
        "method_label": nlp_label,
        "minimum_score": float(minimum_score),
        "top_n": int(top_n),
        "weights": weights,
        "active_preset_name": active_preset,
        "large_data_mode": bool(large_data_mode),
        "candidate_limit_per_student": int(candidate_limit) if large_data_mode else None,
    }


def column_mapping_editor(title: str, df: pd.DataFrame, aliases: Dict[str, list], inferred: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    options = [MISSING] + list(df.columns)
    mapped: Dict[str, Optional[str]] = {}
    st.markdown(f"##### {title}")
    field_help = {
        "first_name": "Used to display names in the final match table.",
        "last_name": "Used to display names in the final match table.",
        "major": "Used for major alignment scoring.",
        "class_standing": "Used for class/year fit scoring.",
        "areas_of_interest": "Used for NLP and interest overlap.",
        "most_useful": "Used for NLP profile similarity.",
        "specialties": "Used for NLP and direct interest overlap.",
        "assist": "Used to check whether the alum is interested in mentoring.",
        "mentor_capacity": "Used only in capacity mode.",
        "mentor_class": "Used for class/year fit scoring.",
        "mentor_major": "Used for major alignment scoring.",
    }
    fields = list(aliases.keys())
    c1, c2 = st.columns(2)
    for idx, field in enumerate(fields):
        current = inferred.get(field) or MISSING
        select_idx = options.index(current) if current in options else 0
        container = c1 if idx % 2 == 0 else c2
        with container:
            value = st.selectbox(
                field.replace("_", " ").title(),
                options=options,
                index=select_idx,
                key=f"map_{title}_{field}",
                help=field_help.get(field, "Optional field used if available."),
            )
            mapped[field] = None if value == MISSING else value
    return mapped


def show_mapping_summary(mapping: Dict[str, Optional[str]], label: str) -> None:
    critical = ["first_name", "last_name", "major", "areas_of_interest", "most_useful"] if label == "Students" else ["first_name", "last_name", "job_title", "specialties", "assist", "mentor_capacity", "mentor_class", "mentor_major"]
    mapped = sum(1 for field in critical if mapping.get(field))
    total = len(critical)
    status_class = "badge-green" if mapped == total else "badge-amber"
    st.markdown(f"<span class='badge {status_class}'>{label}: {mapped}/{total} core fields mapped</span>", unsafe_allow_html=True)


def data_quality_panel(student_df: pd.DataFrame, alumni_df: pd.DataFrame, student_map: Dict[str, Optional[str]], alumni_map: Dict[str, Optional[str]]) -> pd.DataFrame:
    student_quality = summarize_data_quality(student_df, student_map, "Student")
    alumni_quality = summarize_data_quality(alumni_df, alumni_map, "Alumni")
    data_quality = pd.concat([student_quality, alumni_quality], ignore_index=True)
    st.dataframe(data_quality, use_container_width=True, height=320)
    return data_quality


def score_color_class(score: float) -> str:
    if score >= 75:
        return "badge-green"
    if score >= 55:
        return "badge-amber"
    return "badge-red"


def render_match_card(row: pd.Series, rank: int) -> None:
    score = float(row.get("Match Score", 0))
    badge_class = score_color_class(score)
    with st.container(border=True):
        top_cols = st.columns([1.4, 1.4, .55])
        with top_cols[0]:
            st.markdown(f"<div class='match-title'>{rank}. {row.get('Student', '')}</div>", unsafe_allow_html=True)
            st.caption(f"{row.get('Student Major', '')} · {row.get('Student Class', '')}")
        with top_cols[1]:
            st.markdown(f"<div class='match-title'>→ {row.get('Alum', '')}</div>", unsafe_allow_html=True)
            employer = row.get("Alum Employer", "")
            role = row.get("Alum Role", "")
            st.caption(" · ".join([x for x in [role, employer] if x]))
        with top_cols[2]:
            st.markdown(f"<span class='score-bubble'>{score:.1f}</span>", unsafe_allow_html=True)
            st.markdown(f"<span class='badge {badge_class}'>{row.get('Confidence Band', '')}</span>", unsafe_allow_html=True)

        st.markdown(f"**Why this match works:** {row.get('Why This Match Works', '')}")
        if row.get("Scoring Transparency", ""):
            st.caption(row.get("Scoring Transparency", ""))
        if row.get("Concerns", ""):
            st.markdown(f"<span class='badge badge-amber'>Review: {row.get('Concerns', '')}</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='badge badge-green'>No major concerns flagged</span>", unsafe_allow_html=True)

        st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
        breakdown_cols = st.columns(6)
        breakdown = [
            ("NLP", row.get("Semantic Score", 0)),
            ("Primary interests", row.get("Interest Score", 0)),
            ("Other interests", row.get("Other Interest Score", 0)),
            ("Major", row.get("Major Score", 0)),
            ("Class", row.get("Class Score", 0)),
            ("Readiness", row.get("Mentor Readiness", 0)),
        ]
        for col, (label, value) in zip(breakdown_cols, breakdown):
            with col:
                try:
                    val = float(value)
                except Exception:
                    val = 0.0
                st.caption(label)
                st.progress(max(0, min(100, val)) / 100, text=f"{val:.1f}")


def render_transparency_tab(result: Dict, settings: Dict, data_quality: pd.DataFrame | None) -> None:
    diagnostics = result.get("diagnostics", {}) if result else {}
    st.markdown("<div class='section-title'>How the model works</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='section-subtitle'>The tool uses AI/NLP to support matching, then shows the exact signals behind every recommendation. It does not make final decisions by itself.</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div class='model-card'><b>1. Read Excel forms</b><br><span class='small-muted'>The app loads student and alumni registration sheets and auto-detects core fields like interests, major, role, and mentor capacity.</span></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div class='model-card'><b>2. Score every possible pair</b><br><span class='small-muted'>Each student is compared with each alum using NLP similarity, direct interest overlap, major fit, class/year fit, and mentor readiness.</span></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div class='model-card'><b>3. Optimize assignments</b><br><span class='small-muted'>The app chooses the best overall set of matches while respecting either one-to-one mode or alumni capacity from Mentor #.</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Score formula")
    weights = diagnostics.get("weights_display") or {k: v for k, v in DEFAULT_WEIGHTS.items()}
    formula_rows = []
    for key, value in weights.items():
        formula_rows.append({"Signal": WEIGHT_LABELS.get(key, key), "Current Weight %": value, "Plain-English meaning": signal_explanation(key)})
    st.dataframe(pd.DataFrame(formula_rows), use_container_width=True, hide_index=True)

    if diagnostics:
        st.markdown("### Model card")
        model_card = build_model_card(diagnostics)
        st.dataframe(model_card, use_container_width=True, hide_index=True)

    with st.expander("What NLP means here", expanded=True):
        st.markdown(
            """
            **TF-IDF offline NLP** compares important words and short phrases in the student and alumni profiles. It is reliable for a demo because it runs without downloads, APIs, or internet access.

            **Sentence Transformers semantic AI** compares meaning using vector embeddings. It can catch more nuanced relationships, but it may take longer to install and run in Colab.

            The final score is not only NLP. The app also uses structured matching rules for major, class standing, alumni mentoring interest, and mentor capacity.
            """
        )

    if data_quality is not None:
        st.markdown("### Data quality check")
        st.caption("This shows whether the mapped fields have enough values to support matching.")
        st.dataframe(data_quality, use_container_width=True, height=320)


def signal_explanation(key: str) -> str:
    return {
        "semantic_similarity": "Do the written student goals/interests sound similar to the alum's role, background, and specialties?",
        "interest_overlap": "Do the main listed interest areas directly overlap between the student and alum?",
        "other_interest_overlap": "Do the student's Other Interests align with alumni Other Specialties, specialties, or preferred areas?",
        "major_alignment": "Does the student's major fit the alum's preferred mentoring major?",
        "class_fit": "Does the student's class standing fit the alum's preferred student class/year?",
        "mentor_readiness": "Did the alum explicitly volunteer for undergraduate mentoring?",
    }.get(key, "Additional matching signal.")


def main() -> None:
    settings = sidebar_settings()
    render_page_header()

    tab_upload, tab_results, tab_review, tab_explain, tab_diagnostics = st.tabs(
        ["① Upload + Setup", "② Match Results", "③ Review + Export", "④ Transparency", "⑤ Diagnostics"]
    )

    with tab_upload:
        st.markdown("<div class='section-title'>Upload registration spreadsheets</div>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-subtitle'>Use the sample files for a demo, or turn this off and upload new student/alumni Excel forms.</p>",
            unsafe_allow_html=True,
        )
        use_sample = st.toggle("Use included June 15 sample files", value=True)
        if use_sample:
            student_df = read_excel_any(STUDENT_SAMPLE, "student sample")
            alumni_df = read_excel_any(ALUMNI_SAMPLE, "alumni sample")
            st.success("Sample registration files loaded.")
        else:
            upload_cols = st.columns(2)
            with upload_cols[0]:
                student_file = st.file_uploader("Student registration Excel", type=["xlsx", "xls"], key="student_upload")
            with upload_cols[1]:
                alumni_file = st.file_uploader("Alumni registration Excel", type=["xlsx", "xls"], key="alumni_upload")
            student_df = read_excel_any(student_file, "student file") if student_file else pd.DataFrame()
            alumni_df = read_excel_any(alumni_file, "alumni file") if alumni_file else pd.DataFrame()

        if student_df.empty or alumni_df.empty:
            st.info("Upload both files, or keep sample mode turned on.")
            return

        inferred_student = auto_map_columns(student_df.columns, STUDENT_ALIASES)
        inferred_alumni = auto_map_columns(alumni_df.columns, ALUMNI_ALIASES)
        st.session_state["latest_student_df"] = student_df
        st.session_state["latest_alumni_df"] = alumni_df

        possible_pairs = len(student_df) * len(alumni_df)
        scored_mode_hint = (
            f"top {settings['candidate_limit_per_student']}/student"
            if settings.get("candidate_limit_per_student")
            else "all pairs"
        )
        render_metric_cards(
            {
                "Students": (len(student_df), "rows loaded"),
                "Alumni": (len(alumni_df), "rows loaded"),
                "Possible Pairs": (f"{possible_pairs:,}", scored_mode_hint),
                "Preset": (settings.get("active_preset_name", "Custom"), "active scoring model"),
            }
        )
        if possible_pairs > 250000 and not settings.get("large_data_mode"):
            st.warning(
                "This is a large run. For better responsiveness, turn on Large data mode in the sidebar or expect the all-pairs audit table/export to take longer."
            )
        elif possible_pairs > 1000000 and settings.get("candidate_limit_per_student"):
            st.info(
                "Large data mode is on. The app will score the strongest candidate alumni for each student instead of every possible pair, which is faster but less exhaustive."
            )

        st.markdown("### Auto-mapping summary")
        st.caption("The app detected your current form fields. Most users can leave this alone.")
        map_col_a, map_col_b = st.columns(2)
        with map_col_a:
            show_mapping_summary(inferred_student, "Students")
        with map_col_b:
            show_mapping_summary(inferred_alumni, "Alumni")

        with st.expander("Preview uploaded data", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### Students")
                st.dataframe(student_df.head(10), use_container_width=True, height=250)
            with c2:
                st.markdown("##### Alumni")
                st.dataframe(alumni_df.head(10), use_container_width=True, height=250)

        with st.expander("Advanced: review/change column mapping", expanded=False):
            st.caption("Only adjust this if a future form has different column names or something looks wrong.")
            c1, c2 = st.columns(2)
            with c1:
                student_map = column_mapping_editor("Students", student_df, STUDENT_ALIASES, inferred_student)
            with c2:
                alumni_map = column_mapping_editor("Alumni", alumni_df, ALUMNI_ALIASES, inferred_alumni)
        # If the expander is not touched, defaults still work because widgets are rendered and state is available.

        required_student = ["first_name", "last_name", "major", "areas_of_interest", "most_useful"]
        required_alumni = ["first_name", "last_name", "job_title", "specialties", "assist", "mentor_class", "mentor_major"]
        missing_required = [f"Student: {f}" for f in required_student if not student_map.get(f)] + [
            f"Alumni: {f}" for f in required_alumni if not alumni_map.get(f)
        ]
        if missing_required:
            st.warning("Important mapped fields missing: " + ", ".join(missing_required))
        else:
            st.markdown("<span class='badge badge-green'>Ready to match</span>", unsafe_allow_html=True)

        st.markdown("<div class='soft-card'><b>Recommended demo setting:</b> Capacity mode + TF-IDF. This creates 5 matches from the sample data because alumni can mentor more than one student when Mentor # allows it.</div>", unsafe_allow_html=True)

        generate = st.button("Generate AI-assisted matches", type="primary", use_container_width=True)
        if generate:
            with st.spinner("Reading profiles, scoring pair fit, and optimizing assignments..."):
                try:
                    result = run_matching(
                        student_df,
                        alumni_df,
                        student_map,
                        alumni_map,
                        weights=settings["weights"],
                        method=settings["method"],
                        one_to_one=settings["one_to_one"],
                        minimum_score=settings["minimum_score"],
                        top_n_alternatives=settings["top_n"],
                        candidate_limit_per_student=settings.get("candidate_limit_per_student"),
                    )
                    data_quality = pd.concat(
                        [
                            summarize_data_quality(student_df, student_map, "Student"),
                            summarize_data_quality(alumni_df, alumni_map, "Alumni"),
                        ],
                        ignore_index=True,
                    )
                    result["student_map"] = student_map
                    result["alumni_map"] = alumni_map
                    result["student_df"] = student_df
                    result["alumni_df"] = alumni_df
                    result["settings"] = settings
                    result["data_quality"] = data_quality
                    st.session_state["match_result"] = result
                    st.success("Matches generated. Open the Match Results tab.")
                except Exception as exc:
                    st.exception(exc)
                    st.error("The app hit an error while matching. Check column mappings and the Diagnostics tab.")

    result = st.session_state.get("match_result")

    with tab_results:
        if not result:
            st.info("Generate matches from the Upload + Setup tab first.")
        else:
            matches = result["matches"]
            alternatives = result["alternatives"]
            diagnostics = result["diagnostics"]
            for warning in diagnostics.get("warnings", []):
                st.warning(warning)

            avg_score = "—" if matches.empty else f"{matches['Match Score'].mean():.1f}"
            render_metric_cards(
                {
                    "Matches": (len(matches), "recommended"),
                    "Avg Score": (avg_score, "across final matches"),
                    "Unmatched": (diagnostics.get("unmatched_count", 0), "students"),
                    "Assignment": ("Capacity" if not diagnostics.get("one_to_one") else "One-to-one", f"{diagnostics.get('slots_total', 0)} slots"),
                }
            )

            st.markdown("<div class='section-title'>Recommended matches</div>", unsafe_allow_html=True)
            if matches.empty:
                st.warning("No matches met the current settings. Lower the minimum score or switch to capacity mode.")
            else:
                for rank, (_, row) in enumerate(matches.sort_values("Match Score", ascending=False).iterrows(), start=1):
                    render_match_card(row, rank)

                with st.expander("Detailed match table", expanded=True):
                    display_cols = [
                        "Student", "Alum", "Alum Employer", "Alum Role", "Student Major", "Student Class", "Match Score",
                        "Confidence Band", "Review Priority", "Why This Match Works", "Scoring Transparency", "Score Breakdown", "Concerns",
                    ]
                    st.dataframe(matches[[c for c in display_cols if c in matches.columns]], use_container_width=True, height=380)

                with st.expander("Alternative options for each student", expanded=False):
                    if alternatives.empty:
                        st.caption("No alternatives available.")
                    else:
                        alt_cols = ["Alternative Rank", "Student", "Alum", "Match Score", "Confidence Band", "Why This Match Works", "Scoring Transparency", "Concerns"]
                        st.dataframe(alternatives[[c for c in alt_cols if c in alternatives.columns]], use_container_width=True, height=360)

    with tab_review:
        if not result:
            st.info("Generate matches first, then return here to review and export.")
        else:
            st.markdown("<div class='section-title'>Human review layer</div>", unsafe_allow_html=True)
            st.markdown(
                "<p class='section-subtitle'>Use this table to mark final decisions or leave notes before exporting. The AI recommendation should be reviewed before sending any match emails.</p>",
                unsafe_allow_html=True,
            )
            matches = result["matches"].copy()
            if matches.empty:
                st.warning("No matches to review.")
            else:
                review_cols = [
                    "Student", "Alum", "Match Score", "Confidence Band", "Review Priority", "Final Decision", "Reviewer Notes", "Why This Match Works", "Concerns"
                ]
                review_df = matches[[c for c in review_cols if c in matches.columns]].copy()
                edited = st.data_editor(
                    review_df,
                    use_container_width=True,
                    height=420,
                    num_rows="fixed",
                    disabled=[c for c in review_df.columns if c not in ["Final Decision", "Reviewer Notes"]],
                )
                export_matches = matches.copy()
                for col in ["Final Decision", "Reviewer Notes"]:
                    if col in edited.columns:
                        export_matches[col] = edited[col].values

                data_quality = result.get("data_quality")
                excel_bytes = build_export_workbook(
                    export_matches,
                    result["alternatives"],
                    result["pair_scores"],
                    result["unmatched"],
                    result["diagnostics"],
                    settings=result.get("settings", {}),
                    data_quality=data_quality,
                )
                st.download_button(
                    "Download staff-ready Excel workbook",
                    data=excel_bytes,
                    file_name="IST_MatchHub_recommended_matches.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )
                st.caption("Export includes recommended matches, alternatives, all pair scores, unmatched students, model transparency, data quality, and settings.")

    with tab_explain:
        if not result:
            st.info("Generate matches first to see the live model transparency report. The explanation below describes the process that will be used.")
            fake_result = {"diagnostics": {"weights_display": DEFAULT_WEIGHTS, "method_used": settings["method"], "model_summary": {}}}
            render_transparency_tab(fake_result, settings, None)
        else:
            render_transparency_tab(result, settings, result.get("data_quality"))

    with tab_diagnostics:
        st.markdown("<div class='section-title'>Diagnostics + troubleshooting</div>", unsafe_allow_html=True)
        if not result:
            st.info("Generate matches first to populate diagnostics.")
        else:
            diagnostics = result["diagnostics"]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Run details")
                diag_rows = []
                for key, value in diagnostics.items():
                    if key not in ["weights_normalized", "model_summary", "capacity_by_alum"]:
                        diag_rows.append({"Field": key, "Value": str(value)})
                st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)
            with c2:
                st.markdown("### Data quality")
                data_quality = result.get("data_quality")
                if data_quality is not None:
                    st.dataframe(data_quality, use_container_width=True, height=330)

            with st.expander("All pair scores / audit view", expanded=False):
                pair_cols = [
                    "Student", "Alum", "Match Score", "Semantic Score", "Interest Score", "Major Score", "Class Score",
                    "Mentor Readiness", "NLP Contribution", "Interest Contribution", "Major Contribution", "Class Contribution",
                    "Readiness Contribution", "Confidence Band", "Review Priority", "Why This Match Works", "Concerns",
                ]
                st.dataframe(result["pair_scores"][[c for c in pair_cols if c in result["pair_scores"].columns]], use_container_width=True, height=420)

        with st.expander("Colab tunnel troubleshooting", expanded=False):
            st.markdown(
                """
                If widgets fail to load with a message like `Failed to fetch dynamically imported module`, the issue is usually the temporary tunnel, not the app logic.

                Recommended fix:
                1. Stop the old Colab cell.
                2. Relaunch with the Cloudflare Tunnel cell.
                3. Open the new `trycloudflare.com` link in an incognito/private window.
                4. Do not reuse the old `loca.lt` tab.
                """
            )


if __name__ == "__main__":
    main()
