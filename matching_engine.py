"""Core matching engine for IST MatchHub.

Design goals
------------
1. Keep the matching logic separate from Streamlit so it can be reused later.
2. Make every score auditable: each final score is broken into components.
3. Use AI/NLP as decision support, not as an automatic final decision.

The default NLP method is TF-IDF because it runs offline in Colab without API keys.
An optional Sentence Transformers mode is included for stronger semantic matching.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple
import math
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MISSING = "-- Missing / Not Used --"

STUDENT_ALIASES: Dict[str, List[str]] = {
    "first_name": ["First Name", "Student First Name", "Preferred First Name", "Given Name"],
    "last_name": ["Last Name", "Student Last Name", "Family Name", "Surname"],
    "email": ["Email", "Student Email", "Email Address", "PSU Email"],
    "major": ["College of IST Major", "Major", "Program", "Academic Program", "Student Major"],
    "class_standing": ["Class Standing", "Year", "Student Year", "Academic Standing", "Class Year"],
    "areas_of_interest": ["Areas of Interest", "Interests", "Career Interests", "Professional Interests"],
    "other_interests": ["Other Interests", "Additional Interests", "Other Career Interests"],
    "most_useful": ["Most Useful", "What would be most useful", "Mentorship Goals", "Goals", "What do you want from a mentor?"],
    "identity_preference_flag": ["Identity", "Identity Preference", "Preference Flag"],
    "identity_preference": ["Preference", "Identity Preference Details", "Preferences", "Mentor Preference"],
}

ALUMNI_ALIASES: Dict[str, List[str]] = {
    "first_name": ["First Name", "Alumni First Name", "Preferred First Name", "Given Name"],
    "last_name": ["Last Name", "Alumni Last Name", "Family Name", "Surname"],
    "email": ["Email", "Alumni Email", "Email Address"],
    "job_title": ["Job Title", "Title", "Current Title", "Role", "Position"],
    "job_description": ["Job Description", "Role Description", "Position Description", "Work Description"],
    "employer": ["Employer", "Company", "Organization", "Current Employer"],
    "employer_description": ["Employer Description", "Company Description", "Organization Description"],
    "summary_work": ["Summary Work", "Work Summary", "Career Summary", "Professional Background"],
    "degree": ["Degree", "Highest Degree", "Penn State Degree"],
    "grad_year": ["Grad Year", "Graduation Year", "Class Year"],
    "prepared": ["Prepared", "How Penn State Prepared You", "Skills Prepared", "Preparation"],
    "specialties": ["Specialties", "Areas of Expertise", "Mentorship Specialties", "Career Areas"],
    "other_specialties": ["Other Specialties", "Additional Specialties", "Other Areas"],
    "assist": ["Assist", "How would you like to assist", "Engagement Interests", "Volunteer Interests"],
    "mentor_capacity": ["Mentor #", "Mentor Number", "Mentor Capacity", "Number of Mentees"],
    "mentor_class": ["Mentor Class", "Preferred Student Class", "Student Class Preference"],
    "mentor_major": ["Mentor Major", "Preferred Student Major", "Major Preference"],
    "inspiration": ["Inspiration", "Why Mentor", "Motivation", "Reason for Mentoring"],
}

# These are raw percentages shown to staff. They are normalized before scoring.
# v5 intentionally gives interests more influence than major because staff feedback
# emphasized that shared interests should drive mentoring fit more than major alone.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "semantic_similarity": 25.0,
    "interest_overlap": 30.0,
    "other_interest_overlap": 15.0,
    "major_alignment": 10.0,
    "class_fit": 10.0,
    "mentor_readiness": 10.0,
}

WEIGHT_LABELS = {
    "semantic_similarity": "NLP profile similarity",
    "interest_overlap": "Primary interests match",
    "other_interest_overlap": "Other interests / specialty match",
    "major_alignment": "Major alignment",
    "class_fit": "Class/year fit",
    "mentor_readiness": "Mentor readiness",
}


def normalize_col(value: Any) -> str:
    """Normalize a column/header string for fuzzy comparison."""
    text = "" if value is None else str(value)
    return re.sub(r"[^a-z0-9]+", "", text.lower()).strip()


def normalize_text(value: Any) -> str:
    """Convert spreadsheet values to clean text."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).replace("\r", "\n")
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def safe_get(row: pd.Series, col: Optional[str], default: str = "") -> str:
    if not col or col == MISSING or col not in row.index:
        return default
    return normalize_text(row.get(col, default))


def display_name(row: pd.Series, mapping: Dict[str, Optional[str]]) -> str:
    first = safe_get(row, mapping.get("first_name"))
    last = safe_get(row, mapping.get("last_name"))
    name = f"{first} {last}".strip()
    return name if name else "Unnamed"


def auto_map_columns(columns: Iterable[str], aliases: Dict[str, List[str]]) -> Dict[str, Optional[str]]:
    """Best-effort mapping from real spreadsheet columns to expected fields."""
    columns = list(columns)
    norm_to_col = {normalize_col(c): c for c in columns}
    mapping: Dict[str, Optional[str]] = {}
    for field, candidates in aliases.items():
        found = None

        # 1) Exact normalized alias match.
        for candidate in candidates:
            if normalize_col(candidate) in norm_to_col:
                found = norm_to_col[normalize_col(candidate)]
                break

        # 2) Contains match either direction.
        if found is None:
            for col in columns:
                ncol = normalize_col(col)
                for candidate in candidates:
                    ncan = normalize_col(candidate)
                    if ncan and (ncan in ncol or ncol in ncan):
                        found = col
                        break
                if found:
                    break

        # 3) Fuzzy fallback.
        if found is None and columns:
            best_col, best_score = None, 0.0
            for col in columns:
                ncol = normalize_col(col)
                for candidate in candidates:
                    score = SequenceMatcher(None, ncol, normalize_col(candidate)).ratio()
                    if score > best_score:
                        best_col, best_score = col, score
            if best_score >= 0.72:
                found = best_col

        mapping[field] = found
    return mapping


def split_tags(value: Any) -> List[str]:
    """Split form checklist answers into individual tags without over-splitting slashes."""
    text = normalize_text(value)
    if not text:
        return []
    pieces = re.split(r"\n+|;|\|", text)
    cleaned: List[str] = []
    seen = set()
    for piece in pieces:
        piece = re.sub(r"\s+", " ", piece).strip(" -•,.")
        if not piece:
            continue
        key = normalize_col(piece)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(piece)
    return cleaned


def tokenize(value: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", value.lower()) if len(t) > 2}


def tag_similarity(a: str, b: str) -> float:
    """Return 0-1 similarity between two checklist tags."""
    na, nb = normalize_col(a), normalize_col(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = tokenize(a), tokenize(b)
    jaccard = len(ta & tb) / max(len(ta | tb), 1)
    seq = SequenceMatcher(None, na, nb).ratio()
    contains = 0.82 if (na in nb or nb in na) else 0.0
    return max(jaccard, seq * 0.82, contains)


def overlap_score(student_tags: List[str], alumni_tags: List[str]) -> Tuple[float, List[str]]:
    """Score how well student tags match alumni tags and return shared signals."""
    if not student_tags or not alumni_tags:
        return 0.0, []
    best_scores: List[float] = []
    shared: List[str] = []
    for stag in student_tags:
        matches = [(atag, tag_similarity(stag, atag)) for atag in alumni_tags]
        best_tag, best = max(matches, key=lambda x: x[1])
        best_scores.append(best)
        if best >= 0.65:
            shared.append(stag if tag_similarity(stag, best_tag) >= 0.92 else f"{stag} ↔ {best_tag}")
    return float(np.mean(best_scores)), shared[:8]


def build_student_profile(row: pd.Series, mapping: Dict[str, Optional[str]]) -> str:
    """Create the student text passed into NLP similarity."""
    fields = [
        ("Major", safe_get(row, mapping.get("major"))),
        ("Class", safe_get(row, mapping.get("class_standing"))),
        ("Areas of Interest", safe_get(row, mapping.get("areas_of_interest"))),
        ("Other Interests", safe_get(row, mapping.get("other_interests"))),
        ("Mentorship Goals", safe_get(row, mapping.get("most_useful"))),
        ("Mentor Preference", safe_get(row, mapping.get("identity_preference"))),
    ]
    return " | ".join(f"{k}: {v}" for k, v in fields if v)


def build_alumni_profile(row: pd.Series, mapping: Dict[str, Optional[str]]) -> str:
    """Create the alumni text passed into NLP similarity."""
    fields = [
        ("Job Title", safe_get(row, mapping.get("job_title"))),
        ("Employer", safe_get(row, mapping.get("employer"))),
        ("Job Description", safe_get(row, mapping.get("job_description"))),
        ("Employer Description", safe_get(row, mapping.get("employer_description"))),
        ("Career Summary", safe_get(row, mapping.get("summary_work"))),
        ("Specialties", safe_get(row, mapping.get("specialties"))),
        ("Other Specialties", safe_get(row, mapping.get("other_specialties"))),
        ("Preferred Mentor Major", safe_get(row, mapping.get("mentor_major"))),
        ("Why Mentor", safe_get(row, mapping.get("inspiration"))),
        ("How Penn State Prepared Them", safe_get(row, mapping.get("prepared"))),
    ]
    return " | ".join(f"{k}: {v}" for k, v in fields if v)


def compute_text_similarity(
    student_texts: List[str],
    alumni_texts: List[str],
    method: str = "tfidf",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Tuple[np.ndarray, str, List[str]]:
    """Compute semantic/NLP similarity matrix.

    TF-IDF mode is offline and deterministic. It compares weighted word/phrase overlap.
    Sentence Transformers mode embeds text into semantic vectors and compares vectors.
    """
    warnings: List[str] = []
    method = (method or "tfidf").lower()
    if not student_texts or not alumni_texts:
        return np.zeros((len(student_texts), len(alumni_texts))), "none", ["No student/alumni text was available to compare."]

    if method.startswith("sentence"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(model_name)
            all_texts = student_texts + alumni_texts
            emb = model.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)
            emb = np.asarray(emb, dtype=float)
            sim = emb[: len(student_texts)] @ emb[len(student_texts) :].T
            return np.clip(sim, 0, 1), "sentence-transformers", warnings
        except Exception as exc:  # pragma: no cover - optional dependency path
            warnings.append(
                "Sentence Transformers was selected but could not load, so the app fell back to TF-IDF. "
                f"Details: {type(exc).__name__}: {exc}"
            )

    all_texts = [t if normalize_text(t) else "empty profile" for t in (student_texts + alumni_texts)]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_features=6000)
    vectors = vectorizer.fit_transform(all_texts)
    sim = cosine_similarity(vectors[: len(student_texts)], vectors[len(student_texts) :])
    return np.clip(sim, 0, 1), "tfidf", warnings


def class_fit(student_class: str, mentor_class: str) -> float:
    s = normalize_col(student_class)
    m = normalize_col(mentor_class)
    if not s or not m:
        return 0.60
    if "nopreference" in m:
        return 1.0
    mentor_classes = [normalize_col(x) for x in split_tags(mentor_class)]
    if s in mentor_classes:
        return 1.0
    variants = {
        "firstyear": {"firstyear", "freshman", "first"},
        "sophomore": {"sophomore"},
        "junior": {"junior"},
        "senior": {"senior"},
    }
    for _, values in variants.items():
        if s in values and any(v in mentor_classes or v in m for v in values):
            return 1.0
    return 0.25


def major_fit(student_major: str, mentor_major: str) -> float:
    s = normalize_col(student_major)
    m = normalize_col(mentor_major)
    if not s or not m:
        return 0.60
    if "nopreference" in m or "all" == m:
        return 1.0
    mentor_majors = [normalize_col(x) for x in split_tags(mentor_major)]
    if s in mentor_majors:
        return 1.0
    if any(s in mm or mm in s for mm in mentor_majors):
        return 0.88
    seq_best = max([SequenceMatcher(None, s, mm).ratio() for mm in mentor_majors] or [0])
    if seq_best >= 0.78:
        return 0.78
    # IST-adjacent default: not a perfect fit, but not zero because many IST paths overlap.
    return 0.35


def mentor_readiness(assist_text: str) -> float:
    text = normalize_text(assist_text).lower()
    if not text:
        return 0.45
    if "all the above" in text:
        return 1.0
    if "undergraduate student mentor" in text or "student mentor" in text:
        return 1.0
    if "mentor" in text:
        return 0.85
    if "speak" in text or "career" in text or "student" in text:
        return 0.65
    return 0.35


def parse_capacity(value: Any, default: int = 1, cap_more_than_two_as: int = 3) -> int:
    text = normalize_text(value).lower()
    if not text:
        return default
    if "more" in text and "2" in text:
        return cap_more_than_two_as
    nums = re.findall(r"\d+", text)
    if nums:
        return max(1, min(10, int(nums[0])))
    if "one" in text:
        return 1
    if "two" in text:
        return 2
    return default


def normalize_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0:
        weights = DEFAULT_WEIGHTS.copy()
        total = sum(weights.values())
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


def confidence_band(score: float, concerns: List[str]) -> str:
    if concerns and score < 75:
        return "Needs review"
    if score >= 75:
        return "Strong"
    if score >= 55:
        return "Moderate"
    return "Needs review"


def review_priority(score: float, concerns: List[str]) -> str:
    if any("identity" in c for c in concerns):
        return "High - sensitive preference"
    if score < 55:
        return "High - low score"
    if concerns:
        return "Medium - check concerns"
    return "Low"


def readable_breakdown(row: Dict[str, Any]) -> str:
    return (
        f"NLP {row['Semantic Score']} | Primary interests {row['Interest Score']} | "
        f"Other interests {row.get('Other Interest Score', 0)} | Major {row['Major Score']} | "
        f"Class {row['Class Score']} | Readiness {row['Mentor Readiness']}"
    )


def build_plain_explanation(
    shared: List[str],
    semantic: float,
    major: float,
    class_score: float,
    readiness: float,
    concerns: List[str],
) -> str:
    parts: List[str] = []
    if shared:
        parts.append("They share relevant interests such as " + ", ".join(shared[:3]) + ".")
    if major >= 0.90:
        parts.append("The alum's preferred mentoring major directly fits the student's major.")
    elif major >= 0.75:
        parts.append("The alum's preferred mentoring area is closely related to the student's major.")
    if class_score >= 0.90:
        parts.append("The student's class standing fits the alum's stated preference.")
    if semantic >= 0.45:
        parts.append("The written profile text is meaningfully similar based on the selected NLP method.")
    if readiness >= 0.90:
        parts.append("The alum explicitly indicated interest in undergraduate mentoring.")
    if not parts:
        parts.append("This is the best available overall fit based on the current form responses.")
    if concerns:
        parts.append("Staff should review: " + "; ".join(concerns[:3]) + ".")
    return " ".join(parts)


def build_pair_records(
    students: pd.DataFrame,
    alumni: pd.DataFrame,
    student_map: Dict[str, Optional[str]],
    alumni_map: Dict[str, Optional[str]],
    method: str,
    weights: Optional[Dict[str, float]] = None,
    candidate_limit_per_student: Optional[int] = None,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    student_texts = [build_student_profile(row, student_map) for _, row in students.iterrows()]
    alumni_texts = [build_alumni_profile(row, alumni_map) for _, row in alumni.iterrows()]
    semantic_sim, method_used, warnings = compute_text_similarity(student_texts, alumni_texts, method=method)
    w = normalize_weights(weights)

    rows: List[Dict[str, Any]] = []
    score_matrix = np.full((len(students), len(alumni)), -999.0, dtype=float)

    # For larger files, staff can limit full structured scoring to the top NLP candidates
    # per student. This keeps the app responsive while still preserving an auditable
    # candidate list. Leave blank/0 to score every possible pair.
    candidate_pairs: Optional[set[Tuple[int, int]]] = None
    if candidate_limit_per_student and candidate_limit_per_student > 0 and len(alumni) > candidate_limit_per_student:
        k = max(1, min(int(candidate_limit_per_student), len(alumni)))
        candidate_pairs = set()
        for i in range(len(students)):
            top_idx = np.argsort(-semantic_sim[i])[:k]
            for j in top_idx:
                candidate_pairs.add((int(i), int(j)))

    for s_idx, srow in students.iterrows():
        s_name = display_name(srow, student_map)
        s_major = safe_get(srow, student_map.get("major"))
        s_class = safe_get(srow, student_map.get("class_standing"))
        s_primary_tags = split_tags(safe_get(srow, student_map.get("areas_of_interest")))
        s_other_tags = split_tags(safe_get(srow, student_map.get("other_interests")))
        s_tags = s_primary_tags + s_other_tags

        for a_idx, arow in alumni.iterrows():
            if candidate_pairs is not None and (int(s_idx), int(a_idx)) not in candidate_pairs:
                continue
            a_name = display_name(arow, alumni_map)
            a_primary_tags = split_tags(safe_get(arow, alumni_map.get("specialties")))
            a_other_tags = split_tags(safe_get(arow, alumni_map.get("other_specialties")))
            a_major_tags = split_tags(safe_get(arow, alumni_map.get("mentor_major")))
            a_tags = a_primary_tags + a_other_tags + a_major_tags
            primary_interest, shared_primary = overlap_score(s_primary_tags, a_tags)
            if s_other_tags or a_other_tags:
                other_interest, shared_other = overlap_score(s_other_tags or s_primary_tags, a_other_tags + a_primary_tags + a_major_tags)
            else:
                other_interest, shared_other = 0.60, []
            shared = (shared_primary + shared_other)[:8]
            major = major_fit(s_major, safe_get(arow, alumni_map.get("mentor_major")))
            class_score = class_fit(s_class, safe_get(arow, alumni_map.get("mentor_class")))
            readiness = mentor_readiness(safe_get(arow, alumni_map.get("assist")))
            semantic = float(semantic_sim[int(s_idx), int(a_idx)])

            components = {
                "semantic_similarity": w["semantic_similarity"] * semantic,
                "interest_overlap": w["interest_overlap"] * primary_interest,
                "other_interest_overlap": w["other_interest_overlap"] * other_interest,
                "major_alignment": w["major_alignment"] * major,
                "class_fit": w["class_fit"] * class_score,
                "mentor_readiness": w["mentor_readiness"] * readiness,
            }
            final = sum(components.values())
            score_matrix[int(s_idx), int(a_idx)] = final

            concerns: List[str] = []
            if major < 0.50:
                concerns.append("major preference is not a direct fit")
            if class_score < 0.50:
                concerns.append("class standing may not match alumni preference")
            if readiness < 0.75:
                concerns.append("alumni did not explicitly select undergraduate mentoring")
            if safe_get(srow, student_map.get("identity_preference_flag")).lower().startswith("yes"):
                concerns.append("student identity preference needs human review")

            record: Dict[str, Any] = {
                "student_index": int(s_idx),
                "alumni_index": int(a_idx),
                "Student": s_name,
                "Alum": a_name,
                "Alum Employer": safe_get(arow, alumni_map.get("employer")),
                "Alum Role": safe_get(arow, alumni_map.get("job_title")),
                "Student Major": s_major,
                "Student Class": s_class,
                "Alumni Capacity Raw": safe_get(arow, alumni_map.get("mentor_capacity")),
                "Match Score": round(final * 100, 1),
                "Semantic Score": round(semantic * 100, 1),
                "Interest Score": round(primary_interest * 100, 1),
                "Other Interest Score": round(other_interest * 100, 1),
                "Major Score": round(major * 100, 1),
                "Class Score": round(class_score * 100, 1),
                "Mentor Readiness": round(readiness * 100, 1),
                "NLP Contribution": round(components["semantic_similarity"] * 100, 1),
                "Interest Contribution": round(components["interest_overlap"] * 100, 1),
                "Other Interest Contribution": round(components["other_interest_overlap"] * 100, 1),
                "Major Contribution": round(components["major_alignment"] * 100, 1),
                "Class Contribution": round(components["class_fit"] * 100, 1),
                "Readiness Contribution": round(components["mentor_readiness"] * 100, 1),
                "Shared Signals": "; ".join(shared[:8]),
                "Concerns": "; ".join(concerns),
                "Student Profile Used": student_texts[int(s_idx)],
                "Alumni Profile Used": alumni_texts[int(a_idx)],
                "Model Inputs Used": "student major/class/interests/goals + alumni role/employer/background/specialties/mentor preferences",
            }
            record["Score Breakdown"] = readable_breakdown(record)
            record["Confidence Band"] = confidence_band(record["Match Score"], concerns)
            record["Review Priority"] = review_priority(record["Match Score"], concerns)
            record["Why This Match Works"] = build_plain_explanation(shared, semantic, major, class_score, readiness, concerns)
            record["Scoring Transparency"] = (
                f"Final score is a weighted blend using the active preset: "
                f"NLP={round(w['semantic_similarity']*100,1)}%, primary interests={round(w['interest_overlap']*100,1)}%, "
                f"other interests={round(w['other_interest_overlap']*100,1)}%, major={round(w['major_alignment']*100,1)}%, "
                f"class={round(w['class_fit']*100,1)}%, readiness={round(w['mentor_readiness']*100,1)}%."
            )
            rows.append(record)

    diagnostics = {
        "method_used": method_used,
        "warnings": warnings,
        "student_count": len(students),
        "alumni_count": len(alumni),
        "weights_normalized": w,
        "weights_display": {k: round(v * 100, 1) for k, v in w.items()},
        "model_summary": model_summary(method_used),
        "candidate_limit_per_student": candidate_limit_per_student or "All pairs scored",
        "pair_records_created": len(rows),
        "possible_pair_count": len(students) * len(alumni),
    }
    return pd.DataFrame(rows), score_matrix, diagnostics


def model_summary(method_used: str) -> Dict[str, str]:
    if method_used == "sentence-transformers":
        return {
            "Method": "Sentence Transformers semantic AI",
            "What it does": "Turns each profile into a semantic vector and compares meaning, not just exact words.",
            "Strength": "Better at recognizing related phrases even when wording differs.",
            "Limitation": "Requires optional model download and should still be reviewed by staff.",
            "API required": "No API key; model runs in the Colab/session after install.",
        }
    return {
        "Method": "TF-IDF offline NLP",
        "What it does": "Compares important words and short phrases across student and alumni profiles.",
        "Strength": "Fast, transparent, deterministic, and works in Colab without downloads or API keys.",
        "Limitation": "Less semantic than transformer models; related ideas with different wording may score lower.",
        "API required": "No API key; runs locally in the app session.",
    }


def optimize_matches(
    pair_scores: pd.DataFrame,
    students: pd.DataFrame,
    alumni: pd.DataFrame,
    student_map: Dict[str, Optional[str]],
    alumni_map: Dict[str, Optional[str]],
    one_to_one: bool = True,
    minimum_score: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Return final matches and unmatched students using linear assignment.

    In one-to-one mode, each alum has one available slot.
    In capacity mode, each alum is repeated according to the Mentor # field.
    """
    if students.empty or alumni.empty or pair_scores.empty:
        return pd.DataFrame(), pd.DataFrame(), {"slots_total": 0, "assignment_method": "none"}

    n_students, n_alumni = len(students), len(alumni)
    score_matrix = np.full((n_students, n_alumni), -999.0, dtype=float)
    for _, row in pair_scores.iterrows():
        score_matrix[int(row["student_index"]), int(row["alumni_index"])] = float(row["Match Score"])

    slots: List[int] = []
    capacity_by_alum: Dict[int, int] = {}
    for a_idx, arow in alumni.iterrows():
        if one_to_one:
            cap = 1
        else:
            cap = parse_capacity(safe_get(arow, alumni_map.get("mentor_capacity")), default=1)
        capacity_by_alum[int(a_idx)] = max(1, cap)
        for _ in range(max(1, cap)):
            slots.append(int(a_idx))

    if not slots:
        unmatched = pd.DataFrame(
            {"Student": [display_name(row, student_map) for _, row in students.iterrows()], "Reason": "No alumni slots available"}
        )
        return pd.DataFrame(), unmatched, {"slots_total": 0, "assignment_method": "none"}

    slot_matrix = np.column_stack([score_matrix[:, a_idx] for a_idx in slots])
    row_ind, slot_ind = linear_sum_assignment(-slot_matrix)

    selected_records: List[Dict[str, Any]] = []
    matched_students = set()
    used_pairs = set()
    for s_idx, slot in zip(row_ind, slot_ind):
        a_idx = slots[int(slot)]
        score = slot_matrix[int(s_idx), int(slot)]
        if score < minimum_score:
            continue
        if (int(s_idx), int(a_idx)) in used_pairs:
            continue
        record = pair_scores[
            (pair_scores["student_index"] == int(s_idx)) & (pair_scores["alumni_index"] == int(a_idx))
        ].iloc[0].to_dict()
        record["Final Decision"] = "Recommended"
        record["Reviewer Notes"] = ""
        record["Assignment Note"] = (
            "Selected by one-to-one optimization" if one_to_one else "Selected by capacity-aware optimization using Mentor # slots"
        )
        selected_records.append(record)
        matched_students.add(int(s_idx))
        used_pairs.add((int(s_idx), int(a_idx)))

    matches = pd.DataFrame(selected_records)
    unmatched_rows: List[Dict[str, Any]] = []
    for s_idx, srow in students.iterrows():
        if int(s_idx) not in matched_students:
            best = pair_scores[pair_scores["student_index"] == int(s_idx)].sort_values("Match Score", ascending=False).head(1)
            best_desc = "No available alumni slot"
            if not best.empty:
                best_desc = f"Best available score was {best.iloc[0]['Match Score']} with {best.iloc[0]['Alum']}"
            unmatched_rows.append(
                {"student_index": int(s_idx), "Student": display_name(srow, student_map), "Reason": best_desc}
            )

    assignment_diagnostics = {
        "slots_total": len(slots),
        "capacity_by_alum": capacity_by_alum,
        "assignment_method": "one-to-one linear assignment" if one_to_one else "capacity-aware linear assignment",
        "minimum_score_applied": minimum_score,
    }
    return matches, pd.DataFrame(unmatched_rows), assignment_diagnostics


def build_alternatives(pair_scores: pd.DataFrame, matches: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    selected = set()
    if not matches.empty:
        selected = {(int(r["student_index"]), int(r["alumni_index"])) for _, r in matches.iterrows()}
    records: List[Dict[str, Any]] = []
    for _, group in pair_scores.groupby("student_index"):
        ranked = group.sort_values("Match Score", ascending=False)
        alt_rank = 1
        for _, row in ranked.iterrows():
            pair = (int(row["student_index"]), int(row["alumni_index"]))
            if pair in selected:
                continue
            rec = row.to_dict()
            rec["Alternative Rank"] = alt_rank
            records.append(rec)
            alt_rank += 1
            if alt_rank > top_n:
                break
    return pd.DataFrame(records)


def run_matching(
    students: pd.DataFrame,
    alumni: pd.DataFrame,
    student_map: Dict[str, Optional[str]],
    alumni_map: Dict[str, Optional[str]],
    weights: Optional[Dict[str, float]] = None,
    method: str = "tfidf",
    one_to_one: bool = True,
    minimum_score: float = 0.0,
    top_n_alternatives: int = 3,
    candidate_limit_per_student: Optional[int] = None,
) -> Dict[str, Any]:
    students = students.reset_index(drop=True).copy()
    alumni = alumni.reset_index(drop=True).copy()
    pair_scores, score_matrix, diagnostics = build_pair_records(
        students,
        alumni,
        student_map,
        alumni_map,
        method,
        weights,
        candidate_limit_per_student=candidate_limit_per_student,
    )
    matches, unmatched, assignment = optimize_matches(
        pair_scores,
        students,
        alumni,
        student_map,
        alumni_map,
        one_to_one=one_to_one,
        minimum_score=minimum_score,
    )
    alternatives = build_alternatives(pair_scores, matches, top_n=top_n_alternatives)
    diagnostics.update(
        {
            "match_count": len(matches),
            "unmatched_count": len(unmatched),
            "one_to_one": one_to_one,
            "minimum_score": minimum_score,
            **assignment,
        }
    )
    return {
        "matches": matches,
        "alternatives": alternatives,
        "pair_scores": pair_scores,
        "unmatched": unmatched,
        "diagnostics": diagnostics,
    }


def summarize_data_quality(df: pd.DataFrame, mapping: Dict[str, Optional[str]], role: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for field, col in mapping.items():
        if not col or col == MISSING or col not in df.columns:
            rows.append(
                {"Role": role, "Expected Field": field, "Mapped Column": MISSING, "Non-empty %": 0.0, "Status": "Not mapped"}
            )
            continue
        non_empty = df[col].apply(lambda x: bool(normalize_text(x))).mean() * 100 if len(df) else 0.0
        if non_empty >= 80:
            status = "Good"
        elif non_empty >= 40:
            status = "Partial"
        else:
            status = "Sparse"
        rows.append(
            {"Role": role, "Expected Field": field, "Mapped Column": col, "Non-empty %": round(non_empty, 1), "Status": status}
        )
    return pd.DataFrame(rows)


def build_model_card(diagnostics: Dict[str, Any]) -> pd.DataFrame:
    summary = diagnostics.get("model_summary", {})
    rows = [
        {"Topic": "Purpose", "Explanation": "Recommend student-alumni mentoring matches for staff review."},
        {"Topic": "NLP method used", "Explanation": summary.get("Method", diagnostics.get("method_used", "unknown"))},
        {"Topic": "What the NLP compares", "Explanation": summary.get("What it does", "")},
        {"Topic": "Assignment method", "Explanation": diagnostics.get("assignment_method", "")},
        {"Topic": "Data storage", "Explanation": "Files are processed in the running app session; this prototype does not write to a database."},
        {"Topic": "Human review", "Explanation": "Scores are recommendations only. Staff should review identity preferences, low scores, and concerns."},
        {"Topic": "Known limitation", "Explanation": summary.get("Limitation", "No model is a perfect substitute for staff judgment.")},
    ]
    for key, pct in diagnostics.get("weights_display", {}).items():
        rows.append({"Topic": f"Weight - {WEIGHT_LABELS.get(key, key)}", "Explanation": f"{pct}% of final score"})
    return pd.DataFrame(rows)
