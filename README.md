# IST MatchHub v5

Reusable, explainable, AI-assisted matching prototype for the College of IST student-alumni mentoring workflow.

Version 5 keeps the working Streamlit/Colab setup but adds model tuning, scoring presets, stronger interest-weighting controls, and large-data guardrails.

## What is new in v5

- **Adjustable model scoring** directly in the Streamlit sidebar.
- **Built-in scoring presets**:
  - Balanced review
  - Interest-first mentoring
  - Semantic AI heavy
  - Major/class requirements strict
  - Exploratory networking
- **Save, download, and upload scoring presets** as JSON files.
- **Higher default weighting for student/alumni interests**, especially `Areas of Interest` and `Other Interests`.
- **Separate score components** for:
  - NLP profile similarity
  - Primary interests match
  - Other interests / specialty match
  - Major alignment
  - Class/year fit
  - Mentor readiness
- **Large data controls** so staff can limit scored candidate alumni per student when files grow.
- **More transparent match cards** with plain-English explanation and the exact active weight mix.
- **Excel export now includes scoring transparency** and the active preset/settings.

## Recommended first demo settings

Use these settings first:

- Matching mode: `Capacity mode — recommended`
- NLP engine: `Simple + reliable: TF-IDF`
- Scoring preset: `Interest-first mentoring`
- Use included sample files: `On`
- Minimum score: `0`
- Alternatives per student: `3`
- Large data mode: `Off` for the sample files

With the included sample files, capacity mode should produce 5 matches and 0 unmatched students.

## How the matching model works

The model scores possible student-alumni pairs using a weighted blend of signals:

1. **NLP profile similarity** — compares written student goals/interests with alumni role/background/specialties.
2. **Primary interests match** — compares the main listed student interests with alumni specialties and preferred areas.
3. **Other interests / specialty match** — gives explicit influence to the student's `Other Interests` and alumni `Other Specialties` style fields.
4. **Major alignment** — checks whether the student major fits the alum's preferred mentoring major.
5. **Class/year fit** — checks whether the student's class standing fits the alum's preference.
6. **Mentor readiness** — checks whether the alum explicitly volunteered for undergraduate mentoring.

The final score is not a black box. The app displays the component scores, weighted contributions, concerns, confidence band, review priority, and a plain-English reason for every recommended match.

## Presets and saved model settings

The sidebar lets staff apply a preset, tune individual weights, and save the current mix.

Saved presets are small JSON files containing only scoring settings. They do **not** contain student or alumni registration data.

In Colab, saved presets persist during the current runtime. To reuse a preset later, click **Download preset**, then upload that JSON file in a future session.

## Large data guidance

For small and medium matching rounds, leave **Large data mode off** so every possible student-alumni pair is fully scored and included in the audit table.

For larger files, turn on **Large data mode**. This limits full structured scoring to the top candidate alumni per student based on NLP similarity. That makes the app faster and keeps exports smaller, but it is less exhaustive than all-pairs scoring.

Practical guidance for this prototype:

- 5 to 500 students/alumni: usually fine in all-pairs mode.
- 500 to 2,000+ possible participants: consider large data mode depending on Colab speed.
- Very large institutional-scale matching: move to a hosted backend with database storage, caching, and approximate nearest-neighbor search.

## NLP options

### TF-IDF offline NLP — default

Recommended for demos. It compares important words and short phrases. It is fast, deterministic, transparent, and does not require internet access, downloads, or API keys.

### Sentence Transformers semantic AI — optional

Uses semantic embeddings to compare meaning more deeply. It can catch more nuanced relationships when wording differs, but it requires the optional install and model download.

## Colab setup

1. Open `IST_MatchHub_Colab_Launcher.ipynb` in Google Colab.
2. Upload `ist_matchhub_prototype_v5.zip` when prompted.
3. Run cells top to bottom.
4. Use the Cloudflare Tunnel link ending in `trycloudflare.com`.
5. Open the link in an incognito/private browser window if you previously used a broken `loca.lt` link.

## Local setup

```bash
cd ist_matchhub_prototype_v5
pip install -r requirements.txt
streamlit run app.py
```

## File structure

```text
ist_matchhub_prototype_v5/
├── app.py
├── matching_engine.py
├── export_utils.py
├── requirements.txt
├── requirements_semantic_ai_optional.txt
├── IST_MatchHub_Colab_Launcher.ipynb
├── QUICK_START.txt
├── TUNNEL_TROUBLESHOOTING.md
├── sample_data/
│   ├── Student test group mentoring 6-15-26.xlsx
│   └── Alumni test group mentoring 6-15-26.xlsx
├── tests/
│   └── smoke_test.py
└── docs/
    └── verification_report.md
```

## Important review note

The model is meant to support staff judgment, not replace it. Identity preferences, sensitive constraints, low-confidence matches, and all flagged concerns should be reviewed by a human before finalizing matches.
