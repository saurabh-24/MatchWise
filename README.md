# Resume–Job Description Matcher (Classical NLP)

A small, deployable NLP project built with **Python + Streamlit**. It compares a resume with a job description using classical, explainable NLP techniques.

## What it does

- Accepts a resume as **PDF, DOCX, TXT, or pasted text**.
- Accepts a job description as **PDF, DOCX, TXT, or pasted text**.
- Extracts text from uploaded documents.
- Computes **TF-IDF** vectors with unigrams and bigrams.
- Measures document overlap using **cosine similarity**.
- Detects skills using an editable, rule-based keyword dictionary.
- Shows matched skills, skills not detected in the resume, and important job-description terms.
- Lets the user download a plain-text analysis report.

## NLP concepts used

| Concept | Purpose |
|---|---|
| Text normalization | Lowercases and standardizes whitespace before keyword matching. |
| TF-IDF | Gives more weight to terms that are informative within the two documents. |
| Unigrams and bigrams | Captures both single words and short phrases. |
| Cosine similarity | Compares the TF-IDF vectors of the resume and job description. |
| Rule-based skill extraction | Finds skills from a transparent dictionary in `app.py`. |

**No LLM, generative AI, external inference API, embeddings API, or downloaded language model is used.**

## Run locally

Use Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Streamlit
streamlit run app.py
```

The app normally opens at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository, for example `resume-job-matcher`.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to the repository root.
3. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
4. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
5. Deploy. Streamlit installs the dependencies from `requirements.txt`.

No API keys, secrets, database, or model files are required.

## Customize the skills list

Open `app.py` and edit `SKILL_PATTERNS`. Each dictionary key is the displayed skill name and its value is a tuple of regular-expression patterns. Add patterns for the roles you want to support. Use specific patterns to reduce accidental matches.

## Project structure

```text
resume_job_matcher/
├── app.py                  # Streamlit UI and NLP pipeline
├── requirements.txt        # Python dependencies
├── README.md               # Setup and deployment guide
└── .streamlit/
    └── config.toml         # Streamlit theme and server settings
```

## Important limitations

- The similarity percentage measures text overlap, **not** a hiring probability or an objective candidate score.
- Skill detection only recognizes terms included in `SKILL_PATTERNS`; it does not understand synonyms or context like a human reviewer.
- A skill listed as missing may be present under a different name or may simply not appear in the resume text. Only add skills that you genuinely have.
- Scanned/image-only PDFs may not contain extractable text. OCR is not included in this beginner version; use a text-based PDF or paste the text.
- The app code does not save uploaded file contents to a local file or database. On a hosted service, follow that service's privacy and data-handling terms and avoid uploading sensitive documents unless you are comfortable doing so.

## Suggested future improvements (still without an LLM)

- Add stemming or lemmatization with NLTK/spaCy.
- Add a larger, role-specific skill taxonomy.
- Add section-wise parsing for education, experience, and projects.
- Add unit tests for text extraction and skill matching.
