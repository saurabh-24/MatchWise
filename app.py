from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Iterable

import streamlit as st
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Resume Match | NLP Project",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A transparent, editable keyword bank. Add or remove skills to suit your domain.
SKILL_PATTERNS: dict[str, tuple[str, ...]] = {
    "Python": (r"python",),
    "Java": (r"java",),
    "C++": (r"c\+\+",),
    "C#": (r"c\#", r"c sharp"),
    "JavaScript": (r"javascript", r"java script"),
    "TypeScript": (r"typescript",),
    "SQL": (r"sql",),
    "MySQL": (r"mysql",),
    "PostgreSQL": (r"postgres(?:ql)?",),
    "MongoDB": (r"mongodb",),
    "HTML": (r"html",),
    "CSS": (r"css",),
    "React": (r"react(?:\.js)?",),
    "Angular": (r"angular",),
    "Node.js": (r"node[\s.-]?js",),
    "Express.js": (r"express(?:\.js)?",),
    "REST API": (r"rest(?:ful)?\s+apis?",),
    "Git": (r"git",),
    "GitHub": (r"github",),
    "Docker": (r"docker",),
    "Kubernetes": (r"kubernetes",),
    "AWS": (r"amazon web services", r"\baws\b"),
    "Microsoft Azure": (r"\bazure\b",),
    "Google Cloud": (r"google cloud", r"\bgcp\b"),
    "Linux": (r"linux",),
    "Excel": (r"\bexcel\b",),
    "Power BI": (r"power\s*bi",),
    "Tableau": (r"tableau",),
    "MATLAB": (r"matlab",),
    "Simulink": (r"simulink",),
    "Machine Learning": (r"machine\s+learning",),
    "Deep Learning": (r"deep\s+learning",),
    "Natural Language Processing": (r"natural language processing", r"\bnlp\b"),
    "Data Analysis": (r"data analysis", r"data analytics"),
    "Data Visualization": (r"data visualization",),
    "Statistics": (r"statistics", r"statistical analysis"),
    "TensorFlow": (r"tensorflow",),
    "PyTorch": (r"pytorch",),
    "Scikit-learn": (r"scikit[ -]?learn",),
    "Pandas": (r"pandas",),
    "NumPy": (r"numpy",),
    "Flask": (r"flask",),
    "Django": (r"django",),
    "FastAPI": (r"fastapi",),
    "OOP": (r"object[- ]oriented programming", r"\boop\b"),
    "Data Structures and Algorithms": (r"data structures", r"algorithms", r"\bdsa\b"),
    "Agile": (r"agile",),
    "Project Management": (r"project management",),
    "Communication": (r"communication skills", r"written and verbal communication"),
}

DEMO_RESUME = """Abhishek Kumar
Computer Science / Engineering Graduate

Skills: Python, C++, JavaScript, SQL, React, Node.js, Express.js, MongoDB, Git, HTML, CSS.

Projects:
- Career roadmap web application built with React, Node.js, Express and MongoDB.
- Data analysis project using Python, Pandas, NumPy and Power BI.
- Developed REST APIs, implemented JWT authentication and used Git for version control.

Experience:
Business Analyst Intern. Worked with Excel, primary research, data organization, reporting and presentations.

Coursework: Data Structures and Algorithms, Object-Oriented Programming, DBMS and Statistics.
"""

DEMO_JOB = """We are looking for an entry-level Software Developer with strong problem-solving skills.

Requirements:
- Proficiency in Python or JavaScript and good knowledge of SQL.
- Understanding of data structures, algorithms and object-oriented programming.
- Experience with React, Node.js and building REST APIs is preferred.
- Familiarity with MongoDB, Git and collaborative software development.
- Strong communication skills and the ability to analyse problems and present solutions.
"""


def extract_text(uploaded_file) -> str:
    """Extract text from a supported uploaded file without saving it to disk."""
    suffix = Path(uploaded_file.name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages).strip()

    if suffix == ".docx":
        document = Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        table_text = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        return "\n".join(paragraphs + table_text).strip()

    if suffix == ".txt":
        return raw_bytes.decode("utf-8", errors="replace").strip()

    raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")


def normalize_text(text: str) -> str:
    """Basic normalization for classical bag-of-words NLP."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_pattern(text: str, pattern: str) -> bool:
    """Use boundaries for simple terms; allow phrase patterns as supplied."""
    return re.search(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])", text, flags=re.IGNORECASE) is not None


def find_skills(text: str) -> set[str]:
    normalized = normalize_text(text)
    found: set[str] = set()
    for skill, patterns in SKILL_PATTERNS.items():
        if any(contains_pattern(normalized, pattern) for pattern in patterns):
            found.add(skill)
    return found


def calculate_similarity(resume_text: str, job_text: str) -> float:
    """Compute cosine similarity between two TF-IDF document vectors."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=6000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([resume_text, job_text])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])


def top_job_terms(job_text: str, resume_text: str, limit: int = 12) -> list[tuple[str, bool]]:
    """Return high-weight JD terms and whether each appears in the resume."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 1),
        max_features=2500,
        token_pattern=r"(?u)\b\w[\w+#.\-]*\b",
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([job_text, resume_text])
    terms = vectorizer.get_feature_names_out()
    job_weights = matrix[0].toarray().ravel()
    resume_weights = matrix[1].toarray().ravel()
    normalized_resume = normalize_text(resume_text)

    ranked_indices = job_weights.argsort()[::-1]
    results: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for idx in ranked_indices:
        term = terms[idx]
        if job_weights[idx] <= 0 or term in seen:
            continue
        # Skip very short fragments and generic numeric-only terms.
        if len(term) < 3 or term.isdigit():
            continue
        # TfidfVectorizer can form bigrams across punctuation; keep only phrases
        # that occur contiguously in the original job-description text.
        term_pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        if re.search(term_pattern, normalize_text(job_text)) is None:
            continue
        seen.add(term)
        present = re.search(term_pattern, normalized_resume) is not None
        results.append((term, present))
        if len(results) >= limit:
            break
    return results


def build_report(similarity: float, resume_skills: set[str], job_skills: set[str], missing: set[str], matched: set[str], terms: list[tuple[str, bool]]) -> str:
    coverage = (len(matched) / len(job_skills) * 100) if job_skills else None
    lines = [
        "RESUME–JOB DESCRIPTION MATCH REPORT",
        "=" * 42,
        f"TF-IDF cosine similarity: {similarity * 100:.1f}%",
        f"Job-description skill coverage: {coverage:.1f}%" if coverage is not None else "Job-description skill coverage: N/A (no recognized skills found)",
        "",
        f"Matched skills ({len(matched)}): {', '.join(sorted(matched)) or 'None detected'}",
        f"Skills to consider adding if accurate ({len(missing)}): {', '.join(sorted(missing)) or 'None detected'}",
        f"Skills found in resume ({len(resume_skills)}): {', '.join(sorted(resume_skills)) or 'None detected'}",
        "",
        "Important job-description terms:",
    ]
    lines.extend([f"- {term}: {'found' if present else 'not found'}" for term, present in terms])
    lines += ["", "Note: Similarity and keyword coverage are text-overlap indicators, not a hiring score."]
    return "\n".join(lines)


def render_skill_list(skills: Iterable[str], empty_message: str) -> None:
    items = sorted(skills)
    if not items:
        st.caption(empty_message)
    else:
        st.write(" · ".join(items))


# ------------------------------- UI ----------------------------------------
st.title("📄 Resume–Job Description Matcher")
st.write("A classical NLP project that compares a resume with a job description — no LLMs, APIs, or paid services.")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        """
        1. Extract text from your resume and job description.
        2. Convert both documents into **TF-IDF** vectors.
        3. Calculate **cosine similarity**.
        4. Compare skills using a transparent keyword dictionary.
        """
    )
    st.divider()
    st.caption("NLP methods: text normalization, TF-IDF, n-grams, cosine similarity and rule-based keyword matching.")
    st.caption("No LLM, generative AI, external API, or model download is used.")

with st.expander("Try the included sample", expanded=False):
    st.write("Use these sample texts to test the application without uploading personal documents.")
    st.code("Sample resume and job description are included in the app source (DEMO_RESUME and DEMO_JOB).", language="text")
    if st.button("Load sample texts", use_container_width=True):
        st.session_state["resume_text_input"] = DEMO_RESUME
        st.session_state["job_text_input"] = DEMO_JOB
        st.session_state["resume_source"] = "Paste text"
        st.session_state["job_source"] = "Paste text"
        st.rerun()

left, right = st.columns(2, gap="large")

with left:
    st.subheader("1. Resume")
    resume_source = st.radio("Resume input", ["Upload file", "Paste text"], horizontal=True, key="resume_source")
    if resume_source == "Upload file":
        resume_file = st.file_uploader("Upload resume", type=["pdf", "docx", "txt"], key="resume_file")
        resume_text = ""
        if resume_file is not None:
            try:
                resume_text = extract_text(resume_file)
                st.success(f"Read {len(resume_text):,} characters from {resume_file.name}.")
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")
    else:
        resume_file = None
        resume_text = st.text_area(
            "Paste resume text",
            height=270,
            key="resume_text_input",
            placeholder="Paste the resume text here...",
        )

with right:
    st.subheader("2. Job description")
    job_source = st.radio("Job description input", ["Paste text", "Upload file"], horizontal=True, key="job_source")
    if job_source == "Upload file":
        job_file = st.file_uploader("Upload job description", type=["pdf", "docx", "txt"], key="job_file")
        job_text = ""
        if job_file is not None:
            try:
                job_text = extract_text(job_file)
                st.success(f"Read {len(job_text):,} characters from {job_file.name}.")
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")
    else:
        job_file = None
        job_text = st.text_area(
            "Paste job description",
            height=270,
            key="job_text_input",
            placeholder="Paste the job description here...",
        )

st.divider()
analyze = st.button("🔍 Analyze match", type="primary", use_container_width=True)

if analyze:
    if not resume_text.strip() or not job_text.strip():
        st.warning("Please provide both a resume and a job description before running the analysis.")
    elif len(resume_text.split()) < 15 or len(job_text.split()) < 15:
        st.warning("Please provide more text in both fields (at least 15 words each) for a meaningful comparison.")
    else:
        try:
            with st.spinner("Analyzing the documents with classical NLP..."):
                similarity = calculate_similarity(resume_text, job_text)
                resume_skills = find_skills(resume_text)
                job_skills = find_skills(job_text)
                matched_skills = resume_skills & job_skills
                missing_skills = job_skills - resume_skills
                terms = top_job_terms(job_text, resume_text)
                report = build_report(similarity, resume_skills, job_skills, missing_skills, matched_skills, terms)

            st.session_state["analysis_result"] = {
                "similarity": similarity,
                "resume_skills": resume_skills,
                "job_skills": job_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "terms": terms,
                "report": report,
            }
        except ValueError as exc:
            st.error(f"Could not analyze the supplied text: {exc}")
        except Exception as exc:
            st.error(f"An unexpected error occurred during analysis: {exc}")

result = st.session_state.get("analysis_result")
if result:
    st.divider()
    st.header("3. Match analysis")

    similarity_pct = result["similarity"] * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Text similarity", f"{similarity_pct:.1f}%")
    c2.metric("Matched skills", len(result["matched_skills"]))
    c3.metric("Missing listed skills", len(result["missing_skills"]))

    st.progress(min(max(result["similarity"], 0.0), 1.0), text="TF-IDF cosine similarity")
    if result["job_skills"]:
        coverage = len(result["matched_skills"]) / len(result["job_skills"]) * 100
        st.metric("Recognized job-skill coverage", f"{coverage:.1f}%", help="Matched recognized skills divided by all recognized skills in the job description.")
    else:
        st.info("No skills from the built-in dictionary were detected in the job description. You can expand SKILL_PATTERNS in app.py.")

    skill_col1, skill_col2 = st.columns(2, gap="large")
    with skill_col1:
        st.subheader("Matched skills")
        render_skill_list(result["matched_skills"], "No shared skills were detected from the built-in dictionary.")
    with skill_col2:
        st.subheader("Skills not detected in resume")
        render_skill_list(result["missing_skills"], "No missing skills detected from the built-in dictionary.")

    st.subheader("Important job-description terms")
    st.caption("Terms are ranked using TF-IDF. 'Not found' means the term was not detected in the resume text; check context before editing your resume.")
    term_cols = st.columns(3)
    for index, (term, present) in enumerate(result["terms"]):
        with term_cols[index % 3]:
            if present:
                st.success(f"✓ {term}")
            else:
                st.warning(f"＋ {term}")

    with st.expander("View detected skills in the resume"):
        render_skill_list(result["resume_skills"], "No skills from the built-in dictionary were detected.")

    st.download_button(
        "⬇️ Download analysis report",
        data=result["report"],
        file_name="resume_match_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.caption("Important: This is a learning/demo tool. Similarity is not a probability of getting hired, and keyword absence does not prove you lack a skill. Review the job description and tailor your resume truthfully.")

st.divider()
st.caption("Built with Python, Streamlit and scikit-learn. Uploaded file contents are processed in memory by this app; this code does not write them to a local file or database.")
