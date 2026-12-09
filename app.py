
import streamlit as st
import pymupdf
import re
from docx import Document
from io import BytesIO

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Resume & Job Match Assistant",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# SKILL DATABASE
# ==========================================

SKILLS = {
    "Python": ["python"],
    "Java": ["java"],
    "C": ["c programming", "programming in c"],
    "C++": ["c++"],
    "SQL": ["sql"],
    "PL/SQL": ["pl/sql", "plsql"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Artificial Intelligence": ["artificial intelligence"],
    "Data Structures": ["data structures"],
    "Algorithms": ["algorithms"],
    "OOP": [
        "object-oriented programming",
        "object oriented programming",
        "oop"
    ],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "CatBoost": ["catboost"],
    "Data Preprocessing": ["data preprocessing"],
    "Feature Engineering": ["feature engineering"],
    "Data Analysis": ["data analysis"],
    "Data Visualization": ["data visualization"],
    "Statistics": ["statistics"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript"],
    "React": ["react"],
    "Next.js": ["next.js", "nextjs"],
    "Streamlit": ["streamlit"],
    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "REST API": ["rest api", "rest apis"],
    "Git": ["git"],
    "GitHub": ["github"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql"],
    "SQLite": ["sqlite"],
    "MongoDB": ["mongodb"],
    "AWS": ["aws", "amazon web services"],
    "Docker": ["docker"],
    "Linux": ["linux"],
    "Debugging": ["debugging"],
    "Software Testing": ["software testing"],
    "SQA": ["sqa", "software quality assurance"],
}


# ==========================================
# RESUME TEXT EXTRACTION
# ==========================================

def extract_resume_text(uploaded_file):

    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name.lower()

    # PDF extraction
    if file_name.endswith(".pdf"):

        text_parts = []

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf_document:

            for page in pdf_document:
                text_parts.append(
                    page.get_text("text")
                )

        return "\n".join(text_parts)

    # DOCX extraction
    elif file_name.endswith(".docx"):

        document = Document(
            BytesIO(file_bytes)
        )

        text_parts = []

        for paragraph in document.paragraphs:

            if paragraph.text.strip():
                text_parts.append(
                    paragraph.text
                )

        # Extract text from tables
        for table in document.tables:

            for row in table.rows:

                row_text = " ".join(
                    cell.text.strip()
                    for cell in row.cells
                )

                if row_text.strip():
                    text_parts.append(row_text)

        return "\n".join(text_parts)

    return ""


# ==========================================
# SKILL DETECTION
# ==========================================

def detect_skills(text):

    text = text.lower()

    detected_skills = []

    for skill, keywords in SKILLS.items():

        for keyword in keywords:

            # Avoid matching partial words
            pattern = (
                r"(?<!\w)"
                + re.escape(keyword.lower())
                + r"(?!\w)"
            )

            if re.search(pattern, text):

                detected_skills.append(skill)
                break

    return detected_skills


# ==========================================
# TEXT SIMILARITY
# ==========================================

def calculate_similarity(
    resume_text,
    job_description
):

    documents = [
        resume_text.lower(),
        job_description.lower()
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:

        vectors = vectorizer.fit_transform(
            documents
        )

        similarity = cosine_similarity(
            vectors[0],
            vectors[1]
        )[0][0]

        return round(
            float(similarity) * 100,
            2
        )

    except ValueError:

        return 0.0


# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("AI Resume & Job Match Assistant")

st.write(
    "Analyze your resume and compare it "
    "with a job description."
)

st.divider()


# ==========================================
# RESUME UPLOAD
# ==========================================

st.subheader("Upload Your Resume")

resume_file = st.file_uploader(
    "Choose your resume",
    type=["pdf", "docx"]
)


# ==========================================
# JOB DESCRIPTION
# ==========================================

st.subheader("Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=250,
    placeholder=(
        "Paste the complete job description "
        "including required skills and responsibilities..."
    )
)


# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button(
    "Analyze Resume",
    type="primary",
    use_container_width=True
):

    if resume_file is None:

        st.warning(
            "Please upload your resume first."
        )

        st.session_state.pop(
            "analysis_results",
            None
        )

    elif not job_description.strip():

        st.warning(
            "Please enter a job description."
        )

        st.session_state.pop(
            "analysis_results",
            None
        )

    else:

        try:

            # Extract resume text
            resume_text = extract_resume_text(
                resume_file
            )

            if not resume_text.strip():

                st.error(
                    "No readable text found in "
                    "your resume. Please check "
                    "whether the PDF contains text."
                )

                st.session_state.pop(
                    "analysis_results",
                    None
                )

            else:

                # Detect skills
                resume_skills = detect_skills(
                    resume_text
                )

                job_skills = detect_skills(
                    job_description
                )

                # Matching skills
                matched_skills = [
                    skill
                    for skill in job_skills
                    if skill in resume_skills
                ]

                # Skills not detected
                missing_skills = [
                    skill
                    for skill in job_skills
                    if skill not in resume_skills
                ]

                # Skill match percentage
                if job_skills:

                    skill_match = (
                        len(matched_skills)
                        / len(job_skills)
                    ) * 100

                else:

                    skill_match = None

                # Text similarity
                similarity_score = (
                    calculate_similarity(
                        resume_text,
                        job_description
                    )
                )

                # Save results in session state
                st.session_state[
                    "analysis_results"
                ] = {

                    "resume_text": resume_text,

                    "resume_skills": resume_skills,

                    "job_skills": job_skills,

                    "matched_skills": matched_skills,

                    "missing_skills": missing_skills,

                    "skill_match": skill_match,

                    "similarity_score": similarity_score
                }

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

            st.session_state.pop(
                "analysis_results",
                None
            )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "analysis_results" in st.session_state:

    results = st.session_state[
        "analysis_results"
    ]

    st.divider()

    st.header("Resume Match Results")

    st.success(
        "Resume analyzed successfully!"
    )

    # Score cards
    col1, col2 = st.columns(2)

    with col1:

        if results["skill_match"] is not None:

            st.metric(
                "Skill Match",
                f'{results["skill_match"]:.1f}%'
            )

        else:

            st.metric(
                "Skill Match",
                "Not available"
            )

            st.info(
                "No recognized skills were "
                "detected in the job description."
            )

    with col2:

        st.metric(
            "Text Similarity",
            f'{results["similarity_score"]:.1f}%'
        )

    # Matching skills
    st.subheader("Matching Skills")

    if results["matched_skills"]:

        st.success(
            ", ".join(
                results["matched_skills"]
            )
        )

    else:

        st.info(
            "No matching skills detected."
        )

    # Missing skills
    st.subheader("Skills Not Detected")

    if results["missing_skills"]:

        st.warning(
            ", ".join(
                results["missing_skills"]
            )
        )

    else:

        st.success(
            "All recognized job skills "
            "were detected in your resume."
        )

    # Resume skills
    st.subheader("Skills Found in Your Resume")

    if results["resume_skills"]:

        st.write(
            ", ".join(
                results["resume_skills"]
            )
        )

    else:

        st.info(
            "No skills from the current "
            "skill database were detected."
        )

    # Job skills
    st.subheader("Skills Found in Job Description")

    if results["job_skills"]:

        st.write(
            ", ".join(
                results["job_skills"]
            )
        )

    else:

        st.info(
            "No recognized skills found "
            "in the job description."
        )

    # Extracted resume text
    with st.expander(
        "View Extracted Resume Text"
    ):

        st.text_area(
            "Resume content",
            value=results["resume_text"],
            height=300,
            disabled=True
        )

    st.caption(
        "These scores are text-based estimates. "
        "They are not an official ATS score "
        "or a prediction of hiring success."
    )
