
import streamlit as st
import pymupdf as fitz
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from io import BytesIO
# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="SmartATS",
    page_icon="📄",
    layout="wide"
)

# --------------------------------
# PROFESSIONAL UI DESIGN
# --------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #EAF3F8;
}

/* Main content width */
.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
    max-width: 1400px;
}

/* Center project title */
h1 {
    color: #193B52 !important;
    text-align: center;
    font-weight: 750 !important;
    letter-spacing: -1px;
}

/* Subtitle */
h3 {
    color: #527D78 !important;
    text-align: center;
    font-weight: 500 !important;
}

/* Section headings */
h2 {
    color: #193B52 !important;
    font-weight: 650 !important;
}

/* Normal text */
p, label {
    color: #40596B;
}

/* Metric dashboard cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #D5E3EC;
    box-shadow: 0 2px 8px rgba(25, 59, 82, 0.05);
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #193B52;
    font-weight: 700;
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #527D78;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E3EC;
    border-radius: 12px;
    padding: 18px;
}

/* Text area */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #C7D9E5;
    border-radius: 10px;
    color: #193B52;
}


/* Professional Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #285C55 !important;
    color: #FFFFFF !important;
    border: 2px solid #285C55 !important;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700 !important;
    font-size: 16px !important;
    transition: 0.2s ease;
}

/* Ensure button text is white */
.stButton > button p,
.stDownloadButton > button p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Button Hover */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #193B52 !important;
    border-color: #193B52 !important;
    color: #FFFFFF !important;
}

/* Button Focus */
.stButton > button:focus,
.stDownloadButton > button:focus {
    color: #FFFFFF !important;
    border: 2px solid #193B52 !important;
    box-shadow: 0 0 0 3px #A8C9C3 !important;
}


/* Success messages */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #527D78;
}

/* Divider */
hr {
    border-color: #D5E3EC;
}

/* Download button width */
.stDownloadButton > button {
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# PAGE NAVIGATION

if "page" not in st.session_state:
    st.session_state.page = "upload"

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
# --------------------------------
# SKILL DATABASE
# --------------------------------

SKILL_ALIASES = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "JavaScript": ["javascript", "js"],
    "React": ["react", "reactjs", "react.js"],
    "HTML": ["html"],
    "CSS": ["css"],
    "SQL": ["sql"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Data Science": ["data science"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "Flask": ["flask"],
    "Django": ["django"],
    "Streamlit": ["streamlit"],
    "Git": ["git", "git version control"],
    "GitHub": ["github"],
    "AWS": ["aws", "amazon web services"],
    "Docker": ["docker"],
    "REST API": ["rest api", "restful api", "rest apis"],
    "Spring Boot": ["spring boot"],
    "Node.js": ["node.js", "nodejs"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "OOP": ["object oriented programming", "oop"],
    "Data Structures": ["data structures", "dsa"],
    "Algorithms": ["algorithms"],
    "PostgreSQL": ["postgresql", "postgres"],
    "FastAPI": ["fastapi"]
}


# --------------------------------
# AI MODEL
# --------------------------------


@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    return model



# --------------------------------
# SKILL EXTRACTION
# --------------------------------

def extract_skills(text):

    found_skills = []
    text_lower = text.lower()

    for skill, aliases in SKILL_ALIASES.items():

        for alias in aliases:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, text_lower):

                found_skills.append(skill)
                break

    return found_skills


# --------------------------------
# SEMANTIC SIMILARITY
# --------------------------------


def calculate_semantic_similarity(
    resume_text,
    job_description,
    model
):
    resume_embedding = model.encode(
        resume_text,
        normalize_embeddings=True,
        device="cpu"
    )

    job_embedding = model.encode(
        job_description,
        normalize_embeddings=True,
        device="cpu"
    )

    similarity = np.dot(
        resume_embedding,
        job_embedding
    )

    score = max(
        0,
        min(100, float(similarity) * 100)
    )

    return round(score, 2)


def generate_pdf_report(
    overall_score,
    semantic_score,
    skill_score,
    matched_skills,
    missing_skills,
    resume_skills
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "SmartATS - Resume Analysis Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            f"<b>Overall Match:</b> {overall_score:.2f}%",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            f"<b>Semantic Similarity:</b> {semantic_score:.2f}%",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 10))

    if skill_score is not None:
        story.append(
            Paragraph(
                f"<b>Skill Coverage:</b> {skill_score:.2f}%",
                styles["Normal"]
            )
        )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Matched Skills",
            styles["Heading2"]
        )
    )

    matched_text = (
        ", ".join(matched_skills)
        if matched_skills
        else "No matching skills found"
    )

    story.append(
        Paragraph(matched_text, styles["Normal"])
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Missing Skills",
            styles["Heading2"]
        )
    )

    missing_text = (
        ", ".join(missing_skills)
        if missing_skills
        else "No missing skills detected"
    )

    story.append(
        Paragraph(missing_text, styles["Normal"])
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "All Skills Found in Resume",
            styles["Heading2"]
        )
    )

    resume_text = (
        ", ".join(resume_skills)
        if resume_skills
        else "No known technical skills detected"
    )

    story.append(
        Paragraph(resume_text, styles["Normal"])
    )

    story.append(Spacer(1, 25))

    story.append(
        Paragraph(
            "Note: These scores are indicative estimates, "
            "not official ATS ratings or hiring predictions.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------
# MAIN APPLICATION
# --------------------------------

if st.session_state.page == "upload":

    st.title("📄 SmartATS")
    st.subheader("AI-Powered Resume Analyzer")

    st.write(
        "Analyze your resume against a job description."
    )

    resume = st.file_uploader(
        "Upload your Resume (PDF)",
        type=["pdf"]
    )

    job_description = st.text_area(
        "Paste Job Description",
        height=220
    )

    analyze_clicked = st.button(
        "Analyze Resume",
        type="primary"
    )


if st.session_state.page == "upload" and analyze_clicked:
    if resume is None:

        st.error("Please upload your resume.")

    elif not job_description.strip():

        st.error("Please enter a job description.")

    else:

        try:

            with st.spinner("Reading your resume..."):

                pdf_document = fitz.open(
                    stream=resume.getvalue(),
                    filetype="pdf"
                )

                resume_text = "\n".join(
                    page.get_text()
                    for page in pdf_document
                )

            if not resume_text.strip():

                st.error(
                    "No readable text found in this PDF. "
                    "Please upload a text-based PDF."
                )

            else:

                with st.spinner("Loading AI model..."):

                    model = load_model()

                with st.spinner("Analyzing resume using AI..."):

                    resume_skills = extract_skills(
                        resume_text
                    )

                    job_skills = extract_skills(
                        job_description
                    )

                    matched_skills = [
                        skill for skill in job_skills
                        if skill in resume_skills
                    ]

                    missing_skills = [
                        skill for skill in job_skills
                        if skill not in resume_skills
                    ]

                    semantic_score = (
                        calculate_semantic_similarity(
                            resume_text,
                            job_description,
                            model
                        )
                    )

                    if job_skills:

                        skill_score = (
                            len(matched_skills)
                            / len(job_skills)
                        ) * 100

                        overall_score = (
                            0.6 * semantic_score
                            + 0.4 * skill_score
                        )

                    else:

                        skill_score = None
                        overall_score = semantic_score

                # --------------------------------
                # RESULTS
                # --------------------------------

                st.divider()

                st.header("📊 Resume Analysis Report")

                st.caption(
                    "Indicative matching scores, not an official ATS rating."
                )

                

                # PROFESSIONAL ANALYTICS DASHBOARD

                st.markdown("## Candidate Analysis Dashboard")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        label="Overall Match",
                        value=f"{overall_score:.2f}%"
                    )

                with col2:
                    st.metric(
                        label="Semantic Similarity",
                        value=f"{semantic_score:.2f}%"
                    )

                with col3:
                    st.metric(
                        label="Skills Matched",
                        value=f"{len(matched_skills)}/{len(job_skills)}"
                    )

                st.progress(int(round(overall_score)))


                # SKILL ANALYSIS CHART

                st.markdown("### Skill Analysis")

                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    st.markdown("**Skill Match Overview**")

                    st.bar_chart(
                        {
                            "Skills": {
                                "Matched": len(matched_skills),
                                "Missing": len(missing_skills)
                            }
                        },
                        color=["#527D78"],
                        height=220
                    )

                with chart_col2:
                    st.markdown("**Match Percentage**")

                    st.bar_chart(
                        {
                            "Percentage": {
                                "Semantic Similarity": semantic_score,
                                "Skill Coverage": skill_score or 0,
                                "Overall Match": overall_score
                            }
                        },
                        color=["#193B52"],
                        height=220
                    )


                if skill_score is not None:
                    st.caption(
                        f"Technical Skill Coverage: {skill_score:.2f}%"
                    )



                st.progress(
                    int(round(overall_score))
                )

                if skill_score is not None:

                    st.write(
                        f"Skill Coverage: {skill_score:.2f}%"
                    )

                # MATCHED SKILLS

                st.subheader("✅ Matched Skills")

                if matched_skills:

                    st.success(
                        ", ".join(matched_skills)
                    )

                else:

                    st.info("No matching skills detected.")

                # MISSING SKILLS

                st.subheader("⚠️ Missing Skills")

                if missing_skills:

                    st.warning(
                        ", ".join(missing_skills)
                    )

                else:

                    st.success(
                        "All identified job skills are present!"
                    )

                # ALL RESUME SKILLS

                st.subheader("💻 Skills Found in Resume")

                if resume_skills:

                    st.write(
                        ", ".join(resume_skills)
                    )

                else:

                    st.info("No known technical skills detected.")

                # RECOMMENDATIONS

                st.subheader("💡 Improvement Suggestions")

                if missing_skills:

                    for skill in missing_skills:

                        st.write(
                            f"- Consider developing your "
                            f"knowledge in {skill}."
                        )

                else:

                    st.success(
                        "Your resume includes all identified "
                        "job description skills."
                    )

                st.info(
                    "AI scores are estimates. Always review "
                    "the actual resume and job requirements."
                )

                pdf_report = generate_pdf_report(
                    overall_score,
                    semantic_score,
                    skill_score,
                    matched_skills,
                    missing_skills,
                    resume_skills
                )

                st.session_state.analysis_results = {
                    "overall_score": overall_score,
                    "semantic_score": semantic_score,
                    "skill_score": skill_score,
                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,
                    "resume_skills": resume_skills,
                    "pdf_report": pdf_report
                }

                st.session_state.page = "report"

                st.rerun()

        except Exception as error:

            st.error(
                f"Something went wrong: {error}"
            )


# --------------------------------
# REPORT PAGE
# --------------------------------

if st.session_state.page == "report":

    results = st.session_state.analysis_results

    if results is not None:

        st.title("📊 Resume Analysis Report")

        if st.button("← Back to Upload"):
            st.session_state.page = "upload"
            st.rerun()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Overall Match",
                f"{results['overall_score']:.2f}%"
            )

        with col2:
            st.metric(
                "Semantic Similarity",
                f"{results['semantic_score']:.2f}%"
            )

        with col3:
            st.metric(
                "Skills Matched",
                f"{len(results['matched_skills'])}/"
                f"{len(results['matched_skills']) + len(results['missing_skills'])}"
            )

        st.progress(
            int(round(results["overall_score"]))
        )

        st.subheader("Skill Analysis")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Matched vs Missing Skills**")

            st.bar_chart({
                "Skills": {
                    "Matched": len(results["matched_skills"]),
                    "Missing": len(results["missing_skills"])
                }
            })

        with chart_col2:
            st.markdown("**Score Comparison**")

            st.bar_chart({
                "Percentage": {
                    "Semantic Similarity": results["semantic_score"],
                    "Skill Coverage": results["skill_score"] or 0,
                    "Overall Match": results["overall_score"]
                }
            })

        st.subheader("✅ Matched Skills")
        st.success(
            ", ".join(results["matched_skills"])
            if results["matched_skills"]
            else "No matching skills found."
        )

        st.subheader("⚠️ Missing Skills")
        st.warning(
            ", ".join(results["missing_skills"])
            if results["missing_skills"]
            else "No missing skills."
        )

        st.subheader("💻 Skills Found in Resume")
        st.write(", ".join(results["resume_skills"]))

        st.subheader("💡 Improvement Suggestions")

        for skill in results["missing_skills"]:
            st.write(f"- Consider developing your knowledge in {skill}.")

        st.info(
            "AI scores are estimates, not official ATS ratings."
        )

        st.download_button(
            "📥 Download PDF Report",
            data=results["pdf_report"],
            file_name="SmartATS_Analysis_Report.pdf",
            mime="application/pdf"
        )

    else:
        st.session_state.page = "upload"
        st.rerun()
