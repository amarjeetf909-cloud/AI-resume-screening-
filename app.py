# import streamlit as st
# import pdfplumber
# import pandas as pd
# import re


# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity

# # -------------------------------
# # Page Configuration
# # -------------------------------
# st.set_page_config(
#     page_title="AI Resume Screening System",
#     page_icon="📄",
#     layout="wide"
# )

# st.title("📄 AI Resume Screening System")
# st.write("Upload resumes and compare them with a job description using AI.")

# # -------------------------------
# # Job Description
# # -------------------------------
# job_description = st.text_area(
#     "📝 Enter Job Description",
#     height=200
# )

# # -------------------------------
# # Resume Upload
# # -------------------------------
# uploaded_files = st.file_uploader(
#     "📂 Upload Resume PDFs",
#     type=["pdf"],
#     accept_multiple_files=True
# )

# def extract_text(pdf_file):
#     text = ""

#     with pdfplumber.open(pdf_file) as pdf:
#         for page in pdf.pages:
#             page_text = page.extract_text()

#             if page_text:
#                 text += page_text + "\n"

#     return text

# SKILLS = [
#     "Python", "Java", "C++", "SQL", "Machine Learning",
#     "Deep Learning", "AI", "Data Science", "Pandas",
#     "NumPy", "TensorFlow", "PyTorch", "Power BI",
#     "Excel", "AWS", "Docker", "Git"
# ]

# def extract_details(text):

#     skills = []

#     for skill in SKILLS:
#         if skill.lower() in text.lower():
#             skills.append(skill)

#     email = ""

#     phone = ""

#     email_match = re.search(
#         r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
#         text
#     )

#     if email_match:
#         email = email_match.group()

#     phone_match = re.search(
#         r"\+?\d[\d\s-]{8,}\d",
#         text
#     )

#     if phone_match:
#         phone = phone_match.group()

#     experience = re.findall(
#         r"(\d+)\+?\s*years?",
#         text.lower()
#     )

#     years = max(map(int, experience)) if experience else 0

#     return skills, email, phone, years

# if uploaded_files and job_description:

#     resume_texts = []
#     resume_names = []

#     for file in uploaded_files:
#         resume_texts.append(extract_text(file))
#         resume_names.append(file.name)

#     documents = [job_description] + resume_texts

#     vectorizer = TfidfVectorizer(stop_words="english")
#     vectors = vectorizer.fit_transform(documents)

#     similarity = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

#     results = pd.DataFrame({
#         "Resume": resume_names,
#         "Match Score (%)": (similarity * 100).round(2)
#     })

#     results = results.sort_values(
#         by="Match Score (%)",
#         ascending=False
#     )

#     st.subheader("📊 Candidate Ranking")

#     st.dataframe(results)

#     st.success(
#         f" Best Candidate: {results.iloc[0]['Resume']}"
#     )
    
#     csv = results.to_csv(index=False)

#     st.download_button(
#         label="📥 Download Ranking (CSV)",
#         data=csv,
#         file_name="resume_ranking.csv",
#         mime="text/csv"
#     )
    
    
#     st.subheader("📈 Resume Match Scores")

#     chart_data = results.set_index("Resume")

#     st.bar_chart(chart_data)
    
    
    
import streamlit as st
import pdfplumber
import pandas as pd
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Screening System (AI Powered)")
st.write("Upload resumes and compare them with job description using AI.")

# -------------------------------
# Job Description
# -------------------------------
job_description = st.text_area("📝 Enter Job Description", height=200)

# -------------------------------
# Upload resumes
# -------------------------------
uploaded_files = st.file_uploader(
    "📂 Upload Resume PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# -------------------------------
# Extract text from PDF
# -------------------------------
def extract_text(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# -------------------------------
# Skills list
# -------------------------------
SKILLS = [
    "Python", "Java", "C++", "SQL", "Machine Learning",
    "Deep Learning", "AI", "Data Science", "Pandas",
    "NumPy", "TensorFlow", "PyTorch", "Power BI",
    "Excel", "AWS", "Docker", "Git"
]

# -------------------------------
# Skill extractor
# -------------------------------
def extract_skills(text):
    return [skill for skill in SKILLS if skill.lower() in text.lower()]

# -------------------------------
# Feedback system
# -------------------------------
def give_feedback(skills):
    if len(skills) == 0:
        return "⚠️ No relevant skills found"
    elif len(skills) < 3:
        return "⚠️ Low match — improve skills"
    else:
        return "✅ Strong candidate"

# -------------------------------
# Load AI model
# -------------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -------------------------------
# Main logic
# -------------------------------
if uploaded_files and job_description:

    resume_texts = []
    resume_names = []

    for file in uploaded_files:
        resume_texts.append(extract_text(file))
        resume_names.append(file.name)

    documents = [job_description] + resume_texts

    embeddings = model.encode(documents)

    similarity = cosine_similarity(
        [embeddings[0]],
        embeddings[1:]
    ).flatten()

    skills_found = [extract_skills(text) for text in resume_texts]

    results = pd.DataFrame({
        "Resume": resume_names,
        "Match Score (%)": (similarity * 100).round(2),
        "Skills Found": skills_found
    })

    results["Feedback"] = results["Skills Found"].apply(give_feedback)

    results = results.sort_values(by="Match Score (%)", ascending=False)

    # -------------------------------
    # UI Output
    # -------------------------------
    st.subheader("🏆 Candidate Ranking")

    st.dataframe(results)

    st.success(f"Best Candidate: {results.iloc[0]['Resume']}")

    # -------------------------------
    # CSV download
    # -------------------------------
    csv = results.to_csv(index=False)

    st.download_button(
        "📥 Download Report",
        data=csv,
        file_name="ai_resume_ranking.csv",
        mime="text/csv"
    )

    # -------------------------------
    # Chart
    # -------------------------------
    st.subheader(" Match Scores")

    st.bar_chart(results.set_index("Resume")["Match Score (%)"])

    # -------------------------------
    # Detailed view
    # -------------------------------
    st.subheader(" Detailed Analysis")

    for i, row in results.iterrows():
        st.markdown(f"### {row['Resume']}")
        st.write("**Score:**", row["Match Score (%)"])
        st.write("**Skills:**", row["Skills Found"])
        st.write("**Feedback:**", row["Feedback"])
        st.markdown("---")