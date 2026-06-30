#  AI Resume Screening System

##  Overview
This project is an AI-powered resume screening tool that ranks candidates based on their match with a given job description.

It uses NLP techniques to convert resumes and job descriptions into embeddings and calculates similarity to find the best candidates.

---

##  Features
- Upload multiple PDF resumes
- Extract text from resumes
- AI-based semantic matching (Sentence-BERT)
- Automatic candidate ranking
- Skill extraction from resumes
- Resume feedback system
- CSV download of results
- Visual ranking chart

---

##  How it works
1. Job description and resumes are converted into embeddings using SentenceTransformer (MiniLM model).
2. Cosine similarity is calculated between job description and each resume.
3. Candidates are ranked based on similarity score.
4. Skills are extracted using keyword matching.
5. Feedback is generated based on skill count.

---

##  Tech Stack
- Python
- Streamlit
- SentenceTransformers
- Scikit-learn
- pdfplumber
- Pandas

---

##  How to Run

```bash
python -m pip install streamlit pdfplumber pandas scikit-learn sentence-transformers
python -m streamlit run app.py
