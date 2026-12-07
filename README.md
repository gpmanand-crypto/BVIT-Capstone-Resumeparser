# Resume Analyzer & JD Match Chatbot

A hybrid Streamlit chatbot that analyzes a candidate's resume (`.pdf`, `.docx`, `.txt`, `.md`) against a target job description. It computes deterministic skill/keyword coverage, text similarity, and ATS section checks locally, and supports interactive Q&A using either **Groq** or an **offline Local Analyzer** fallback.

## Features

- **Multi-format Resume Parsing:** Extracts text from PDF (`pypdf`), Word DOCX including tables (`python-docx`), and plain text / Markdown files.
- **Deterministic Match Scoring:**
  - Skills & keyword coverage against a curated technical/role taxonomy and top JD terms
  - Term-frequency cosine similarity
  - ATS section & quantified impact checks
  - Years-of-experience comparison
- **Hybrid Chatbot:**
  - **Local Analyzer:** Works completely offline with zero API keys required.
  - **Groq:** Automatically loads `GROQ_API_KEY` (and optional `GROQ_MODEL`) from `resume_analyzer/.env` or the environment (or a key entered in the sidebar), using `openai/gpt-oss-120b` by default.

## Setup

1. Copy `.env.example` to `.env` (or open `.env` if present) and paste your Groq API key:

```env
GROQ_API_KEY=gsk_your_key_here
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run the App

From inside the repository folder:

```powershell
streamlit run app.py
```

## Run Tests

```powershell
pytest
```

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Click **Create app** -> **Deploy a public app from GitHub** and select:
   - **Repository:** `gpmanand-crypto/BVIT-Capstone-Resumeparser`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Open **Advanced settings -> Secrets** and add your Groq API key:

```toml
GROQ_API_KEY = "gsk_your_key_here"
# Optional:
# GROQ_MODEL = "openai/gpt-oss-120b"
```

4. Click **Deploy**.
