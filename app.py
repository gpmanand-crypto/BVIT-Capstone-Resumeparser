"""Streamlit chatbot UI for analyzing resumes against a job description."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure package imports work regardless of working directory or `streamlit run` target.
_PROJECT_PARENT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

import streamlit as st

try:
    from resume_analyzer.analyzer import AnalysisResult, analyze_resume
    from resume_analyzer.llm import LLMConfig, generate_chat_reply, load_env_file
    from resume_analyzer.parser import extract_text
except ModuleNotFoundError:
    _APP_DIR = str(Path(__file__).resolve().parent)
    if _APP_DIR not in sys.path:
        sys.path.insert(0, _APP_DIR)
    from analyzer import AnalysisResult, analyze_resume
    from llm import LLMConfig, generate_chat_reply, load_env_file
    from parser import extract_text


SAMPLE_RESUME = """Alex Rivera
Senior Backend Engineer | Python, FastAPI, PostgreSQL, Docker, AWS

SUMMARY
Backend engineer with 5+ years of experience building scalable APIs and data pipelines.

EXPERIENCE
Senior Software Engineer | Acme Cloud | 2022 - Present
- Built high-throughput REST API microservices in Python and FastAPI serving 250k+ daily users.
- Reduced PostgreSQL query latency by 42% through indexing and Redis caching.
- Containerized services with Docker and automated CI/CD deployments via GitHub Actions on AWS.

Software Engineer | Northstar Data | 2020 - 2022
- Developed ETL workflows in Python and SQL processing 5M+ daily records.
- Added automated unit testing with pytest, raising coverage from 55% to 88%.

SKILLS
Python, FastAPI, Django, SQL, PostgreSQL, Redis, Docker, AWS, Git, GitHub Actions, CI/CD, pytest, Linux

EDUCATION
B.S. in Computer Science, State University (2020)
"""

SAMPLE_JD = """Staff / Senior Backend & AI Engineer
We are seeking a Senior Backend Engineer with 4+ years of experience to build our next-generation AI platform.

Responsibilities:
- Design and scale distributed microservices using Python, FastAPI, and PostgreSQL.
- Build LLM and RAG pipelines using LangChain or custom orchestration.
- Deploy and monitor containerized workloads on AWS using Docker and Kubernetes.
- Collaborate closely with product management and frontend engineers in an Agile environment.

Requirements:
- 4+ years of backend software engineering experience with Python and REST API design.
- Strong proficiency with PostgreSQL, Redis, Docker, and CI/CD pipelines.
- Experience with Kubernetes, Terraform, and observability tools (Prometheus, Grafana).
- Familiarity with LLM applications, RAG, or machine learning workflows is a strong plus.
"""

QUICK_PROMPTS = [
    "What skills or keywords am I missing?",
    "How can I rewrite my resume bullets for ATS?",
    "What interview questions should I expect?",
    "Draft a short recruiter pitch for this role.",
]


def _init_state() -> None:
    defaults = {
        "resume_text": "",
        "jd_text": "",
        "analysis": None,
        "messages": [],
        "pending_prompt": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _run_analysis(resume_text: str, jd_text: str) -> None:
    analysis = analyze_resume(resume_text, jd_text)
    st.session_state.resume_text = resume_text
    st.session_state.jd_text = jd_text
    st.session_state.analysis = analysis
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"{analysis.summary_markdown()}\n\n"
                "Ask me anything about your resume match, missing skills, bullet rewrites, or interview prep!"
            ),
            "backend": "Local Analyzer",
        }
    ]


def _handle_user_question(question: str, config: LLMConfig) -> None:
    analysis: AnalysisResult = st.session_state.analysis
    st.session_state.messages.append({"role": "user", "content": question})
    api_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["role"] in {"user", "assistant"}
    ]
    reply, backend = generate_chat_reply(
        messages=api_messages,
        resume_text=st.session_state.resume_text,
        jd_text=st.session_state.jd_text,
        analysis=analysis,
        config=config,
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "backend": backend}
    )


def _sync_streamlit_secrets() -> None:
    """Populate Groq settings from Streamlit Secrets when deployed on Streamlit Cloud."""
    try:
        for key in ("GROQ_API_KEY", "GROQ_MODEL"):
            if not os.environ.get(key) and key in st.secrets:
                value = str(st.secrets[key]).strip()
                if value:
                    os.environ[key] = value
    except Exception:
        # Local runs without a secrets.toml file may raise when accessing st.secrets.
        pass


def _render_sidebar() -> LLMConfig:
    load_env_file()
    _sync_streamlit_secrets()
    with st.sidebar:
        st.header("Chatbot Settings")
        provider = st.selectbox(
            "AI Backend",
            options=["auto", "local", "groq"],
            index=0,
            help=(
                "'auto' uses Groq if GROQ_API_KEY is set in .env / Streamlit Secrets / environment "
                "or pasted below, and falls back to the offline Local Analyzer."
            ),
        )
        api_key = st.text_input(
            "Groq API Key (optional)",
            type="password",
            placeholder="Paste Groq API key (gsk_...)",
            help="Leave blank to use GROQ_API_KEY from .env / Streamlit Secrets or the offline Local Analyzer.",
        )
        model_override = st.text_input(
            "Model Override (optional)",
            placeholder="e.g. openai/gpt-oss-120b",
        )
        if api_key or os.getenv("GROQ_API_KEY"):
            st.success("Groq API key detected.")
        else:
            st.info("No Groq API key set. Paste it in `.env`, Streamlit Secrets, or above, or use Local Analyzer.")
        st.divider()
        if st.button("Reset Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.analysis = None
            st.rerun()
        st.caption(
            "Local scoring always runs on your machine. External LLM calls are only made "
            "when an API key is configured and provider is not 'local'."
        )
    return LLMConfig(
        provider=provider,
        api_key=api_key or None,
        model=model_override.strip() or None,
    )


def _render_analysis_dashboard(analysis: AnalysisResult) -> None:
    st.subheader("Match Breakdown")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Match", f"{analysis.overall_score}%")
    c2.metric("Skills & Keywords", f"{analysis.keyword_score}%")
    c3.metric("Text Similarity", f"{analysis.similarity_score}%")
    c4.metric("Resume Structure", f"{analysis.section_score}%")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Matched Skills**")
        st.success(", ".join(analysis.matched_skills) if analysis.matched_skills else "None detected")
        st.markdown("**Detected Sections**")
        st.write(", ".join(analysis.detected_sections) if analysis.detected_sections else "None detected")
    with col_right:
        st.markdown("**Missing JD Skills**")
        if analysis.missing_skills:
            st.warning(", ".join(analysis.missing_skills))
        else:
            st.info("No missing cataloged skills detected!")
        st.markdown("**Missing High-Signal Keywords**")
        st.write(", ".join(analysis.missing_keywords[:10]) if analysis.missing_keywords else "None")

    if analysis.experience_years_jd is not None or analysis.experience_years_resume is not None:
        exp_resume = f"{analysis.experience_years_resume:g} yrs" if analysis.experience_years_resume is not None else "Not detected"
        exp_jd = f"{analysis.experience_years_jd:g}+ yrs" if analysis.experience_years_jd is not None else "Not specified"
        st.caption(f"Estimated Experience — Resume: **{exp_resume}** | Job Description: **{exp_jd}**")

    with st.expander("Top Actionable Recommendations", expanded=False):
        for rec in analysis.recommendations:
            st.markdown(f"- {rec}")


def main() -> None:
    st.set_page_config(
        page_title="Resume Analyzer Chatbot",
        page_icon="📄",
        layout="wide",
    )
    _init_state()
    config = _render_sidebar()

    st.title("Resume Analyzer & JD Match Chatbot")
    st.caption("Upload your resume (PDF, DOCX, TXT, MD), paste a job description, and chat to optimize your application.")

    if st.button("Load Sample Resume & Job Description"):
        st.session_state.resume_text = SAMPLE_RESUME
        st.session_state.jd_text = SAMPLE_JD
        _run_analysis(SAMPLE_RESUME, SAMPLE_JD)
        st.rerun()

    col_resume, col_jd = st.columns(2)
    uploaded_text = ""
    with col_resume:
        uploaded_file = st.file_uploader(
            "Upload Resume",
            type=["pdf", "docx", "txt", "md"],
            help="Supports text-based PDF, DOCX, TXT, or Markdown resumes.",
        )
        if uploaded_file is not None:
            try:
                uploaded_text = extract_text(uploaded_file.getvalue(), uploaded_file.name)
                st.success(f"Loaded '{uploaded_file.name}' ({len(uploaded_text)} chars)")
            except Exception as exc:
                st.error(str(exc))

        pasted_resume = st.text_area(
            "Or Paste Resume Text",
            value=uploaded_text or st.session_state.resume_text,
            height=220,
            placeholder="Paste your resume text here...",
        )

    with col_jd:
        jd_input = st.text_area(
            "Job Description",
            value=st.session_state.jd_text,
            height=295,
            placeholder="Paste the target job description here...",
        )

    if st.button("Analyze Resume vs JD", type="primary"):
        effective_resume = (uploaded_text or pasted_resume).strip()
        effective_jd = jd_input.strip()
        if not effective_resume:
            st.error("Please upload or paste a resume before analyzing.")
        elif not effective_jd:
            st.error("Please paste a job description before analyzing.")
        else:
            _run_analysis(effective_resume, effective_jd)
            st.rerun()

    analysis: AnalysisResult | None = st.session_state.analysis
    if analysis is None:
        st.info("Upload/paste a resume and job description, then click **Analyze Resume vs JD** (or click **Load Sample Resume & Job Description** above) to start chatting.")
        return

    st.divider()
    _render_analysis_dashboard(analysis)

    st.divider()
    st.subheader("Chat with Resume Assistant")

    prompt_cols = st.columns(len(QUICK_PROMPTS))
    for idx, prompt in enumerate(QUICK_PROMPTS):
        if prompt_cols[idx].button(prompt, key=f"quick_{idx}", use_container_width=True):
            st.session_state.pending_prompt = prompt

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("backend"):
                st.caption(f"Powered by: {msg['backend']}")

    user_input = st.chat_input("Ask about missing skills, bullet rewrites, ATS tips, or interview prep...")
    active_question = user_input or st.session_state.pop("pending_prompt", None)
    if active_question:
        _handle_user_question(active_question, config)
        st.rerun()


if __name__ == "__main__":
    main()
