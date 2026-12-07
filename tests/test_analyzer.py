"""Unit tests for the resume analyzer chatbot package."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
import pytest

try:
    from resume_analyzer import llm as llm_module
    from resume_analyzer.analyzer import analyze_resume, extract_skills, generate_local_reply
    from resume_analyzer.llm import LLMConfig, _resolve_provider_and_key, generate_chat_reply, load_env_file
    from resume_analyzer.parser import extract_text
except ModuleNotFoundError:
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    import llm as llm_module
    from analyzer import analyze_resume, extract_skills, generate_local_reply
    from llm import LLMConfig, _resolve_provider_and_key, generate_chat_reply, load_env_file
    from parser import extract_text


SAMPLE_RESUME = """Jordan Lee
SUMMARY
Software engineer with 4+ years of experience in Python, FastAPI, PostgreSQL, and Docker.

EXPERIENCE
Backend Engineer | CloudCo | 2022 - Present
- Built REST API services in Python and FastAPI, cutting latency by 35%.
- Managed PostgreSQL databases and Docker deployments with CI/CD.

SKILLS
Python, FastAPI, SQL, PostgreSQL, Docker, CI/CD, Git

EDUCATION
B.S. Computer Science
"""

SAMPLE_JD = """Senior Python Backend Engineer
Requirements:
- 5+ years of experience building scalable backend services in Python and FastAPI.
- Strong SQL, PostgreSQL, Docker, Kubernetes, and AWS experience.
- Experience with Redis and Terraform is a plus.
"""


def test_extract_text_plain_and_invalid() -> None:
    content = b"Jane Doe\n\nPython   Developer\n"
    assert extract_text(content, "resume.txt") == "Jane Doe\n\nPython Developer"

    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(b"hello", "resume.rtf")

    with pytest.raises(ValueError, match="empty"):
        extract_text(b"", "resume.txt")


def test_extract_text_docx_paragraphs_and_tables() -> None:
    from docx import Document

    doc = Document()
    doc.add_paragraph("Taylor Kim")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Python"
    table.cell(0, 1).text = "AWS"
    buf = io.BytesIO()
    doc.save(buf)

    extracted = extract_text(buf.getvalue(), "resume.docx")
    assert "Taylor Kim" in extracted
    assert "Python | AWS" in extracted


def test_extract_skills_special_tokens() -> None:
    text = "Built services in C++, .NET, Node.js, and scikit-learn with CI/CD pipelines."
    skills = set(extract_skills(text))
    assert {"c++", ".net", "node.js", "scikit-learn", "ci/cd"}.issubset(skills)


def test_analyze_resume_scores_and_gaps() -> None:
    result = analyze_resume(SAMPLE_RESUME, SAMPLE_JD)
    assert 0 <= result.overall_score <= 100
    assert "python" in result.matched_skills
    assert "fastapi" in result.matched_skills
    assert "kubernetes" in result.missing_skills
    assert "aws" in result.missing_skills
    assert "Experience" in result.detected_sections
    assert result.has_quantified_impact is True
    assert result.experience_years_resume == 4.0
    assert result.experience_years_jd == 5.0


def test_analyze_resume_requires_non_empty_inputs() -> None:
    with pytest.raises(ValueError):
        analyze_resume("   ", SAMPLE_JD)
    with pytest.raises(ValueError):
        analyze_resume(SAMPLE_RESUME, "")


def test_local_reply_intents() -> None:
    analysis = analyze_resume(SAMPLE_RESUME, SAMPLE_JD)
    gaps_reply = generate_local_reply("What skills am I missing?", SAMPLE_RESUME, SAMPLE_JD, analysis)
    assert "kubernetes" in gaps_reply.lower()

    rewrite_reply = generate_local_reply("How can I rewrite bullets for ATS?", SAMPLE_RESUME, SAMPLE_JD, analysis)
    assert "Action + Impact" in rewrite_reply

    interview_reply = generate_local_reply("What interview questions should I expect?", SAMPLE_RESUME, SAMPLE_JD, analysis)
    assert "Interview Questions" in interview_reply

    pitch_reply = generate_local_reply("Draft a cover letter pitch", SAMPLE_RESUME, SAMPLE_JD, analysis)
    assert "Recruiter Pitch" in pitch_reply


def test_llm_provider_resolution_and_local_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert _resolve_provider_and_key(LLMConfig(provider="auto")) == ("local", None)
    assert _resolve_provider_and_key(LLMConfig(provider="auto", api_key="gsk_test123")) == ("groq", "gsk_test123")
    assert _resolve_provider_and_key(LLMConfig(provider="local", api_key="gsk_test123")) == ("local", None)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_env123")
    assert _resolve_provider_and_key(LLMConfig(provider="auto")) == ("groq", "gsk_env123")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    analysis = analyze_resume(SAMPLE_RESUME, SAMPLE_JD)
    reply, backend = generate_chat_reply(
        messages=[{"role": "user", "content": "What skills am I missing?"}],
        resume_text=SAMPLE_RESUME,
        jd_text=SAMPLE_JD,
        analysis=analysis,
        config=LLMConfig(provider="auto"),
    )
    assert backend == "Local Analyzer"
    assert "kubernetes" in reply.lower()


def test_llm_groq_success_and_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    analysis = analyze_resume(SAMPLE_RESUME, SAMPLE_JD)

    monkeypatch.setattr(llm_module, "_call_groq", lambda *args, **kwargs: "Tailored Groq coaching")
    reply, backend = generate_chat_reply(
        messages=[{"role": "user", "content": "How can I improve?"}],
        resume_text=SAMPLE_RESUME,
        jd_text=SAMPLE_JD,
        analysis=analysis,
        config=LLMConfig(provider="groq", api_key="gsk_fake"),
    )
    assert backend == "Groq (openai/gpt-oss-120b)"
    assert reply == "Tailored Groq coaching"

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated network error")

    monkeypatch.setattr(llm_module, "_call_groq", _boom)
    reply, backend = generate_chat_reply(
        messages=[{"role": "user", "content": "What is my match score?"}],
        resume_text=SAMPLE_RESUME,
        jd_text=SAMPLE_JD,
        analysis=analysis,
        config=LLMConfig(provider="groq", api_key="gsk_fake"),
    )
    assert backend == "Local Analyzer (fallback from groq)"
    assert "simulated network error" in reply
    assert "Match Overview" in reply


def test_load_env_file_handles_empty_and_populated_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=\n", encoding="utf-8")
    assert load_env_file(env_file) is True
    assert "GROQ_API_KEY" not in os.environ

    env_file.write_text("GROQ_API_KEY=gsk_from_dotenv\nGROQ_MODEL=openai/gpt-oss-20b\n", encoding="utf-8")
    assert load_env_file(env_file) is True
    assert os.environ["GROQ_API_KEY"] == "gsk_from_dotenv"
    assert os.environ["GROQ_MODEL"] == "openai/gpt-oss-20b"


def test_sync_streamlit_secrets_populates_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    try:
        from resume_analyzer import app as app_module
    except ModuleNotFoundError:
        import app as app_module

    monkeypatch.setattr(
        app_module.st,
        "secrets",
        {"GROQ_API_KEY": "gsk_from_st_secrets", "GROQ_MODEL": "openai/gpt-oss-120b"},
    )
    app_module._sync_streamlit_secrets()
    assert os.environ["GROQ_API_KEY"] == "gsk_from_st_secrets"
    assert os.environ["GROQ_MODEL"] == "openai/gpt-oss-120b"
