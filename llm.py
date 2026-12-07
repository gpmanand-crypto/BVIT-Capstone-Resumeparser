"""Hybrid LLM chat backend supporting Groq and local fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

try:
    from .analyzer import AnalysisResult, generate_local_reply
except ImportError:
    from analyzer import AnalysisResult, generate_local_reply


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
MAX_CONTEXT_CHARS = 12000


def load_env_file(env_path: Path | None = None) -> bool:
    """Load non-empty variables from a .env file without overriding active env vars."""
    target = env_path or DEFAULT_ENV_PATH
    if not target.is_file():
        return False
    for key, value in dotenv_values(target).items():
        if value and not os.environ.get(key):
            os.environ[key] = value
    return True


@dataclass
class LLMConfig:
    """Configuration for choosing the chat backend."""

    provider: str = "auto"  # "auto" | "groq" | "local"
    api_key: str | None = None
    model: str | None = None


def build_system_prompt(
    resume_text: str,
    jd_text: str,
    analysis: AnalysisResult,
) -> str:
    """Build a grounded system prompt containing resume, JD, and local metrics."""
    resume_snippet = resume_text[:MAX_CONTEXT_CHARS]
    jd_snippet = jd_text[:MAX_CONTEXT_CHARS]
    return (
        "You are an expert technical recruiter and career coach helping a candidate "
        "evaluate and tailor their resume against a specific job description.\n\n"
        "Guidelines:\n"
        "- Be honest, specific, and grounded strictly in the resume and job description below.\n"
        "- Never fabricate skills, roles, or metrics the candidate does not have; if suggesting "
        "edits for missing skills, frame them as conditional ('if you have experience with X...').\n"
        "- Give concrete, actionable bullet rewrites and clear next steps.\n\n"
        f"=== DETERMINISTIC ANALYSIS ===\n"
        f"Overall Score: {analysis.overall_score}%\n"
        f"Skills/Keyword Score: {analysis.keyword_score}%\n"
        f"Text Similarity Score: {analysis.similarity_score}%\n"
        f"Resume Structure Score: {analysis.section_score}%\n"
        f"Matched Skills: {', '.join(analysis.matched_skills) or 'None'}\n"
        f"Missing JD Skills: {', '.join(analysis.missing_skills) or 'None'}\n"
        f"Missing Keywords: {', '.join(analysis.missing_keywords) or 'None'}\n"
        f"Detected Sections: {', '.join(analysis.detected_sections) or 'None'}\n"
        f"Missing Sections: {', '.join(analysis.missing_sections) or 'None'}\n\n"
        f"=== JOB DESCRIPTION ===\n{jd_snippet}\n\n"
        f"=== CANDIDATE RESUME ===\n{resume_snippet}\n"
    )


def _resolve_provider_and_key(config: LLMConfig) -> tuple[str, str | None]:
    provider = (config.provider or "auto").lower().strip()
    explicit_key = config.api_key.strip() if config.api_key else None
    groq_env = os.getenv("GROQ_API_KEY")

    if provider == "local":
        return "local", None

    key = explicit_key or groq_env
    if provider in {"auto", "groq"} and key:
        return "groq", key
    return "local", None


def _call_groq(
    messages: list[dict[str, str]],
    system_prompt: str,
    api_key: str,
    model_name: str,
) -> str:
    from groq import Groq

    client = Groq(api_key=api_key)
    chat_messages = [{"role": "system", "content": system_prompt}] + [
        {"role": msg["role"], "content": msg["content"]} for msg in messages
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=chat_messages,
        temperature=0.3,
    )
    text = response.choices[0].message.content
    if not text:
        raise RuntimeError("Groq returned an empty response.")
    return text.strip()


def generate_chat_reply(
    messages: list[dict[str, str]],
    resume_text: str,
    jd_text: str,
    analysis: AnalysisResult,
    config: LLMConfig | None = None,
) -> tuple[str, str]:
    """Generate a chat response using Groq or the local fallback.

    Returns a tuple of ``(reply_markdown, backend_label)``.
    """
    cfg = config or LLMConfig()
    latest_question = messages[-1]["content"] if messages else "overview"
    provider, key = _resolve_provider_and_key(cfg)

    if provider == "local" or not key:
        reply = generate_local_reply(latest_question, resume_text, jd_text, analysis)
        return reply, "Local Analyzer"

    system_prompt = build_system_prompt(resume_text, jd_text, analysis)
    try:
        model = cfg.model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        return _call_groq(messages, system_prompt, key, model), f"Groq ({model})"
    except Exception as exc:
        fallback = generate_local_reply(latest_question, resume_text, jd_text, analysis)
        notice = (
            f"> **Note:** `{provider}` request failed (`{exc}`). "
            "Showing offline analysis instead.\n\n"
        )
        return notice + fallback, f"Local Analyzer (fallback from {provider})"
