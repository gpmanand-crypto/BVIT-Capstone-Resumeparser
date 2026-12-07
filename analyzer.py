"""Local NLP resume-vs-job-description analyzer and offline chatbot responder."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime


STOP_WORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "also",
    "am", "an", "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "etc", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "per", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "you", "your", "yours", "yourself", "yourselves",
    # Common job-posting filler words
    "ability", "applicant", "applicants", "apply", "based", "benefits",
    "candidate", "candidates", "company", "competitive", "create", "day",
    "demonstrated", "description", "duties", "eager", "employment", "equal",
    "excellent", "experience", "experienced", "fast", "full", "good", "great",
    "help", "ideal", "including", "individual", "job", "join", "knowledge",
    "looking", "make", "may", "must", "need", "new", "opportunity", "paced",
    "part", "people", "position", "preferred", "proven", "qualifications",
    "qualified", "require", "required", "requirements", "responsibilities",
    "responsibility", "responsible", "role", "seeking", "skills", "strong",
    "successful", "support", "team", "teams", "time", "using", "various",
    "well", "work", "working", "would", "year", "years",
}

SKILL_CATALOG: tuple[str, ...] = (
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "sql", "bash",
    "powershell", "html", "css",
    # Web / Backend / Frameworks
    "react", "next.js", "angular", "vue", "node.js", "express", "django",
    "flask", "fastapi", "spring boot", "spring", ".net", "asp.net", "graphql",
    "rest api", "microservices", "streamlit", "gradio",
    # Data / AI / ML
    "machine learning", "deep learning", "nlp", "natural language processing",
    "llm", "generative ai", "rag", "langchain", "pytorch", "tensorflow",
    "scikit-learn", "pandas", "numpy", "spark", "airflow", "dbt", "etl",
    "data analysis", "data engineering", "statistics", "a/b testing",
    "tableau", "power bi", "excel",
    # Databases
    "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis",
    "elasticsearch", "snowflake", "bigquery", "redshift", "dynamodb",
    # Cloud / DevOps
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
    "ansible", "jenkins", "github actions", "ci/cd", "linux", "git",
    "prometheus", "grafana", "datadog",
    # Practices & Product
    "agile", "scrum", "jira", "unit testing", "pytest", "selenium",
    "playwright", "system design", "security", "oauth", "product management",
    "stakeholder management", "project management", "communication",
    "leadership",
)

SECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "Summary / Profile": ("summary", "profile", "objective", "about me"),
    "Experience": ("experience", "employment", "work history", "career"),
    "Skills": ("skills", "technical skills", "competencies", "tech stack"),
    "Education": ("education", "academic", "university", "degree"),
    "Projects / Certifications": ("projects", "certifications", "certificates", "awards"),
}


@dataclass
class AnalysisResult:
    """Structured resume vs job description match analysis."""

    overall_score: int
    keyword_score: int
    similarity_score: int
    section_score: int
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    detected_sections: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    has_quantified_impact: bool = False
    experience_years_resume: float | None = None
    experience_years_jd: float | None = None
    recommendations: list[str] = field(default_factory=list)

    def summary_markdown(self) -> str:
        """Render a concise markdown summary of the analysis."""
        lines = [
            f"### Match Overview — **{self.overall_score}%**",
            (
                f"- **Skills & Keyword Match:** {self.keyword_score}%\n"
                f"- **Text Similarity:** {self.similarity_score}%\n"
                f"- **Resume Structure:** {self.section_score}%"
            ),
        ]
        if self.matched_skills:
            lines.append(f"- **Matched Skills ({len(self.matched_skills)}):** {', '.join(self.matched_skills)}")
        if self.missing_skills:
            lines.append(f"- **Missing JD Skills ({len(self.missing_skills)}):** {', '.join(self.missing_skills)}")
        if self.missing_keywords:
            lines.append(f"- **Important Missing Keywords:** {', '.join(self.missing_keywords[:10])}")
        if self.recommendations:
            lines.append("**Top Recommendations:**")
            lines.extend(f"- {rec}" for rec in self.recommendations)
        return "\n".join(lines)


def _skill_pattern(skill: str) -> re.Pattern[str]:
    escaped = re.escape(skill)
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


_SKILL_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (skill, _skill_pattern(skill)) for skill in SKILL_CATALOG
)


def extract_skills(text: str) -> list[str]:
    """Return canonical skills from SKILL_CATALOG found in text."""
    return [skill for skill, pattern in _SKILL_REGEXES if pattern.search(text)]


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z][a-z0-9+#.-]{1,}", text.lower())
    cleaned: list[str] = []
    for token in tokens:
        token = token.strip(".-")
        if len(token) >= 2 and token not in STOP_WORDS and not token.isdigit():
            cleaned.append(token)
    return cleaned


def _cosine_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    common = set(counts_a) & set(counts_b)
    dot = sum(counts_a[t] * counts_b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in counts_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counts_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _detect_sections(resume_text: str) -> tuple[list[str], list[str]]:
    lower = resume_text.lower()
    detected: list[str] = []
    missing: list[str] = []
    for section_name, keywords in SECTION_PATTERNS.items():
        found = any(
            re.search(rf"(?m)^[^\w\n]*{re.escape(kw)}\b|\b{re.escape(kw)}\s*:", lower)
            for kw in keywords
        )
        if found:
            detected.append(section_name)
        else:
            missing.append(section_name)
    return detected, missing


def _extract_jd_years(jd_text: str) -> float | None:
    matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+|industry\s+|professional\s+)?experience",
        jd_text,
        re.IGNORECASE,
    )
    if not matches:
        matches = re.findall(r"(?:minimum|at\s+least)\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", jd_text, re.IGNORECASE)
    if not matches:
        return None
    return max(float(m) for m in matches)


def _extract_resume_years(resume_text: str) -> float | None:
    explicit = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience",
        resume_text,
        re.IGNORECASE,
    )
    if explicit:
        return max(float(m) for m in explicit)

    current_year = datetime.now().year
    ranges = re.findall(
        r"\b(19\d{2}|20\d{2})\s*[-–—to]+\s*(present|current|19\d{2}|20\d{2})\b",
        resume_text,
        re.IGNORECASE,
    )
    if not ranges:
        return None
    total = 0
    for start_str, end_str in ranges:
        start_y = int(start_str)
        end_y = current_year if end_str.lower() in {"present", "current"} else int(end_str)
        if 1970 <= start_y <= end_y <= current_year + 1:
            total += max(1, end_y - start_y)
    return float(min(total, 45)) if total > 0 else None


def _has_quantified_impact(resume_text: str) -> bool:
    return bool(re.search(r"(\d+%|\$\d+|\b\d+[kKmMbB]\+?\b|\b\d+\+?\s*(?:users|customers|clients|ms|hours|days))", resume_text))


def _build_recommendations(
    missing_skills: list[str],
    missing_keywords: list[str],
    missing_sections: list[str],
    has_metrics: bool,
    resume_years: float | None,
    jd_years: float | None,
) -> list[str]:
    recs: list[str] = []
    if missing_skills:
        top_skills = ", ".join(missing_skills[:6])
        recs.append(f"Highlight experience with missing JD skills (only if accurate): {top_skills}.")
    if missing_keywords:
        top_kw = ", ".join(missing_keywords[:6])
        recs.append(f"Incorporate relevant job description terminology naturally: {top_kw}.")
    if not has_metrics:
        recs.append("Add quantified achievements (e.g., percentages, latency reductions, revenue, or scale metrics) to experience bullets.")
    if missing_sections:
        recs.append(f"Consider adding clear section headings for: {', '.join(missing_sections)}.")
    if jd_years is not None and resume_years is not None and resume_years < jd_years:
        recs.append(
            f"The JD asks for ~{jd_years:g} years of experience while your resume reflects ~{resume_years:g}; "
            "emphasize depth of ownership, complex projects, and measurable outcomes."
        )
    if not recs:
        recs.append("Strong alignment overall—tailor your top summary and first 2–3 bullets per role to mirror the JD's top priorities.")
    return recs


def analyze_resume(resume_text: str, jd_text: str) -> AnalysisResult:
    """Analyze a resume against a job description using local NLP heuristics."""
    if not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    resume_skill_set = set(resume_skills)

    matched_skills = [s for s in jd_skills if s in resume_skill_set]
    missing_skills = [s for s in jd_skills if s not in resume_skill_set]

    resume_tokens = _tokenize(resume_text)
    jd_tokens = _tokenize(jd_text)
    resume_token_set = set(resume_tokens)

    jd_counts = Counter(jd_tokens)
    top_jd_terms = [term for term, _ in jd_counts.most_common(25)]
    matched_keywords = [t for t in top_jd_terms if t in resume_token_set][:12]
    missing_keywords = [t for t in top_jd_terms if t not in resume_token_set][:12]

    # Keyword / skill score
    if jd_skills:
        skill_ratio = len(matched_skills) / len(jd_skills)
        term_ratio = len(matched_keywords) / max(1, min(len(top_jd_terms), 12))
        keyword_score = round((0.7 * skill_ratio + 0.3 * term_ratio) * 100)
    else:
        term_ratio = len(matched_keywords) / max(1, len(top_jd_terms))
        keyword_score = round(term_ratio * 100)

    similarity_score = round(min(1.0, _cosine_similarity(resume_tokens, jd_tokens) * 1.35) * 100)

    detected_sections, missing_sections = _detect_sections(resume_text)
    has_metrics = _has_quantified_impact(resume_text)
    section_ratio = len(detected_sections) / len(SECTION_PATTERNS)
    section_score = round((0.8 * section_ratio + (0.2 if has_metrics else 0.0)) * 100)

    overall_score = max(
        0,
        min(100, round(0.50 * keyword_score + 0.30 * similarity_score + 0.20 * section_score)),
    )

    resume_years = _extract_resume_years(resume_text)
    jd_years = _extract_jd_years(jd_text)
    recommendations = _build_recommendations(
        missing_skills=missing_skills,
        missing_keywords=missing_keywords,
        missing_sections=missing_sections,
        has_metrics=has_metrics,
        resume_years=resume_years,
        jd_years=jd_years,
    )

    return AnalysisResult(
        overall_score=overall_score,
        keyword_score=keyword_score,
        similarity_score=similarity_score,
        section_score=section_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        detected_sections=detected_sections,
        missing_sections=missing_sections,
        has_quantified_impact=has_metrics,
        experience_years_resume=resume_years,
        experience_years_jd=jd_years,
        recommendations=recommendations,
    )


def generate_local_reply(
    question: str,
    resume_text: str,
    jd_text: str,
    analysis: AnalysisResult,
) -> str:
    """Generate a deterministic, context-aware reply without an external LLM."""
    q = question.lower().strip()

    if any(word in q for word in ("missing", "gap", "lack", "weak", "keyword", "skill")):
        lines = ["### Skill & Keyword Gaps"]
        if analysis.missing_skills:
            lines.append(f"**Missing JD Skills:** {', '.join(analysis.missing_skills)}")
        else:
            lines.append("All cataloged technical/role skills found in the JD are already present in your resume.")
        if analysis.missing_keywords:
            lines.append(f"**Missing High-Frequency JD Terms:** {', '.join(analysis.missing_keywords[:10])}")
        if analysis.matched_skills:
            lines.append(f"**Already Matched:** {', '.join(analysis.matched_skills)}")
        lines.append("\n*Tip: Only add skills you genuinely have, and show where you used them in your Experience or Projects bullets.*")
        return "\n\n".join(lines)

    if any(word in q for word in ("score", "match", "fit", "rating", "overview", "summary", "strength")):
        return analysis.summary_markdown()

    if any(word in q for word in ("rewrite", "bullet", "improve", "tailor", "optimize", "ats")):
        focus_skills = analysis.missing_skills[:4] or analysis.matched_skills[:4] or analysis.missing_keywords[:4]
        skills_str = ", ".join(focus_skills) if focus_skills else "the role's core requirements"
        lines = [
            "### Tailoring & Rewrite Suggestions",
            f"**1. Target Summary:** Open with a 2–3 line summary mirroring the target role and highlighting `{skills_str}`.",
            "**2. Action + Impact Bullet Formula:** `[Strong Verb] + [What you built/owned] + [Tools/Skills] + [Measurable Result]`",
            f"   - *Example template:* `Designed and deployed <system/feature> using {skills_str}, reducing <latency/manual effort> by <X>% for <Y> users.`",
        ]
        if not analysis.has_quantified_impact:
            lines.append("**3. Add Metrics:** Your resume currently has few quantified metrics—add numbers (`%`, `$`, time saved, scale) to at least 3–5 bullets.")
        if analysis.missing_sections:
            lines.append(f"**4. ATS Headings:** Add standard headings for {', '.join(analysis.missing_sections)}.")
        return "\n\n".join(lines)

    if any(word in q for word in ("interview", "question", "prep", "prepare")):
        topics = (analysis.missing_skills[:3] + analysis.matched_skills[:3]) or analysis.matched_keywords[:4]
        lines = ["### Likely Interview Questions Based on This JD"]
        for idx, topic in enumerate(topics[:5], start=1):
            is_gap = topic in analysis.missing_skills
            note = " *(gap area — prepare transferable examples)*" if is_gap else " *(strength area — prepare deep-dive metrics)*"
            lines.append(f"{idx}. Tell me about a challenging project where you applied **{topic}** and how you measured success.{note}")
        if len(lines) == 1:
            lines.append("1. Walk me through your most impactful project relevant to this job description.")
        return "\n\n".join(lines)

    if any(word in q for word in ("cover letter", "pitch", "intro", "headline")):
        matched = ", ".join(analysis.matched_skills[:5]) or "relevant technical and cross-functional skills"
        gap_note = f" while actively expanding into {', '.join(analysis.missing_skills[:2])}" if analysis.missing_skills else ""
        return (
            "### Draft Intro / Recruiter Pitch\n\n"
            f"> I am excited to apply for this role. My background aligns strongly with your requirements in **{matched}**"
            f"{gap_note}. In my previous work, I focused on delivering measurable impact and collaborating across teams "
            "to ship reliable solutions. I would welcome the chance to discuss how my experience maps to your team's goals."
        )

    # Default comprehensive response
    return (
        f"{analysis.summary_markdown()}\n\n"
        "---\n"
        "**Ask me follow-up questions such as:**\n"
        "- *\"What skills or keywords am I missing?\"*\n"
        "- *\"How can I rewrite my resume bullets for ATS?\"*\n"
        "- *\"What interview questions should I expect?\"*\n"
        "- *\"Write a short recruiter pitch for this role.\"*"
    )
