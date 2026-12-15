"""LLM grading with a local Ollama model and a deterministic demo fallback."""
from __future__ import annotations

import json
import os
from typing import Any

import requests

CRITERIA = ("correctness", "relevance", "completeness", "clarity")


class JudgeError(RuntimeError):
    """Raised when the judge cannot produce a valid evaluation."""


def build_prompt(question: str, answer: str) -> str:
    """Create a consistent rubric-based grading prompt."""
    return f"""
You are a careful evaluator of student technical answers.
Grade the answer on a 0-5 scale for each criterion:
- correctness: factual and technical accuracy
- relevance: directly addresses the question
- completeness: covers the important parts
- clarity: understandable and well organized

Return ONLY valid JSON with this exact structure:
{{
  "scores": {{"correctness": 0, "relevance": 0, "completeness": 0, "clarity": 0}},
  "overall_score": 0,
  "feedback": "A concise explanation"
}}
The overall_score must be the arithmetic mean of the four criterion scores,
rounded to one decimal place. Scores must be numbers from 0 through 5.

QUESTION:
{question}

STUDENT ANSWER:
{answer}
""".strip()


def evaluate_with_ollama(
    question: str,
    answer: str,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Call Ollama's local chat API and validate the returned JSON."""
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "format": "json",
                "messages": [{"role": "user", "content": build_prompt(question, answer)}],
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload.get("message", {}).get("content", "")
        result = json.loads(content)
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        raise JudgeError(f"Ollama evaluation failed: {exc}") from exc

    scores = result.get("scores", {})
    if not isinstance(scores, dict) or any(key not in scores for key in CRITERIA):
        raise JudgeError("Judge response is missing one or more rubric scores.")
    try:
        clean_scores = {key: float(scores[key]) for key in CRITERIA}
    except (TypeError, ValueError) as exc:
        raise JudgeError("Rubric scores must be numeric.") from exc
    if any(not 0 <= value <= 5 for value in clean_scores.values()):
        raise JudgeError("Rubric scores must be between 0 and 5.")

    overall = round(sum(clean_scores.values()) / len(CRITERIA), 1)
    return {
        "scores": clean_scores,
        "overall_score": overall,
        "feedback": str(result.get("feedback", "")).strip(),
        "model": model,
    }


def demo_evaluation(question: str, answer: str) -> dict[str, Any]:
    """Return an explicit illustrative result when no model is configured.

    This is not an AI prediction. It exists to make the dashboard demonstrable
    without requiring a local model download.
    """
    del question, answer
    scores = {"correctness": 4.0, "relevance": 5.0, "completeness": 3.0, "clarity": 4.0}
    return {
        "scores": scores,
        "overall_score": round(sum(scores.values()) / len(CRITERIA), 1),
        "feedback": "Illustrative demo output. Connect Ollama for an actual model grade.",
        "model": "DEMO (not an LLM)",
    }
