import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_OPENAI_MODEL = "gpt-5.2"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, ".env")


STOPWORDS = {
    "about", "above", "after", "again", "against", "also", "because", "before",
    "being", "between", "both", "could", "during", "each", "from", "have",
    "into", "itself", "more", "most", "other", "over", "same", "should",
    "such", "than", "that", "their", "then", "there", "these", "they",
    "this", "through", "under", "using", "very", "were", "what", "when",
    "where", "which", "while", "with", "would", "your", "and", "are",
    "for", "not", "the", "you", "can", "will", "was", "has", "had",
    "all", "any", "may", "use", "used", "uses", "how", "why", "a", "an",
    "in", "on", "of", "to", "is", "it", "as", "by", "or", "if", "so",
}


def _words(text):
    return re.findall(r"[A-Za-z][A-Za-z0-9_-]*", (text or "").lower())


def _keywords(text, max_terms=10):
    candidates = [
        word for word in _words(text)
        if len(word) > 3 and word not in STOPWORDS
    ]
    return [word for word, _ in Counter(candidates).most_common(max_terms)]


def _relevant_material(topic, question, source_text, limit=3):
    if not source_text:
        return ""

    topic_terms = set(_words(topic))
    question_terms = set(_keywords(question, max_terms=8))
    search_terms = topic_terms | question_terms
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", source_text))
        if sentence.strip()
    ]
    ranked = sorted(
        sentences,
        key=lambda sentence: len(set(_words(sentence)) & search_terms),
        reverse=True,
    )
    return " ".join(ranked[:limit])


def _rating_from_score(score):
    if score >= 72:
        return "good", "Good"
    if score >= 42:
        return "okay", "Okay"
    return "poor", "Needs work"


def _config_value(name, default=""):
    env_value = os.getenv(name)
    if env_value:
        return env_value.strip()

    if not os.path.exists(ENV_PATH):
        return default

    try:
        with open(ENV_PATH, "r", encoding="utf-8") as env_file:
            for line in env_file:
                clean_line = line.strip()
                if not clean_line or clean_line.startswith("#") or "=" not in clean_line:
                    continue

                key, value = clean_line.split("=", 1)
                if key.strip() == name:
                    return value.strip().strip('"').strip("'")
    except OSError:
        return default

    return default


def _extract_response_text(response_data):
    if response_data.get("output_text"):
        return response_data["output_text"]

    text_parts = []
    for item in response_data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                text_parts.append(content.get("text", ""))

    return "\n".join(part for part in text_parts if part).strip()


def _normalize_llm_result(raw_result):
    rating = str(raw_result.get("rating", "okay")).lower()
    if rating not in {"good", "okay", "poor"}:
        rating = "okay"

    labels = {
        "good": "Good",
        "okay": "Okay",
        "poor": "Needs work",
    }

    try:
        score = int(raw_result.get("score", 55))
    except (TypeError, ValueError):
        score = 55
    score = max(0, min(100, score))

    feedback = str(raw_result.get("feedback", "")).strip()
    if not feedback:
        feedback = "The external LLM evaluated this answer but did not return detailed feedback."

    return {
        "rating": rating,
        "label": labels[rating],
        "score": score,
        "feedback": feedback,
        "evaluator": "external_llm",
    }


def _openai_evaluate_answer(topic, question, answer, source_text=""):
    api_key = _config_value("OPENAI_API_KEY")
    if not api_key:
        return None

    model = _config_value("OPENAI_MODEL", DEFAULT_OPENAI_MODEL) or DEFAULT_OPENAI_MODEL
    rubric_material = _relevant_material(topic, question, source_text)
    request_body = {
        "model": model,
        "instructions": (
            "You are a fair study tutor grading a student's short written answer. "
            "Judge understanding, not grammar. Be encouraging but honest. "
            "Return only JSON that matches the schema."
        ),
        "input": json.dumps({
            "topic": topic,
            "question": question,
            "student_answer": answer,
            "lecture_material": rubric_material,
            "grading_scale": {
                "good": "Correct or mostly correct with clear reasoning/detail.",
                "okay": "Partially correct, shows some understanding, but missing important detail.",
                "poor": "Incorrect, too vague, or not enough evidence of understanding.",
            },
        }),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "quiz_answer_evaluation",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "rating": {
                            "type": "string",
                            "enum": ["good", "okay", "poor"],
                        },
                        "score": {
                            "type": "integer",
                        },
                        "feedback": {
                            "type": "string",
                            "description": "One or two concise sentences for the student.",
                        },
                    },
                    "required": ["rating", "score", "feedback"],
                },
            }
        },
        "max_output_tokens": 180,
    }

    request = urllib.request.Request(
        OPENAI_RESPONSES_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        response_text = _extract_response_text(response_data)
        return _normalize_llm_result(json.loads(response_text))
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, KeyError, TypeError):
        return None


def _local_evaluate_answer(topic, question, answer, source_text=""):
    """
    The evaluator uses the question, topic, and lecture material as a rubric.
    It returns the same good/okay/poor labels the adaptive planner already uses.
    """
    clean_answer = (answer or "").strip()
    answer_words = _words(clean_answer)
    if len(answer_words) < 5:
        return {
            "rating": "poor",
            "label": "Needs work",
            "score": 20,
            "feedback": "The answer is too short to show understanding. Add a definition, reasoning, or an example.",
            "evaluator": "local_fallback",
        }

    rubric_text = " ".join([
        topic or "",
        question or "",
        _relevant_material(topic, question, source_text),
    ])
    rubric_terms = set(_keywords(rubric_text, max_terms=12))
    answer_terms = set(_keywords(clean_answer, max_terms=18))

    overlap = len(rubric_terms & answer_terms)
    possible_overlap = max(1, min(len(rubric_terms), 8))
    overlap_score = min(45, int((overlap / possible_overlap) * 45))

    length_score = min(25, len(answer_words) * 2)
    explanation_markers = {"because", "example", "therefore", "means", "shows", "step", "rule", "formula"}
    explanation_score = 15 if explanation_markers & set(answer_words) else 0
    topic_score = 15 if set(_words(topic)) & set(answer_words) else 0

    score = min(100, overlap_score + length_score + explanation_score + topic_score)
    rating, label = _rating_from_score(score)

    if rating == "good":
        feedback = "Strong answer. It includes enough detail and connects well to the question."
    elif rating == "okay":
        missing_terms = sorted(rubric_terms - answer_terms)[:3]
        if missing_terms:
            feedback = f"Mostly okay. To improve it, mention: {', '.join(missing_terms)}."
        else:
            feedback = "Mostly okay. Add one clearer example or one more reasoning step."
    else:
        feedback = "This needs more work. Try explaining the idea in your own words and include one key term or example."

    return {
        "rating": rating,
        "label": label,
        "score": score,
        "feedback": feedback,
        "evaluator": "local_fallback",
    }


def evaluate_answer(topic, question, answer, source_text=""):
    """
    Grades a free-text student answer.

    If OPENAI_API_KEY is configured, the answer is graded by an external OpenAI
    LLM through the Responses API. If the key is missing or the API call fails,
    the app uses the local fallback so the quiz flow still works.
    """
    clean_answer = (answer or "").strip()
    if len(_words(clean_answer)) >= 2:
        llm_result = _openai_evaluate_answer(topic, question, clean_answer, source_text)
        if llm_result:
            return llm_result

    return _local_evaluate_answer(topic, question, clean_answer, source_text)
