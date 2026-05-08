import json
import os
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_PATH = os.path.join(BASE_DIR, "data", "study_history.json")

TIME_LABELS = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "evening": "Evening",
}


def _load_history():
    if not os.path.exists(HISTORY_PATH):
        return {"sessions": []}

    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as history_file:
            data = json.load(history_file)
    except (json.JSONDecodeError, OSError):
        return {"sessions": []}

    if not isinstance(data, dict) or "sessions" not in data:
        return {"sessions": []}

    return data


def _save_history(data):
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    data["sessions"] = data.get("sessions", [])[-200:]

    with open(HISTORY_PATH, "w", encoding="utf-8") as history_file:
        json.dump(data, history_file, indent=2)


def _student_key(name, subject):
    return f"{(name or '').strip().lower()}::{(subject or '').strip().lower()}"


def calculate_session_score(quiz_feedback, incomplete_topics, energy_level):
    score_map = {
        "good": 1.0,
        "okay": 0.65,
        "poor": 0.25,
    }
    energy_adjustment = {
        "high": 0.08,
        "medium": 0.0,
        "low": -0.08,
    }

    feedback_values = [
        score_map.get(value, 0.65)
        for value in (quiz_feedback or {}).values()
    ]
    quiz_score = sum(feedback_values) / len(feedback_values) if feedback_values else 0.65
    incomplete_penalty = min(0.3, 0.08 * len(incomplete_topics or []))
    adjusted_score = quiz_score + energy_adjustment.get(energy_level, 0.0) - incomplete_penalty

    return round(max(0.0, min(1.0, adjusted_score)), 3)


def record_study_session(name, subject, study_time, energy_level, quiz_feedback, incomplete_topics):
    normalized_time = study_time if study_time in TIME_LABELS else "evening"
    data = _load_history()
    session_score = calculate_session_score(quiz_feedback, incomplete_topics, energy_level)

    entry = {
        "student_key": _student_key(name, subject),
        "name": name,
        "subject": subject,
        "study_time": normalized_time,
        "energy_level": energy_level,
        "score": session_score,
        "quiz_feedback": quiz_feedback,
        "incomplete_topics": list(incomplete_topics or []),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    data.setdefault("sessions", []).append(entry)
    _save_history(data)
    return entry


def analyze_study_patterns(name, subject, fallback_time):
    normalized_fallback = fallback_time if fallback_time in TIME_LABELS else "evening"
    data = _load_history()
    key = _student_key(name, subject)

    sessions = [
        session for session in data.get("sessions", [])
        if session.get("student_key") == key
    ]

    stats = {}
    for session in sessions:
        study_time = session.get("study_time")
        if study_time not in TIME_LABELS:
            continue

        bucket = stats.setdefault(study_time, {"count": 0, "total": 0.0})
        bucket["count"] += 1
        bucket["total"] += float(session.get("score", 0.0))

    if not stats:
        return {
            "recommended_time": normalized_fallback,
            "recommended_label": TIME_LABELS[normalized_fallback],
            "stats": {},
            "total_sessions": 0,
            "message": "No study-time pattern yet. The app will learn after feedback sessions.",
        }

    averages = {
        study_time: round(bucket["total"] / bucket["count"], 3)
        for study_time, bucket in stats.items()
    }
    recommended_time = max(
        averages,
        key=lambda study_time: (averages[study_time], stats[study_time]["count"]),
    )

    return {
        "recommended_time": recommended_time,
        "recommended_label": TIME_LABELS[recommended_time],
        "stats": {
            study_time: {
                "count": stats[study_time]["count"],
                "average_score": averages[study_time],
                "label": TIME_LABELS[study_time],
            }
            for study_time in stats
        },
        "total_sessions": len(sessions),
        "message": (
            f"Pattern recognition found {TIME_LABELS[recommended_time]} has the best "
            f"average session score so far."
        ),
    }
