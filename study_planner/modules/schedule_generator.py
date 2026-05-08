from datetime import datetime, timedelta

# Higher weight means the topic gets more study time.
DIFFICULTY_WEIGHTS = {
    "dont_know": 4,
    "struggling": 3,
    "okay": 2,
    "good": 1,
}

# Risk changes the review-day intensity without creating impossible extra hours.
RISK_REVIEW_LOAD = {
    "High": 1.0,
    "Medium": 0.85,
    "Low": 0.7,
}

TIME_LABELS = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "evening": "Evening",
}


def _coerce_start_date(start_date):
    if start_date is None:
        base_date = datetime.today()
    elif isinstance(start_date, datetime):
        base_date = start_date
    else:
        base_date = datetime.strptime(str(start_date), "%Y-%m-%d")

    return base_date.replace(hour=0, minute=0, second=0, microsecond=0)


def _priority_score(topic, adaptive_profile):
    if not adaptive_profile:
        return DIFFICULTY_WEIGHTS.get(topic.get("difficulty"), 2)

    scores = adaptive_profile.get("priority_scores", {})
    return scores.get(topic.get("name"), DIFFICULTY_WEIGHTS.get(topic.get("difficulty"), 2))


def _sort_topics(topics, adaptive_profile):
    if not adaptive_profile:
        return list(topics)

    order = adaptive_profile.get("topic_order", "priority_first")

    if order == "easy_first":
        return sorted(
            topics,
            key=lambda t: (
                DIFFICULTY_WEIGHTS.get(t.get("difficulty"), 2),
                -_priority_score(t, adaptive_profile),
                t.get("name", "").lower(),
            ),
        )

    if order == "hard_first":
        return sorted(
            topics,
            key=lambda t: (
                -DIFFICULTY_WEIGHTS.get(t.get("difficulty"), 2),
                -_priority_score(t, adaptive_profile),
                t.get("name", "").lower(),
            ),
        )

    return sorted(
        topics,
        key=lambda t: (
            -_priority_score(t, adaptive_profile),
            -DIFFICULTY_WEIGHTS.get(t.get("difficulty"), 2),
            t.get("name", "").lower(),
        ),
    )


def _topic_weight(topic, adaptive_profile):
    base_weight = DIFFICULTY_WEIGHTS.get(topic.get("difficulty"), 2)
    if not adaptive_profile:
        return base_weight

    priority_boosts = adaptive_profile.get("priority_boosts", {})
    return max(1, base_weight + priority_boosts.get(topic.get("name"), 0))


def _deadline_label(deadline_type):
    if deadline_type == "assignment":
        return "Assignment Due"
    if deadline_type == "quiz":
        return "Quiz"
    return "Exam"


def _time_label(study_time):
    return TIME_LABELS.get(study_time, TIME_LABELS["evening"])


def _review_topic_label(topics, adaptive_profile):
    ordered_topics = _sort_topics(topics, adaptive_profile)
    focus_topics = [t["name"] for t in ordered_topics if t.get("difficulty") != "good"]

    if not focus_topics:
        focus_topics = [t["name"] for t in ordered_topics]

    visible_topics = focus_topics[:4]
    label = ", ".join(visible_topics)
    remaining_count = len(focus_topics) - len(visible_topics)

    if remaining_count > 0:
        label = f"{label} + {remaining_count} more"

    return f"Review focus: {label}"


def generate_schedule(
    name,
    subject,
    topics,
    hours_per_day,
    deadline_date_str,
    deadline_type,
    risk,
    start_date=None,
    adaptive_profile=None,
    study_time=None,
):
    deadline = datetime.strptime(deadline_date_str, "%Y-%m-%d").replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    current_date = _coerce_start_date(start_date)
    days_left = (deadline - current_date).days + 1

    if days_left < 1:
        return None, "Deadline has already passed."

    if not topics:
        return None, "No topics were provided."

    try:
        hours_per_day = float(hours_per_day)
    except (TypeError, ValueError):
        return None, "Study hours per day must be a number."

    if hours_per_day <= 0:
        return None, "Study hours per day must be greater than zero."

    ordered_topics = _sort_topics(topics, adaptive_profile)
    topic_weights = [_topic_weight(topic, adaptive_profile) for topic in ordered_topics]
    total_weight = sum(topic_weights)

    # Reserve the deadline date and, when possible, the day before it for review.
    study_days = max(0, days_left - 2)
    has_review_day = days_left >= 2
    available_hours = round(hours_per_day * study_days, 1)

    topic_hours = []
    if study_days > 0 and available_hours > 0:
        for index, topic in enumerate(ordered_topics):
            allocation = round((topic_weights[index] / total_weight) * available_hours, 1)
            topic_hours.append({
                "name": topic["name"],
                "difficulty": topic["difficulty"],
                "hours": allocation,
            })

    schedule = []
    day_cursor = 0
    day_hours_used = 0.0
    current_day_tasks = []

    def save_current_day():
        nonlocal day_cursor, day_hours_used, current_day_tasks
        if not current_day_tasks:
            return

        schedule.append({
            "day": len(schedule) + 1,
            "date": (current_date + timedelta(days=day_cursor)).strftime("%A, %b %d"),
            "tasks": current_day_tasks,
            "total_hours": round(day_hours_used, 1),
            "study_time": study_time or "evening",
            "study_time_label": _time_label(study_time),
        })
        day_cursor += 1
        day_hours_used = 0.0
        current_day_tasks = []

    for topic in topic_hours:
        remaining = topic["hours"]

        while remaining > 0 and day_cursor < study_days:
            capacity_left = round(hours_per_day - day_hours_used, 1)

            if capacity_left <= 0:
                save_current_day()
                continue

            chunk = round(min(remaining, capacity_left), 1)
            if chunk <= 0:
                break

            current_day_tasks.append({
                "topic": topic["name"],
                "difficulty": topic["difficulty"],
                "hours": chunk,
            })

            day_hours_used = round(day_hours_used + chunk, 1)
            remaining = round(remaining - chunk, 1)

            if day_hours_used >= hours_per_day - 0.05:
                save_current_day()

    if current_day_tasks and day_cursor < study_days:
        save_current_day()

    if has_review_day:
        review_date = deadline - timedelta(days=1)
        review_load = RISK_REVIEW_LOAD.get(risk, 0.75)
        review_hours = round(min(hours_per_day, max(0.5, hours_per_day * review_load)), 1)

        schedule.append({
            "day": len(schedule) + 1,
            "date": review_date.strftime("%A, %b %d"),
            "tasks": [{
                "topic": _review_topic_label(ordered_topics, adaptive_profile),
                "difficulty": "review",
                "hours": review_hours,
            }],
            "total_hours": review_hours,
            "is_review": True,
            "study_time": study_time or "evening",
            "study_time_label": _time_label(study_time),
        })

    schedule.append({
        "day": len(schedule) + 1,
        "date": deadline.strftime("%A, %b %d"),
        "tasks": [{
            "topic": _deadline_label(deadline_type),
            "difficulty": "deadline",
            "hours": 0,
        }],
        "total_hours": 0,
        "is_deadline": True,
    })

    return schedule, None
