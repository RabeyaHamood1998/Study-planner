DIFFICULTY_WEIGHTS = {
    "dont_know": 4,
    "struggling": 3,
    "okay": 2,
    "good": 1,
}

DIFFICULTY_ORDER = ["good", "okay", "struggling", "dont_know"]


def build_energy_profile(topics, energy_level, priority_scores=None, priority_boosts=None):
    priority_scores = priority_scores or {
        topic["name"]: DIFFICULTY_WEIGHTS.get(topic.get("difficulty"), 2)
        for topic in topics
    }
    priority_boosts = priority_boosts or {}

    adaptive_profile = {
        "topic_order": "priority_first",
        "capacity_multiplier": 1.0,
        "priority_scores": priority_scores,
        "priority_boosts": priority_boosts,
    }

    if energy_level == "low":
        adaptive_profile["topic_order"] = "easy_first"
        adaptive_profile["capacity_multiplier"] = 0.8
    elif energy_level == "high":
        adaptive_profile["topic_order"] = "hard_first"

    return adaptive_profile


def _move_difficulty(current_difficulty, steps):
    try:
        index = DIFFICULTY_ORDER.index(current_difficulty)
    except ValueError:
        index = DIFFICULTY_ORDER.index("okay")

    next_index = min(max(index + steps, 0), len(DIFFICULTY_ORDER) - 1)
    return DIFFICULTY_ORDER[next_index]


def adapt_plan(topics, energy_level, quiz_feedback, incomplete_topics):
    """
    Adapt topic priority and scheduling strategy from the student's session.

    Returns:
    - updated_topics: list of adjusted topic dictionaries
    - messages: user-facing explanation strings
    - adaptive_profile: scheduler hints used to regenerate the next plan
    """
    updated_topics = []
    messages = []
    priority_scores = {}
    priority_boosts = {}
    incomplete_lookup = set(incomplete_topics)

    for topic in topics:
        name = topic["name"]
        difficulty = topic.get("difficulty", "okay")
        feedback = quiz_feedback.get(name, "okay")
        difficulty_steps = 0
        priority_boost = 0

        if feedback == "poor":
            difficulty_steps += 1
            priority_boost += 2
            messages.append(f"<b>{name}</b>: Quiz result was weak, so it gets more time.")
        elif feedback == "good":
            difficulty_steps -= 1
            priority_boost -= 1
            messages.append(f"<b>{name}</b>: Strong quiz result, so it moves down slightly.")

        if name in incomplete_lookup:
            difficulty_steps += 1
            priority_boost += 3
            messages.append(f"<b>{name}</b>: Marked incomplete, so it becomes a priority.")

        updated_difficulty = _move_difficulty(difficulty, difficulty_steps)
        updated_topic = {
            "name": name,
            "difficulty": updated_difficulty,
        }
        updated_topics.append(updated_topic)

        base_score = DIFFICULTY_WEIGHTS.get(updated_difficulty, 2)
        priority_scores[name] = max(1, base_score + priority_boost)
        priority_boosts[name] = max(0, priority_boost)

    adaptive_profile = build_energy_profile(
        updated_topics,
        energy_level,
        priority_scores=priority_scores,
        priority_boosts=priority_boosts,
    )

    if energy_level == "low":
        messages.append(
            "<b>Low energy detected</b>: Next session starts with easier topics you already understand better."
        )
        updated_topics.sort(key=lambda t: DIFFICULTY_WEIGHTS.get(t["difficulty"], 2))
    elif energy_level == "high":
        messages.append(
            "<b>High energy detected</b>: Next session puts struggling topics first while you have momentum."
        )
        updated_topics.sort(
            key=lambda t: DIFFICULTY_WEIGHTS.get(t["difficulty"], 2),
            reverse=True,
        )

    if not messages:
        messages.append("<b>Steady session</b>: Your plan stays on track.")

    return updated_topics, messages, adaptive_profile
