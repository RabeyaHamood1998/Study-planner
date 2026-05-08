import json
import os
import random
import re
import urllib.error
import urllib.request
from collections import Counter


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_QUIZ_MODEL = "gpt-5.4"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, ".env")


TEMPLATES = {
    "dont_know": [
        "What is {topic}? Explain it in your own words.",
        "Define the key concept of {topic}.",
        "What are the fundamental principles of {topic}?",
        "Why is {topic} important in this subject?",
        "List 3 basic facts you know about {topic}.",
    ],
    "struggling": [
        "Explain how {topic} works step by step.",
        "What are the main challenges students face when learning {topic}?",
        "Describe a real-world example where {topic} is applied.",
        "What are the key formulas or rules related to {topic}?",
        "Compare {topic} with something you already understand well.",
    ],
    "okay": [
        "Solve a problem involving {topic} and explain your reasoning.",
        "What are common mistakes made when applying {topic}?",
        "How does {topic} connect to other topics in this subject?",
        "Explain {topic} as if you were teaching it to someone else.",
        "What would happen if {topic} did not exist or apply here?",
    ],
    "good": [
        "Analyze the strengths and limitations of {topic}.",
        "Create your own example that demonstrates {topic} in action.",
        "How would you apply {topic} to solve a complex problem?",
        "What advanced aspects of {topic} are worth exploring further?",
        "Critique common misconceptions people have about {topic}.",
    ],
    "review": [
        "Summarize everything you know about {topic} in 5 bullet points.",
        "What is the most important thing to remember about {topic}?",
        "Write 3 exam-style questions about {topic} and answer them.",
    ],
}

PRACTICAL_TOPIC_QUESTIONS = [
    (
        r"\b(uninformed|blind)\b.*\bsearch\b",
        "A robot must find a goal in a maze but has no heuristic estimate. What information would {topic} use to search, and what is one drawback of this approach?",
    ),
    (
        r"\b(breadth\s*first|bfs)\b",
        "A website crawler wants to find pages that are the fewest links away from the home page. How would {topic} explore the pages, and why can memory become a problem?",
    ),
    (
        r"\b(depth\s*first|dfs)\b",
        "A puzzle solver follows one possible path as far as it can before backtracking. How would {topic} behave in this situation, and what risk does it have?",
    ),
    (
        r"\b(uniform\s*cost|ucs)\b",
        "A delivery robot has routes with different travel costs. How would {topic} decide which path to expand next, and why can it find the lowest-cost solution?",
    ),
    (
        r"\b(iterative\s*deepening|ids)\b",
        "A search problem may be very deep, but memory is limited. How would {topic} combine depth-first and breadth-first ideas to search safely?",
    ),
]

DIFFICULTY_LABELS = {
    "dont_know": ("Don't Know", "#8888ff"),
    "struggling": ("Struggling", "#e94560"),
    "okay": ("Okay", "#ffa500"),
    "good": ("Good", "#00c864"),
    "review": ("Review", "#aaaaaa"),
}

STOPWORDS = {
    "about", "above", "after", "again", "against", "also", "because", "before",
    "being", "between", "both", "could", "during", "each", "from", "have",
    "into", "itself", "more", "most", "other", "over", "same", "should",
    "such", "than", "that", "their", "then", "there", "these", "they",
    "this", "through", "under", "using", "very", "were", "what", "when",
    "where", "which", "while", "with", "would", "your", "and", "are",
    "for", "not", "the", "you", "can", "will", "was", "has", "had",
    "all", "any", "may", "use", "used", "uses", "how", "why",
}


def _split_sentences(text):
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
        if len(sentence.strip()) >= 25
    ]


def _words(text):
    return re.findall(r"[A-Za-z][A-Za-z0-9_-]*", (text or "").lower())


def _keyword_terms(text, topic, max_terms=5):
    topic_words = set(_words(topic))
    candidates = [
        word for word in _words(text)
        if len(word) > 3 and word not in STOPWORDS and word not in topic_words
    ]
    return [word for word, _ in Counter(candidates).most_common(max_terms)]


def _score_sentence_for_topic(sentence, topic):
    topic_terms = set(_words(topic))
    sentence_terms = set(_words(sentence))
    direct_hits = len(topic_terms & sentence_terms)
    keyword_bonus = min(2, len(_keyword_terms(sentence, topic, max_terms=3)))
    return (direct_hits * 3) + keyword_bonus


def _relevant_sentences(topic, source_text, limit=3):
    sentences = _split_sentences(source_text)
    ranked = sorted(
        sentences,
        key=lambda sentence: _score_sentence_for_topic(sentence, topic),
        reverse=True,
    )
    return [
        sentence for sentence in ranked
        if _score_sentence_for_topic(sentence, topic) > 0
    ][:limit]


def _shorten(sentence, max_chars=140):
    if len(sentence) <= max_chars:
        return sentence

    return sentence[:max_chars].rsplit(" ", 1)[0] + "..."


def _material_questions(topic, difficulty, source_text, count):
    sentences = _relevant_sentences(topic, source_text, limit=count)
    source_terms = _keyword_terms(" ".join(sentences) or source_text, topic, max_terms=4)
    questions = []

    for sentence in sentences:
        excerpt = _shorten(sentence)
        if difficulty in {"dont_know", "struggling"}:
            questions.append(
                f"From your notes, explain this idea about {topic}: \"{excerpt}\""
            )
        elif difficulty == "good":
            questions.append(
                f"Use your notes to evaluate this statement about {topic}: \"{excerpt}\""
            )
        else:
            questions.append(
                f"How does this note connect to {topic}: \"{excerpt}\"?"
            )

    if source_terms and len(questions) < count:
        questions.append(
            f"Which of these terms best explain {topic}, and why: {', '.join(source_terms)}?"
        )

    return questions[:count]


def _template_questions(topic_name, difficulty, count):
    templates = TEMPLATES.get(difficulty, TEMPLATES["okay"])
    selected = random.sample(templates, min(count, len(templates)))
    return [question.replace("{topic}", topic_name) for question in selected]


def _practical_question(topic_name, difficulty, source_text=""):
    topic_key = topic_name.lower()
    for pattern, question in PRACTICAL_TOPIC_QUESTIONS:
        if re.search(pattern, topic_key):
            return question.replace("{topic}", topic_name)

    note_terms = _keyword_terms(source_text, topic_name, max_terms=3)
    note_hint = ""
    if note_terms:
        note_hint = f" Try to include one idea related to {', '.join(note_terms)}."

    if difficulty in {"dont_know", "struggling"}:
        return (
            f"A student is stuck on {topic_name} while preparing for an AI exam. "
            f"Explain how the idea works in a practical example and name one common mistake to avoid."
            f"{note_hint}"
        )

    return (
        f"Imagine you are choosing whether to use {topic_name} in a real AI system. "
        f"Describe one situation where it fits, how it would be applied, and one limitation."
        f"{note_hint}"
    )


def _add_unique_questions(target, candidates, limit):
    seen = {question.strip().lower() for question in target}
    for question in candidates:
        normalized = question.strip().lower()
        if question and normalized not in seen:
            target.append(question)
            seen.add(normalized)
        if len(target) >= limit:
            break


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


def _normalize_llm_quiz(topics, llm_data, num_questions_per_topic):
    requested_topics = {topic["name"]: topic for topic in topics}
    generated = {}
    used_questions = set()

    for item in llm_data.get("topics", []):
        topic_name = str(item.get("topic", "")).strip()
        question = str(item.get("question", "")).strip()
        normalized_question = question.lower()
        if normalized_question in used_questions:
            return []
        if topic_name in requested_topics and question:
            generated[topic_name] = question
            used_questions.add(normalized_question)

    quiz = []
    for topic in topics:
        topic_name = topic["name"]
        question = generated.get(topic_name)
        if not question:
            return []

        quiz.append({
            "topic": topic_name,
            "difficulty": topic.get("difficulty", "okay"),
            "questions": [question][:num_questions_per_topic],
            "source": "external_llm_web",
        })

    return quiz


def _llm_web_questions(topics, num_questions_per_topic=1, source_text=""):
    api_key = _config_value("OPENAI_API_KEY")
    if not api_key or not topics:
        return []

    model = (
        _config_value("OPENAI_QUIZ_MODEL")
        or _config_value("OPENAI_MODEL")
        or DEFAULT_QUIZ_MODEL
    )
    topic_payload = [
        {
            "name": topic.get("name", ""),
            "difficulty": topic.get("difficulty", "okay"),
        }
        for topic in topics
    ]
    request_body = {
        "model": model,
        "instructions": (
            "You are an AI tutor creating practical quiz questions for students. "
            "Use web search to understand each topic, then write exactly one applied, scenario-based question per topic. "
            "Questions must be answerable by a student in 2-4 sentences and should test understanding, not memorization. "
            "Do not include answers. Return only JSON matching the schema."
        ),
        "input": json.dumps({
            "subject_context": "Survey of AI",
            "topics": topic_payload,
            "student_notes_optional": source_text[:2500],
            "question_style": "practical application, short written answer",
        }),
        "tools": [{
            "type": "web_search",
            "search_context_size": "low",
        }],
        "tool_choice": "required",
        "reasoning": {
            "effort": "low",
        },
        "text": {
            "format": {
                "type": "json_schema",
                "name": "practical_quiz_questions",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "topics": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "topic": {"type": "string"},
                                    "question": {"type": "string"},
                                },
                                "required": ["topic", "question"],
                            },
                        },
                    },
                    "required": ["topics"],
                },
            }
        },
        "max_output_tokens": 900,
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
        with urllib.request.urlopen(request, timeout=40) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        response_text = _extract_response_text(response_data)
        return _normalize_llm_quiz(
            topics,
            json.loads(response_text),
            num_questions_per_topic,
        )
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, KeyError, TypeError):
        return []


def _fallback_generate_quiz(topics, num_questions_per_topic=3, source_text=""):
    quiz = []

    for topic in topics:
        topic_name = topic["name"]
        difficulty = topic["difficulty"]
        questions = [
            _practical_question(topic_name, difficulty, source_text)
        ]

        _add_unique_questions(
            questions,
            _material_questions(topic_name, difficulty, source_text, num_questions_per_topic),
            num_questions_per_topic,
        )

        if len(questions) < num_questions_per_topic:
            _add_unique_questions(
                questions,
                _template_questions(
                    topic_name,
                    difficulty,
                    num_questions_per_topic - len(questions),
                ),
                num_questions_per_topic,
            )

        quiz.append({
            "topic": topic_name,
            "difficulty": difficulty,
            "questions": questions[:num_questions_per_topic],
            "source": "lecture_material" if source_text.strip() else "templates",
        })

    return quiz


def generate_quiz(topics, num_questions_per_topic=3, source_text=""):
    """
    Generate practice questions for each topic.

    If OPENAI_API_KEY is configured, an external LLM uses web search to create
    practical questions. Local material/template questions are used as a
    fallback so every topic still gets practice during demos.
    """
    llm_quiz = _llm_web_questions(topics, num_questions_per_topic, source_text)
    if llm_quiz:
        return llm_quiz

    return _fallback_generate_quiz(topics, num_questions_per_topic, source_text)
