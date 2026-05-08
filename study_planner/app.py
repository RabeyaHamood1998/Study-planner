from flask import Flask, render_template, request
from modules.ml_predictor import train_model, predict_risk
from modules.schedule_generator import generate_schedule
from modules.quiz_generator import generate_quiz, DIFFICULTY_LABELS
from modules.quiz_evaluator import evaluate_answer
from modules.feedback_adapter import adapt_plan, build_energy_profile
from modules.pattern_recognizer import (
    TIME_LABELS,
    analyze_study_patterns,
    record_study_session,
)
from modules.plan_store import create_plan, get_plan, list_active_plans, mark_done, save_plan
import json
from datetime import datetime, timedelta
from html import escape

app = Flask(__name__)

# Train model once on startup
print("Training ML model...")
model, features = train_model()
print("Model ready!\n")


def html_attr(value):
    return escape(str(value), quote=True)


def format_duration(hours):
    try:
        raw_minutes = float(hours) * 60
    except (TypeError, ValueError):
        return ""

    if raw_minutes <= 0:
        return ""

    minutes = max(15, int(round(raw_minutes / 15) * 15))
    hour_count = minutes // 60
    minute_count = minutes % 60

    if hour_count == 0:
        return f"{minute_count} mins"

    hour_label = "hr" if hour_count == 1 else "hrs"
    if minute_count == 0:
        return f"{hour_count} {hour_label}"

    return f"{hour_count} {hour_label} {minute_count} mins"


def build_feedback_inputs(topics, selected_feedback=None):
    topic_quiz_selects = ""
    topic_checkboxes = ""
    selected_feedback = selected_feedback or {}

    for topic in topics:
        topic_name = topic["name"]
        selected_value = selected_feedback.get(topic_name, "okay")
        topic_quiz_selects += f"""
        <div style='display:flex; justify-content:space-between;
                    align-items:center; margin-bottom:8px; gap:12px;'>
            <span style='color:rgba(255,255,255,0.75); font-size:13px;'>{topic_name}</span>
            <select name='quiz_{html_attr(topic_name)}' style='padding:6px 10px;
                background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.12);
                border-radius:8px; color:#fff; font-size:13px; outline:none; width:auto;'>
                <option value='good' {'selected' if selected_value == 'good' else ''}>Got it</option>
                <option value='okay' {'selected' if selected_value == 'okay' else ''}>Mostly okay</option>
                <option value='poor' {'selected' if selected_value == 'poor' else ''}>Struggled</option>
            </select>
        </div>"""

        topic_checkboxes += f"""
        <label style='display:flex; align-items:center; gap:10px;
                      margin-bottom:8px; cursor:pointer;'>
            <input type='checkbox' name='incomplete' value='{html_attr(topic_name)}'
                   style='width:16px; height:16px; accent-color:#e94560;'>
            <span style='color:rgba(255,255,255,0.75); font-size:13px;'>{topic_name}</span>
        </label>"""

    return topic_quiz_selects, topic_checkboxes


def build_ongoing_feedback_form(name, subject, topics, hours_per_day,
                                deadline_type, deadline_date, risk, study_time,
                                plan_id=None):
    topic_quiz_selects, topic_checkboxes = build_feedback_inputs(topics)
    topics_payload = html_attr(json.dumps(topics))

    return f"""
    <form action='/feedback' method='POST'>
        <input type='hidden' name='name' value='{html_attr(name)}'>
        <input type='hidden' name='subject' value='{html_attr(subject)}'>
        <input type='hidden' name='topics_data' value='{topics_payload}'>
        <input type='hidden' name='deadline_type' value='{html_attr(deadline_type)}'>
        <input type='hidden' name='deadline_date' value='{html_attr(deadline_date)}'>
        <input type='hidden' name='risk' value='{html_attr(risk)}'>
        <input type='hidden' name='study_time' value='{html_attr(study_time)}'>
        <input type='hidden' name='plan_id' value='{html_attr(plan_id or "")}'>

        <label style='color:rgba(255,255,255,0.6); font-size:13px;
                      font-weight:500; display:block; margin-bottom:6px;'>
            How much time do you have today?
        </label>
        <input type='number' name='hours_per_day' min='0.25' max='16' step='0.25'
               value='{html_attr(hours_per_day)}'
               style='width:100%; padding:10px 14px;
               background:rgba(255,255,255,0.07);
               border:1px solid rgba(255,255,255,0.12);
               border-radius:10px; color:#fff; font-size:14px;
               margin-bottom:16px; outline:none;'>

        <label style='color:rgba(255,255,255,0.6); font-size:13px;
                      font-weight:500; display:block; margin-bottom:6px;'>
            Mood / energy right now
        </label>
        <select name='energy_level' style='width:100%; padding:10px 14px;
            border-radius:10px; font-size:14px; margin-bottom:16px; outline:none;'>
            <option value='high'>High - ready to push</option>
            <option value='medium' selected>Medium - steady pace</option>
            <option value='low'>Low - lighter plan today</option>
        </select>

        <label style='color:rgba(255,255,255,0.6); font-size:13px;
                      font-weight:500; display:block; margin-bottom:10px;'>
            How did the practice questions go?
        </label>
        {topic_quiz_selects}

        <label style='color:rgba(255,255,255,0.6); font-size:13px;
                      font-weight:500; display:block;
                      margin-top:16px; margin-bottom:10px;'>
            Anything you still did not finish?
        </label>
        {topic_checkboxes}

        <button type='submit' style='width:100%; padding:14px; margin-top:16px;
            background:linear-gradient(135deg,#e94560,#c23152);
            border:none; border-radius:12px; color:#fff;
            font-size:15px; font-weight:600; cursor:pointer;'>
            Adapt My Next Session
        </button>
    </form>"""


def build_adapt_panel(feedback_form, button_text="Adapt My Plan"):
    return f"""
    <button type='button'
            onclick="document.getElementById('adaptive-feedback-panel').style.display='block';
                     this.style.display='none';
                     document.getElementById('adaptive-feedback-panel').scrollIntoView({{behavior:'smooth', block:'start'}});"
            style='width:100%; padding:14px; margin-top:6px;
            background:linear-gradient(135deg,#e94560,#c23152);
            border:none; border-radius:12px; color:#fff;
            font-size:15px; font-weight:600; cursor:pointer;'>
        {button_text}
    </button>
    <div id='adaptive-feedback-panel' style='display:none; margin-top:16px;'>
        {feedback_form}
    </div>"""


def build_adapt_link(plan_id, button_text="Adapt My Plan"):
    return f"""
    <a href='/adapt/{html_attr(plan_id)}' style='display:block; width:100%;
        padding:14px; margin-top:6px; text-align:center;
        background:linear-gradient(135deg,#e94560,#c23152);
        border:none; border-radius:12px; color:#fff;
        font-size:15px; font-weight:600; cursor:pointer;
        text-decoration:none;'>
        {button_text}
    </a>"""


def build_quiz_link(plan_id, button_text="Take Interactive Quiz"):
    return f"""
    <a href='/quiz/{html_attr(plan_id)}' style='display:block; width:100%;
        padding:13px; margin-top:10px; text-align:center;
        background:rgba(255,255,255,0.07);
        border:1px solid rgba(255,255,255,0.12);
        border-radius:12px; color:rgba(255,255,255,0.86);
        font-size:14px; font-weight:600; cursor:pointer;
        text-decoration:none;'>
        {button_text}
    </a>"""


def build_schedule_html(schedule, error=None):
    if error:
        return f"""
        <div style='padding:12px 14px; background:rgba(233,69,96,0.12);
                    border:1px solid rgba(233,69,96,0.35); border-radius:10px;
                    color:rgba(255,255,255,0.85); font-size:13px;'>{error}</div>"""

    if not schedule:
        return """
        <div style='padding:12px 14px; background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.08); border-radius:10px;
                    color:rgba(255,255,255,0.65); font-size:13px;'>
            No remaining study tasks were generated.
        </div>"""

    schedule_html = ""
    for day in schedule:
        is_deadline = day.get("is_deadline", False)
        is_review = day.get("is_review", False)

        if is_deadline:
            bg = "rgba(255,255,255,0.08)"
            border = "rgba(255,255,255,0.2)"
            day_color = "#e94560"
            prefix = "Deadline - "
        elif is_review:
            bg = "rgba(255,255,255,0.06)"
            border = "rgba(255,255,255,0.12)"
            day_color = "#ffa500"
            prefix = "Review - "
        else:
            bg = "rgba(255,255,255,0.04)"
            border = "rgba(255,255,255,0.08)"
            day_color = "#fff"
            prefix = f"Day {day['day']} - "

        total_hours = day.get("total_hours", 0)
        total_duration = format_duration(total_hours)
        hours_badge = (
            f"<span style='color:rgba(255,255,255,0.4); font-size:12px;'>{total_duration}</span>"
            if total_hours > 0 else ""
        )
        time_label = day.get("study_time_label")
        time_badge = (
            f"<span style='color:rgba(255,255,255,0.45); font-size:12px;'>{time_label}</span>"
            if time_label and not is_deadline else ""
        )
        badge_html = (
            f"<span style='display:flex; gap:10px; align-items:center;'>{time_badge}{hours_badge}</span>"
            if time_badge or hours_badge else ""
        )

        tasks_html = ""
        for task in day.get("tasks", []):
            task_hours = task.get("hours", 0)
            task_duration = format_duration(task_hours)
            task_hours_html = (
                f"<span style='color:rgba(255,255,255,0.4); font-size:12px;'>{task_duration}</span>"
                if task_hours > 0 else ""
            )
            tasks_html += f"""
            <div style='display:flex; justify-content:space-between; align-items:center;
                        gap:12px; padding:6px 0; border-top:1px solid rgba(255,255,255,0.05);'>
                <span style='color:rgba(255,255,255,0.75); font-size:13px; line-height:1.4;'>{task['topic']}</span>
                {task_hours_html}
            </div>"""

        schedule_html += f"""
        <div style='background:{bg}; border:1px solid {border};
                    border-radius:12px; padding:14px 16px; margin-bottom:10px;'>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-bottom:{"0" if is_deadline else "10px"};'>
                <span style='color:{day_color}; font-weight:600; font-size:14px;'>
                    {prefix}{day['date']}
                </span>
                {badge_html}
            </div>
            {tasks_html}
        </div>"""

    return schedule_html


def build_split_schedule_sections(schedule, error=None):
    full_schedule = schedule or []
    today_schedule = full_schedule[:1]
    today_schedule_html = build_schedule_html(today_schedule, error)

    remaining_schedule_html = ""
    if not error and len(full_schedule) > 1:
        remaining_schedule_html = f"""
        <div class='section-title'>Remaining Plan</div>
        {build_schedule_html(full_schedule[1:])}
        """

    return today_schedule_html, remaining_schedule_html


def order_topics_by_schedule(topics, schedule):
    topic_lookup = {topic.get("name"): topic for topic in topics}
    ordered_names = []

    for day in schedule or []:
        for task in day.get("tasks", []):
            topic_name = task.get("topic")
            if topic_name in topic_lookup and topic_name not in ordered_names:
                ordered_names.append(topic_name)

    ordered_topics = [topic_lookup[name] for name in ordered_names]
    ordered_topics.extend(
        topic for topic in topics
        if topic.get("name") not in ordered_names
    )
    return ordered_topics


def deadline_days_until(deadline_date):
    if not deadline_date:
        return None

    try:
        deadline = datetime.strptime(deadline_date, "%Y-%m-%d").replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        )
    except (TypeError, ValueError):
        return None

    today = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    return (deadline - today).days


def deadline_event_name(deadline_type):
    if deadline_type == "assignment":
        return "assignment"
    if deadline_type == "quiz":
        return "quiz"
    if deadline_type == "exam":
        return "exam"
    return "deadline"


def deadline_event_phrase(deadline_type):
    event_name = deadline_event_name(deadline_type)
    if deadline_type == "assignment":
        return "assignment is due"
    return f"{event_name} is"


def is_final_deadline_stretch(deadline_date):
    days_until = deadline_days_until(deadline_date)
    return days_until is not None and days_until <= 1


def build_deadline_sendoff(deadline_type, deadline_date, subject=None):
    days_until = deadline_days_until(deadline_date)
    if days_until is None or days_until > 1:
        return ""

    event_name = deadline_event_name(deadline_type)
    event_phrase = deadline_event_phrase(deadline_type)
    subject_line = f" for {escape(str(subject))}" if subject else ""

    if days_until == 1:
        badge = "Final Stretch"
        title = f"Your {event_phrase} tomorrow"
        body = (
            f"This is the last lap{subject_line}. Keep today light and sharp: review the plan, "
            "try one quick quiz, then let your brain rest. Good luck!"
        )
    elif days_until == 0:
        badge = "Go Time"
        title = f"Your {event_phrase} today"
        body = (
            f"No more rebuilding needed{subject_line}. Take a breath, trust the work, "
            "and go show what you know. Good luck!"
        )
    else:
        badge = "Wrap Up"
        title = f"This {event_name} deadline has passed"
        body = "Mark the plan done when you are ready, then start a fresh plan for the next mission."

    return f"""
    <div style='padding:18px; margin-top:14px;
                background:linear-gradient(135deg,rgba(255,165,0,0.16),rgba(233,69,96,0.14));
                border:1px solid rgba(255,255,255,0.14); border-radius:14px;'>
        <div style='color:#ffa500; font-size:11px; font-weight:700;
                    text-transform:uppercase; letter-spacing:1.4px; margin-bottom:8px;'>
            {badge}
        </div>
        <h2 style='color:#fff; font-size:20px; line-height:1.3; margin-bottom:8px;'>
            {title}
        </h2>
        <p style='color:rgba(255,255,255,0.72); font-size:13px; line-height:1.6;'>
            {body}
        </p>
    </div>"""


def build_finish_line_section(deadline_type, done_form):
    event_name = deadline_event_name(deadline_type)
    completion_word = "submitted" if deadline_type == "assignment" else "finished"

    return f"""
    <div class='section-title'>Finish Line</div>
    <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px; line-height:1.6;'>
        No more adaptive rebuilds for this {event_name}. After it is {completion_word}, mark this plan done.
    </p>
    {done_form}"""


def build_done_form(name, subject, plan_id=None):
    return f"""
    <form action='/done' method='POST' style='margin-top:14px;'>
        <input type='hidden' name='name' value='{html_attr(name)}'>
        <input type='hidden' name='subject' value='{html_attr(subject)}'>
        <input type='hidden' name='plan_id' value='{html_attr(plan_id or "")}'>
        <button type='submit' style='width:100%; padding:13px;
            background:rgba(255,255,255,0.07);
            border:1px solid rgba(255,255,255,0.12);
            border-radius:12px; color:rgba(255,255,255,0.78);
            font-size:14px; font-weight:600; cursor:pointer;'>
            I am Done With This Plan
        </button>
    </form>"""


def render_plan_page(plan, title="Today's Plan"):
    today = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    schedule, error = generate_schedule(
        name              = plan["name"],
        subject           = plan["subject"],
        topics            = plan["topics"],
        hours_per_day     = plan["hours_per_day"],
        deadline_date_str = plan["deadline_date"],
        deadline_type     = plan["deadline_type"],
        risk              = plan.get("risk", "Medium"),
        start_date        = today,
        adaptive_profile  = plan.get("adaptive_profile"),
        study_time        = plan.get("study_time", "evening")
    )
    full_schedule = schedule or []
    schedule_html, remaining_schedule_html = build_split_schedule_sections(
        full_schedule,
        error,
    )

    plan["schedule"] = full_schedule
    save_plan(plan)

    final_stretch = is_final_deadline_stretch(plan.get("deadline_date"))
    final_sendoff_html = build_deadline_sendoff(
        plan.get("deadline_type"),
        plan.get("deadline_date"),
        plan.get("subject"),
    )

    quiz_link = build_quiz_link(plan["id"])
    adapt_link = "" if final_stretch else build_adapt_link(plan["id"])
    done_form = build_done_form(plan["name"], plan["subject"], plan["id"])
    if final_stretch:
        update_section_html = build_finish_line_section(plan.get("deadline_type"), done_form)
    else:
        update_section_html = f"""
        <div class='section-title'>Update If Needed</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            If you did not finish or your day changed, open the adaptive update page.
        </p>
        {adapt_link}
        {done_form}"""

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>{title} - Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:580px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            .divider {{
                height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
            }}
            input, select {{
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                color:#fff;
            }}
            select option {{ background:#1a1a2e; color:#fff; }}
            .back-btn {{
                display:inline-block; margin-top:20px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>
        <div style='text-align:center; margin-bottom:28px;'>
            <h1 style='color:#fff; font-size:24px; margin-bottom:6px;'>{title}</h1>
            <p style='color:rgba(255,255,255,0.45); font-size:13px;'>
                {plan["name"]} - {plan["subject"]}
            </p>
        </div>

        <div class='section-title'>Plan For Today</div>
        {schedule_html}
        {remaining_schedule_html}
        {final_sendoff_html}

        <div class='divider'></div>

        <div class='section-title'>Practice Quiz</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            Answer questions in the app and get instant feedback.
        </p>
        {quiz_link}

        <div class='divider'></div>

        {update_section_html}

        <a href='/' class='back-btn'>Back Home</a>
    </div>
    </body>
    </html>
    """


# ─────────────────────────────────────────
#  HOME
# ─────────────────────────────────────────
@app.route("/")
def home():
    active_plans = list_active_plans()
    return render_template("index.html", active_plans=active_plans)


@app.route("/plan/<plan_id>")
def resume_plan(plan_id):
    plan = get_plan(plan_id)
    if not plan or plan.get("status") != "active":
        return """
        <div style='font-family:Arial; padding:40px;'>
            <h2>Plan not found</h2>
            <p>This plan may have been completed or removed.</p>
            <a href='/'>Back home</a>
        </div>
        """, 404

    return render_plan_page(plan, title="Today's Plan")


def render_adapt_page(plan):
    final_sendoff_html = build_deadline_sendoff(
        plan.get("deadline_type"),
        plan.get("deadline_date"),
        plan.get("subject"),
    )
    if final_sendoff_html:
        done_form = build_done_form(plan["name"], plan["subject"], plan["id"])
        finish_line_html = build_finish_line_section(plan.get("deadline_type"), done_form)

        return f"""
        <!DOCTYPE html>
        <html lang='en'>
        <head>
            <meta charset='UTF-8'>
            <meta name='viewport' content='width=device-width, initial-scale=1.0'>
            <title>Final Stretch - Study Planner</title>
            <style>
                * {{ box-sizing:border-box; margin:0; padding:0; }}
                body {{
                    font-family:'Segoe UI', Arial, sans-serif;
                    min-height:100vh;
                    background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                    display:flex; align-items:flex-start;
                    justify-content:center; padding:40px 20px;
                }}
                .card {{
                    background:rgba(255,255,255,0.05);
                    border:1px solid rgba(255,255,255,0.1);
                    border-radius:20px; padding:40px;
                    width:100%; max-width:580px;
                    box-shadow:0 25px 50px rgba(0,0,0,0.4);
                }}
                .section-title {{
                    font-size:11px; font-weight:600;
                    text-transform:uppercase; letter-spacing:1.5px;
                    color:#e94560; margin:24px 0 12px;
                }}
                .divider {{
                    height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
                }}
                .back-btn {{
                    display:inline-block; margin-top:20px;
                    padding:12px 24px;
                    background:rgba(255,255,255,0.07);
                    border:1px solid rgba(255,255,255,0.12);
                    border-radius:10px; color:rgba(255,255,255,0.7);
                    text-decoration:none; font-size:14px;
                }}
                .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
            </style>
        </head>
        <body>
        <div class='card'>
            <div style='text-align:center; margin-bottom:28px;'>
                <h1 style='color:#fff; font-size:24px; margin-bottom:6px;'>Final Stretch</h1>
                <p style='color:rgba(255,255,255,0.45); font-size:13px;'>
                    {html_attr(plan["name"])} - {html_attr(plan["subject"])}
                </p>
            </div>

            {final_sendoff_html}

            <div class='divider'></div>
            {finish_line_html}

            <a href='/plan/{html_attr(plan["id"])}' class='back-btn'>Back To Plan</a>
        </div>
        </body>
        </html>
        """

    topic_quiz_selects, topic_checkboxes = build_feedback_inputs(
        plan["topics"],
        selected_feedback=plan.get("last_quiz_feedback", {}),
    )
    topics_payload = html_attr(json.dumps(plan["topics"]))

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Adapt Plan - Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:580px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            label {{
                color:rgba(255,255,255,0.6); font-size:13px;
                font-weight:500; display:block; margin-bottom:6px;
            }}
            input, select {{
                width:100%; padding:10px 14px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:#fff; font-size:14px;
                margin-bottom:16px; outline:none;
            }}
            select option {{ background:#1a1a2e; color:#fff; }}
            .divider {{
                height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
            }}
            .back-btn {{
                display:inline-block; margin-top:20px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>
        <div style='text-align:center; margin-bottom:28px;'>
            <h1 style='color:#fff; font-size:24px; margin-bottom:6px;'>Adapt Your Plan</h1>
            <p style='color:rgba(255,255,255,0.45); font-size:13px;'>
                {html_attr(plan["name"])} - {html_attr(plan["subject"])}
            </p>
        </div>

        <form action='/feedback' method='POST'>
            <input type='hidden' name='name' value='{html_attr(plan["name"])}'>
            <input type='hidden' name='subject' value='{html_attr(plan["subject"])}'>
            <input type='hidden' name='topics_data' value='{topics_payload}'>
            <input type='hidden' name='deadline_type' value='{html_attr(plan["deadline_type"])}'>
            <input type='hidden' name='deadline_date' value='{html_attr(plan["deadline_date"])}'>
            <input type='hidden' name='risk' value='{html_attr(plan.get("risk", "Medium"))}'>
            <input type='hidden' name='study_time' value='{html_attr(plan.get("study_time", "evening"))}'>
            <input type='hidden' name='plan_id' value='{html_attr(plan["id"])}'>

            <div class='section-title'>Today's Study Capacity</div>
            <label>Study Hours Available Today</label>
            <input type='number' name='hours_per_day' min='0.25' max='16' step='0.25'
                   value='{html_attr(plan.get("hours_per_day", 1))}' required>

            <label>Mood / energy right now</label>
            <select name='energy_level'>
                <option value='high'>High - ready to push</option>
                <option value='medium' selected>Medium - steady pace</option>
                <option value='low'>Low - lighter plan today</option>
            </select>

            <div class='divider'></div>

            <div class='section-title'>New Topic</div>
            <label>Do you want to add a new topic?</label>
            <select name='add_new_topic' onchange="document.getElementById('new-topic-fields').style.display = this.value === 'yes' ? 'block' : 'none';">
                <option value='no' selected>No</option>
                <option value='yes'>Yes</option>
            </select>

            <div id='new-topic-fields' style='display:none;'>
                <label>New topic name</label>
                <input type='text' name='new_topic_name' placeholder='e.g. Integration by parts'>

                <label>How do you feel about this topic?</label>
                <select name='new_topic_difficulty'>
                    <option value='good'>I know it well</option>
                    <option value='okay' selected>Mostly okay</option>
                    <option value='struggling'>Struggling</option>
                    <option value='dont_know'>Do not know it yet</option>
                </select>
            </div>

            <div class='divider'></div>

            <div class='section-title'>Existing Topics</div>
            <label style='margin-bottom:10px;'>How did the practice questions go?</label>
            {topic_quiz_selects}

            <label style='margin-top:16px; margin-bottom:10px;'>Anything you still did not finish?</label>
            {topic_checkboxes}

            <button type='submit' style='width:100%; padding:14px; margin-top:16px;
                background:linear-gradient(135deg,#e94560,#c23152);
                border:none; border-radius:12px; color:#fff;
                font-size:15px; font-weight:600; cursor:pointer;'>
                Adapt My Plan
            </button>
        </form>

        <a href='/plan/{html_attr(plan["id"])}' class='back-btn'>Back To Plan</a>
    </div>
    </body>
    </html>
    """


@app.route("/adapt/<plan_id>")
def adapt_page(plan_id):
    plan = get_plan(plan_id)
    if not plan or plan.get("status") != "active":
        return """
        <div style='font-family:Arial; padding:40px;'>
            <h2>Plan not found</h2>
            <p>This plan is done or does not exist.</p>
            <a href='/'>Back Home</a>
        </div>
        """, 404

    return render_adapt_page(plan)


def _quiz_for_plan(plan):
    quiz = _demo_quiz_only(plan.get("quiz"))
    if quiz:
        return quiz

    return _demo_quiz_only(generate_quiz(
        plan.get("topics", []),
        num_questions_per_topic=1,
        source_text=plan.get("lecture_material", ""),
    ))


def _demo_quiz_only(quiz):
    demo_quiz = []
    for topic_group in quiz or []:
        questions = topic_group.get("questions", [])
        if questions:
            demo_group = dict(topic_group)
            demo_group["questions"] = questions[:1]
            demo_quiz.append(demo_group)

    return demo_quiz


def render_quiz_page(plan, quiz):
    quiz_payload = html_attr(json.dumps(quiz))
    question_cards = ""
    question_index = 0

    for topic_group in quiz:
        diff_label, diff_color = DIFFICULTY_LABELS.get(
            topic_group.get("difficulty", "okay"),
            ("Okay", "#ffa500"),
        )
        question_cards += f"""
        <div style='background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
                    border-radius:12px; padding:16px; margin-bottom:14px;'>
            <div style='display:flex; justify-content:space-between; gap:12px; margin-bottom:12px;'>
                <span style='color:#fff; font-weight:600; font-size:15px;'>{html_attr(topic_group["topic"])}</span>
                <span style='font-size:11px; font-weight:600; padding:3px 10px;
                             border-radius:20px; color:{diff_color};
                             background:rgba(255,255,255,0.06);'>{diff_label}</span>
            </div>
        """

        for question in topic_group.get("questions", []):
            question_cards += f"""
            <label style='color:rgba(255,255,255,0.78); font-size:13px;
                          line-height:1.5; margin-top:12px; margin-bottom:8px;'>
                {html_attr(question)}
            </label>
            <textarea name='answer_{question_index}' rows='4'
                      placeholder='Type your answer here...'
                      style='width:100%; padding:11px 13px;
                      background:rgba(255,255,255,0.07);
                      border:1px solid rgba(255,255,255,0.12);
                      border-radius:10px; color:#fff; font-size:14px;
                      margin-bottom:12px; outline:none; resize:vertical;'></textarea>
            """
            question_index += 1

        question_cards += "</div>"

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Interactive Quiz - Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:640px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            .back-btn {{
                display:inline-block; margin-top:20px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>
        <div style='text-align:center; margin-bottom:28px;'>
            <h1 style='color:#fff; font-size:24px; margin-bottom:6px;'>Interactive Quiz</h1>
            <p style='color:rgba(255,255,255,0.45); font-size:13px;'>
                {html_attr(plan["name"])} - {html_attr(plan["subject"])}
            </p>
        </div>

        <p style='color:rgba(255,255,255,0.5); font-size:13px; line-height:1.6; margin-bottom:18px;'>
            Answer in your own words. The app will check each answer and tell you whether it looks good, okay,
            or needs more work.
        </p>

        <form action='/quiz/grade' method='POST'>
            <input type='hidden' name='plan_id' value='{html_attr(plan["id"])}'>
            <input type='hidden' name='quiz_data' value='{quiz_payload}'>
            {question_cards}

            <button type='submit' style='width:100%; padding:14px; margin-top:8px;
                background:linear-gradient(135deg,#e94560,#c23152);
                border:none; border-radius:12px; color:#fff;
                font-size:15px; font-weight:600; cursor:pointer;'>
                Check My Answers
            </button>
        </form>

        <a href='/plan/{html_attr(plan["id"])}' class='back-btn'>Back To Plan</a>
    </div>
    </body>
    </html>
    """


@app.route("/quiz/<plan_id>")
def quiz_page(plan_id):
    plan = get_plan(plan_id)
    if not plan or plan.get("status") != "active":
        return """
        <div style='font-family:Arial; padding:40px;'>
            <h2>Plan not found</h2>
            <p>This plan is done or does not exist.</p>
            <a href='/'>Back Home</a>
        </div>
        """, 404

    quiz = _quiz_for_plan(plan)
    plan["quiz"] = quiz
    save_plan(plan)
    return render_quiz_page(plan, quiz)


def _topic_feedback_from_results(results):
    topic_scores = {}
    for result in results:
        topic_scores.setdefault(result["topic"], []).append(result["score"])

    feedback = {}
    for topic, scores in topic_scores.items():
        average = sum(scores) / len(scores)
        if average >= 72:
            feedback[topic] = "good"
        elif average >= 42:
            feedback[topic] = "okay"
        else:
            feedback[topic] = "poor"

    return feedback


@app.route("/quiz/grade", methods=["POST"])
def grade_quiz():
    plan_id = request.form.get("plan_id")
    plan = get_plan(plan_id) if plan_id else None
    if not plan or plan.get("status") != "active":
        return """
        <div style='font-family:Arial; padding:40px;'>
            <h2>Plan not found</h2>
            <p>This plan is done or does not exist.</p>
            <a href='/'>Back Home</a>
        </div>
        """, 404

    quiz = json.loads(request.form.get("quiz_data", "[]"))
    results = []
    question_index = 0

    for topic_group in quiz:
        topic = topic_group.get("topic", "")
        difficulty = topic_group.get("difficulty", "okay")
        for question in topic_group.get("questions", []):
            answer = request.form.get(f"answer_{question_index}", "")
            evaluation = evaluate_answer(
                topic=topic,
                question=question,
                answer=answer,
                source_text=plan.get("lecture_material", ""),
            )
            results.append({
                "topic": topic,
                "difficulty": difficulty,
                "question": question,
                "answer": answer,
                **evaluation,
            })
            question_index += 1

    topic_feedback = _topic_feedback_from_results(results)
    plan["last_quiz_results"] = results
    plan["last_quiz_feedback"] = topic_feedback
    save_plan(plan)

    result_cards = ""
    label_colors = {
        "good": "#00c864",
        "okay": "#ffa500",
        "poor": "#e94560",
    }
    for result in results:
        color = label_colors.get(result["rating"], "#fff")
        evaluator_label = (
            "External LLM"
            if result.get("evaluator") == "external_llm"
            else "Local fallback"
        )
        result_cards += f"""
        <div style='background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
                    border-radius:12px; padding:16px; margin-bottom:12px;'>
            <div style='display:flex; justify-content:space-between; gap:12px; margin-bottom:8px;'>
                <span style='color:#fff; font-weight:600; font-size:14px;'>{html_attr(result["topic"])}</span>
                <span style='color:{color}; font-size:12px; font-weight:700;'>{html_attr(result["label"])} - {result["score"]}%</span>
            </div>
            <p style='color:rgba(255,255,255,0.35); font-size:12px; margin-bottom:8px;'>
                Graded by: {evaluator_label}
            </p>
            <p style='color:rgba(255,255,255,0.72); font-size:13px; line-height:1.5; margin-bottom:8px;'>
                {html_attr(result["question"])}
            </p>
            <p style='color:rgba(255,255,255,0.48); font-size:13px; line-height:1.5; margin-bottom:8px;'>
                Your answer: {html_attr(result["answer"] or "No answer entered.")}
            </p>
            <p style='color:rgba(255,255,255,0.74); font-size:13px; line-height:1.5;'>
                {html_attr(result["feedback"])}
            </p>
        </div>"""

    summary_html = ""
    for topic, feedback in topic_feedback.items():
        color = label_colors.get(feedback, "#fff")
        label = {"good": "Good", "okay": "Okay", "poor": "Needs work"}.get(feedback, feedback)
        summary_html += f"""
        <div style='display:flex; justify-content:space-between; align-items:center;
                    padding:8px 12px; background:rgba(255,255,255,0.04);
                    border-radius:8px; margin-bottom:6px;'>
            <span style='color:#fff; font-size:14px;'>{html_attr(topic)}</span>
            <span style='color:{color}; font-size:12px; font-weight:700;'>{label}</span>
        </div>"""

    adapt_link = build_adapt_link(plan["id"], "Adapt Plan Using These Results")

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Quiz Results - Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:640px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            .divider {{
                height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
            }}
            .back-btn {{
                display:inline-block; margin-top:20px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
        </style>
    </head>
    <body>
    <div class='card'>
        <div style='text-align:center; margin-bottom:28px;'>
            <h1 style='color:#fff; font-size:24px; margin-bottom:6px;'>Quiz Results</h1>
            <p style='color:rgba(255,255,255,0.45); font-size:13px;'>
                These results are saved into your adaptive plan.
            </p>
        </div>

        <div class='section-title'>Topic Summary</div>
        {summary_html}
        {adapt_link}

        <div class='divider'></div>

        <div class='section-title'>Answer Feedback</div>
        {result_cards}

        <a href='/quiz/{html_attr(plan["id"])}' class='back-btn'>Try Quiz Again</a>
        <a href='/plan/{html_attr(plan["id"])}' class='back-btn'>Back To Plan</a>
    </div>
    </body>
    </html>
    """


# ─────────────────────────────────────────
#  PREDICT + RESULTS
# ─────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():

    # ── Personal Info ──
    name    = request.form.get("name")
    subject = request.form.get("subject")

    # ── Topics ──
    topics_raw = request.form.get("topics_data", "[]")
    topics     = json.loads(topics_raw)

    # ── Schedule ──
    hours_per_day = float(request.form.get("hours_per_day"))
    hours_per_day_label = format_duration(hours_per_day)
    study_time    = request.form.get("study_time")
    lecture_material = request.form.get("lecture_material", "").strip()
    pattern_profile = analyze_study_patterns(name, subject, study_time)
    recommended_time = pattern_profile["recommended_time"]
    recommended_time_label = pattern_profile["recommended_label"]

    # ── Deadline ──
    deadline_type = request.form.get("deadline_type")
    deadline_date = request.form.get("deadline_date")

    # ── Energy / stress ──
    energy_level = request.form.get("energy_level")
    stress_map   = {"high": 0, "medium": 1, "low": 2}
    stress_level = stress_map.get(energy_level, 1)

    # ── Academic background ──
    attendance            = float(request.form.get("attendance_percent"))
    assignments_completed = int(request.form.get("assignments_completed"))
    assignments_total     = int(request.form.get("assignments_total", 14))
    if assignments_total <= 0:
        assignments_total = 1
    assignment_completion = round((assignments_completed / assignments_total) * 100, 1)
    assignment_completion = max(0, min(100, assignment_completion))

    # ── Days until deadline ──
    deadline_dt = datetime.strptime(deadline_date, "%Y-%m-%d")
    days_left   = (deadline_dt - datetime.today()).days + 1

    # ── Derive motivation from topic difficulties ──
    diff_scores = {"good": 2, "okay": 1, "struggling": 0, "dont_know": 0}
    if topics:
        avg_diff   = sum(diff_scores.get(t["difficulty"], 1) for t in topics) / len(topics)
    else:
        avg_diff   = 1
    motivation = round(avg_diff)

    # ── ML Prediction ──
    risk, proba = predict_risk(
        model, features,
        study_hours           = hours_per_day * 7,
        attendance            = attendance,
        assignment_completion = assignment_completion,
        motivation            = motivation,
        stress_level          = stress_level,
        extracurricular       = 0
    )
    initial_adaptive_profile = (
        build_energy_profile(topics, energy_level)
        if energy_level in {"high", "low"}
        else None
    )

    # ── Generate Schedule ──
    schedule, error = generate_schedule(
        name              = name,
        subject           = subject,
        topics            = topics,
        hours_per_day     = hours_per_day,
        deadline_date_str = deadline_date,
        deadline_type     = deadline_type,
        risk              = risk,
        adaptive_profile  = initial_adaptive_profile,
        study_time        = recommended_time
    )

    # ── Generate Quiz ──
    plan_record = create_plan(
        name              = name,
        subject           = subject,
        topics            = topics,
        hours_per_day     = hours_per_day,
        deadline_type     = deadline_type,
        deadline_date     = deadline_date,
        risk              = risk,
        study_time        = recommended_time,
        adaptive_profile  = initial_adaptive_profile,
        schedule          = schedule or [],
        lecture_material  = lecture_material
    )
    plan_id = plan_record["id"]

    quiz = _demo_quiz_only(
        generate_quiz(topics, num_questions_per_topic=1, source_text=lecture_material)
    )
    plan_record["quiz"] = quiz
    save_plan(plan_record)
    if any(group.get("source") == "external_llm_web" for group in quiz):
        quiz_source_note = "Questions are generated by the external LLM after web search, then used for short written practice."
    elif lecture_material:
        quiz_source_note = "Questions are grounded in your lecture material when a relevant match is found."
    else:
        quiz_source_note = "Add lecture material on the first page to generate note-based questions."

    # ── Helpers ──
    risk_color = {"High": "#e94560", "Medium": "#ffa500", "Low": "#00c864"}.get(risk, "#fff")

    diff_colors = {
        "good": "#00c864", "okay": "#ffa500",
        "struggling": "#e94560", "dont_know": "#8888ff"
    }
    diff_labels = {
        "good": "Good", "okay": "Okay",
        "struggling": "Struggling", "dont_know": "Don't Know"
    }

    # ── Build Topics HTML ──
    topics_html = ""
    for t in topics:
        color = diff_colors.get(t["difficulty"], "#fff")
        label = diff_labels.get(t["difficulty"], t["difficulty"])
        topics_html += f"""
        <div style='display:flex; justify-content:space-between; align-items:center;
                    padding:8px 12px; background:rgba(255,255,255,0.04);
                    border-radius:8px; margin-bottom:6px;'>
            <span style='color:#fff; font-size:14px;'>{t['name']}</span>
            <span style='color:{color}; font-size:12px; font-weight:600;
                         background:rgba(255,255,255,0.06); padding:3px 10px;
                         border-radius:20px;'>{label}</span>
        </div>"""

    # ── Build Risk Probability Bars HTML ──
    proba_html = ""
    for cls, pct in sorted(proba.items()):
        c = {"High": "#e94560", "Medium": "#ffa500", "Low": "#00c864"}.get(cls, "#fff")
        proba_html += f"""
        <div style='margin-bottom:10px;'>
            <div style='display:flex; justify-content:space-between;
                        font-size:13px; color:rgba(255,255,255,0.7); margin-bottom:4px;'>
                <span>{cls} Risk</span><span>{pct}%</span>
            </div>
            <div style='background:rgba(255,255,255,0.08); border-radius:10px; height:8px;'>
                <div style='width:{pct}%; background:{c}; height:8px;
                            border-radius:10px;'></div>
            </div>
        </div>"""

    # ── Build Schedule HTML ──
    schedule_html = ""
    for d in (schedule or []):
        is_deadline = d.get("is_deadline", False)
        is_review   = d.get("is_review", False)

        if is_deadline:
            bg      = "rgba(255,255,255,0.08)"
            border  = "rgba(255,255,255,0.2)"
            day_color = "#e94560"
            prefix  = "🎯 "
        elif is_review:
            bg      = "rgba(255,255,255,0.06)"
            border  = "rgba(255,255,255,0.12)"
            day_color = "#ffa500"
            prefix  = "🔄 "
        else:
            bg      = "rgba(255,255,255,0.04)"
            border  = "rgba(255,255,255,0.08)"
            day_color = "#fff"
            prefix  = f"Day {d['day']} · "

        hours_badge = f"<span style='color:rgba(255,255,255,0.4); font-size:12px;'>{format_duration(d['total_hours'])}</span>" if d['total_hours'] > 0 else ""
        time_label = d.get("study_time_label")
        time_badge = f"<span style='color:rgba(255,255,255,0.45); font-size:12px;'>{time_label}</span>" if time_label and not is_deadline else ""
        badge_html = f"<span style='display:flex; gap:10px; align-items:center;'>{time_badge}{hours_badge}</span>" if time_badge or hours_badge else ""

        tasks_html = ""
        for task in d["tasks"]:
            tasks_html += f"""
            <div style='display:flex; justify-content:space-between; align-items:center;
                        padding:6px 0; border-top:1px solid rgba(255,255,255,0.05);'>
                <span style='color:rgba(255,255,255,0.75); font-size:13px;'>📖 {task['topic']}</span>
                <span style='color:rgba(255,255,255,0.4); font-size:12px;'>{format_duration(task['hours'])}</span>
            </div>"""

        schedule_html += f"""
        <div style='background:{bg}; border:1px solid {border};
                    border-radius:12px; padding:14px 16px; margin-bottom:10px;'>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-bottom:{"0" if is_deadline else "10px"};'>
                <span style='color:{day_color}; font-weight:600; font-size:14px;'>
                    {prefix}{d['date']}
                </span>
                {badge_html}
            </div>
            {tasks_html}
        </div>"""

    # ── Build Quiz HTML ──
    schedule_html, remaining_schedule_html = build_split_schedule_sections(
        schedule,
        error,
    )

    quiz_html = ""
    for q in quiz:
        diff_label, diff_color = DIFFICULTY_LABELS.get(q["difficulty"], ("", "#fff"))
        questions_html = ""
        for i, question in enumerate(q["questions"]):
            questions_html += f"""
            <div style='display:flex; gap:10px; margin-bottom:8px; align-items:flex-start;'>
                <span style='color:#e94560; font-weight:700; font-size:14px; min-width:20px;'>Q{i+1}</span>
                <span style='color:rgba(255,255,255,0.75); font-size:13px; line-height:1.5;'>{question}</span>
            </div>"""

        quiz_html += f"""
        <div style='background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
                    border-radius:12px; padding:16px; margin-bottom:12px;'>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-bottom:12px;'>
                <span style='color:#fff; font-weight:600; font-size:15px;'>📖 {q['topic']}</span>
                <span style='font-size:11px; font-weight:600; padding:3px 10px;
                             border-radius:20px; color:{diff_color};
                             background:rgba(255,255,255,0.06);'>{diff_label}</span>
            </div>
            {questions_html}
        </div>"""

    # ── Build Feedback Form HTML ──
    topic_quiz_selects = ""
    for t in topics:
        topic_quiz_selects += f"""
        <div style='display:flex; justify-content:space-between;
                    align-items:center; margin-bottom:8px;'>
            <span style='color:rgba(255,255,255,0.75); font-size:13px;'>{t['name']}</span>
            <select name='quiz_{t['name']}' style='padding:6px 10px;
                background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.12);
                border-radius:8px; color:#fff; font-size:13px; outline:none;'>
                <option value='good'>✅ Got it</option>
                <option value='okay' selected>😐 Mostly okay</option>
                <option value='poor'>❌ Struggled</option>
            </select>
        </div>"""

    topic_checkboxes = ""
    for t in topics:
        topic_checkboxes += f"""
        <label style='display:flex; align-items:center; gap:10px;
                      margin-bottom:8px; cursor:pointer;'>
            <input type='checkbox' name='incomplete' value='{t['name']}'
                   style='width:16px; height:16px; accent-color:#e94560;'>
            <span style='color:rgba(255,255,255,0.75); font-size:13px;'>{t['name']}</span>
        </label>"""

    final_stretch = is_final_deadline_stretch(deadline_date)
    final_sendoff_html = build_deadline_sendoff(deadline_type, deadline_date, subject)
    adapt_link = "" if final_stretch else build_adapt_link(plan_id)
    quiz_link = build_quiz_link(plan_id)
    done_form = build_done_form(name, subject, plan_id)
    if final_stretch:
        session_update_html = build_finish_line_section(deadline_type, done_form)
    else:
        session_update_html = f"""
        <div class='section-title'>End of Session Feedback</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            When you are ready to update, click Adapt My Plan to open the adaptive update page.
        </p>

        {adapt_link}"""

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Your Study Plan — {name}</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:580px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            .stat-grid {{
                display:grid; grid-template-columns:1fr 1fr; gap:12px;
            }}
            .stat-box {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.08);
                border-radius:12px; padding:14px;
            }}
            .stat-label {{
                font-size:11px; color:rgba(255,255,255,0.4);
                text-transform:uppercase; letter-spacing:1px;
            }}
            .stat-value {{
                font-size:20px; font-weight:700; color:#fff; margin-top:4px;
            }}
            .divider {{
                height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
            }}
            select {{
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                color:#fff;
            }}
            .back-btn {{
                display:inline-block; margin-top:16px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>

        <!-- Header -->
        <div style='text-align:center; margin-bottom:28px;'>
            <span style='font-size:42px;'>📊</span>
            <h1 style='color:#fff; font-size:22px; margin-top:8px;'>Results for {name}</h1>
            <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-top:4px;'>
                Subject: {subject} &nbsp;·&nbsp;
                {deadline_type.capitalize()} in <b style='color:#fff;'>{days_left} days</b>
            </p>
        </div>

        <!-- Risk Badge -->
        <div style='text-align:center; margin-bottom:24px;'>
            <div style='display:inline-block; padding:10px 32px;
                        background:rgba(255,255,255,0.05);
                        border:2px solid {risk_color}; border-radius:50px;'>
                <span style='font-size:13px; color:rgba(255,255,255,0.5);
                             text-transform:uppercase; letter-spacing:1px;'>
                    Performance Risk
                </span>
                <div style='font-size:28px; font-weight:700;
                            color:{risk_color}; margin-top:2px;'>{risk}</div>
            </div>
        </div>

        <!-- Stats -->
        <div class='section-title'>Your Stats</div>
        <div class='stat-grid'>
            <div class='stat-box'>
                <div class='stat-label'>Study Hours / Day</div>
                <div class='stat-value'>{hours_per_day_label}</div>
            </div>
            <div class='stat-box'>
                <div class='stat-label'>Attendance</div>
                <div class='stat-value'>{attendance}%</div>
            </div>
            <div class='stat-box'>
                <div class='stat-label'>Assignments</div>
                <div class='stat-value'>{assignments_completed}/{assignments_total}</div>
            </div>
            <div class='stat-box'>
                <div class='stat-label'>Days Until {deadline_type.capitalize()}</div>
                <div class='stat-value'>{days_left}</div>
            </div>
            <div class='stat-box'>
                <div class='stat-label'>Preferred Time</div>
                <div class='stat-value'>{TIME_LABELS.get(study_time, "Evening")}</div>
            </div>
            <div class='stat-box'>
                <div class='stat-label'>Learned Best Time</div>
                <div class='stat-value'>{recommended_time_label}</div>
            </div>
        </div>

        <div style='margin-top:12px; padding:10px 12px; background:rgba(255,255,255,0.04);
                    border-left:3px solid #ffa500; border-radius:8px;
                    color:rgba(255,255,255,0.7); font-size:13px; line-height:1.5;'>
            {pattern_profile["message"]}
        </div>

        <!-- Risk Breakdown -->
        <div class='section-title'>Risk Breakdown</div>
        {proba_html}

        <!-- Topics -->
        <div class='section-title'>Topics — {len(topics)} entered</div>
        {topics_html}

        <div class='divider'></div>

        <!-- Schedule -->
        <div class='section-title'>Plan For Today</div>
        {schedule_html}
        {remaining_schedule_html}
        {final_sendoff_html}

        <div class='divider'></div>

        <!-- Quiz -->
        <div class='section-title'>🧩 Practice Questions</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            {quiz_source_note}
        </p>
        {quiz_link}

        <div class='divider'></div>

        <!-- Feedback Form -->
        {session_update_html}
        <div style='display:none;'>
        <button type='button'
                onclick="document.getElementById('adaptive-feedback-panel').style.display='block';
                         this.style.display='none';
                         document.getElementById('adaptive-feedback-panel').scrollIntoView({{behavior:'smooth', block:'start'}});"
                style='width:100%; padding:14px; margin-top:6px;
                background:linear-gradient(135deg,#e94560,#c23152);
                border:none; border-radius:12px; color:#fff;
                font-size:15px; font-weight:600; cursor:pointer;'>
            Adapt My Plan
        </button>

        <form id='adaptive-feedback-panel' action='/feedback' method='POST' style='display:none; margin-top:16px;'>
            <input type='hidden' name='name' value='{name}'>
            <input type='hidden' name='subject' value='{subject}'>
            <input type='hidden' name='topics_data' value='{json.dumps(topics)}'>
            <input type='hidden' name='deadline_type' value='{deadline_type}'>
            <input type='hidden' name='deadline_date' value='{deadline_date}'>
            <input type='hidden' name='risk' value='{risk}'>
            <input type='hidden' name='study_time' value='{recommended_time}'>
            <input type='hidden' name='plan_id' value='{plan_id}'>

            <label style='color:rgba(255,255,255,0.6); font-size:13px;
                          font-weight:500; display:block; margin-bottom:6px;'>
                How much time do you have today?
            </label>
            <input type='number' name='hours_per_day' min='0.25' max='16' step='0.25'
                   value='{hours_per_day}'
                   style='width:100%; padding:10px 14px;
                   background:rgba(255,255,255,0.07);
                   border:1px solid rgba(255,255,255,0.12);
                   border-radius:10px; color:#fff; font-size:14px;
                   margin-bottom:16px; outline:none;'>

            <label style='color:rgba(255,255,255,0.6); font-size:13px;
                          font-weight:500; display:block; margin-bottom:6px;'>
                Mood / energy right now
            </label>
            <select name='energy_level' style='width:100%; padding:10px 14px;
                border-radius:10px; font-size:14px; margin-bottom:16px; outline:none;'>
                <option value='high'>⚡ High — felt great</option>
                <option value='medium' selected>😐 Medium — okay session</option>
                <option value='low'>😴 Low — felt tired</option>
            </select>

            <label style='color:rgba(255,255,255,0.6); font-size:13px;
                          font-weight:500; display:block; margin-bottom:10px;'>
                How did you do on practice questions per topic?
            </label>
            {topic_quiz_selects}

            <label style='color:rgba(255,255,255,0.6); font-size:13px;
                          font-weight:500; display:block;
                          margin-top:16px; margin-bottom:10px;'>
                Any topics you didn't finish?
            </label>
            {topic_checkboxes}

            <button type='submit' style='width:100%; padding:14px; margin-top:16px;
                background:linear-gradient(135deg,#e94560,#c23152);
                border:none; border-radius:12px; color:#fff;
                font-size:15px; font-weight:600; cursor:pointer;'>
                Update My Plan →
            </button>
        </form>

        </div>
        <a href='/' class='back-btn'>← Start Over</a>

    </div>
    </body>
    </html>
    """


# ─────────────────────────────────────────
#  FEEDBACK
# ─────────────────────────────────────────
@app.route("/feedback", methods=["POST"])
def feedback():

    # ── Collect feedback form data ──
    name         = request.form.get("name")
    subject      = request.form.get("subject")
    energy_level = request.form.get("energy_level")
    topics_raw   = request.form.get("topics_data", "[]")
    topics       = json.loads(topics_raw)
    deadline_type = request.form.get("deadline_type", "exam")
    deadline_date = request.form.get("deadline_date")
    risk          = request.form.get("risk", "Medium")
    study_time    = request.form.get("study_time", "evening")
    plan_id       = request.form.get("plan_id")
    saved_plan    = get_plan(plan_id) if plan_id else None
    added_topic_name = ""

    new_topic_name = (request.form.get("new_topic_name") or "").strip()
    new_topic_difficulty = request.form.get("new_topic_difficulty", "okay")
    if new_topic_difficulty not in {"good", "okay", "struggling", "dont_know"}:
        new_topic_difficulty = "okay"

    if new_topic_name:
        existing_topic = next(
            (topic for topic in topics if topic.get("name", "").strip().lower() == new_topic_name.lower()),
            None,
        )
        if existing_topic:
            existing_topic["difficulty"] = new_topic_difficulty
            added_topic_name = existing_topic["name"]
        else:
            topics.append({
                "name": new_topic_name,
                "difficulty": new_topic_difficulty,
            })
            added_topic_name = new_topic_name

    try:
        hours_per_day = float(request.form.get("hours_per_day", 1))
    except (TypeError, ValueError):
        hours_per_day = 1.0

    # Quiz feedback per topic
    quiz_feedback = {}
    for t in topics:
        key = f"quiz_{t['name']}"
        val = request.form.get(key, "okay")
        quiz_feedback[t["name"]] = val

    # Incomplete topics
    incomplete_topics = request.form.getlist("incomplete")

    record_study_session(
        name              = name,
        subject           = subject,
        study_time        = study_time,
        energy_level      = energy_level,
        quiz_feedback     = quiz_feedback,
        incomplete_topics = incomplete_topics
    )
    pattern_profile = analyze_study_patterns(name, subject, study_time)
    recommended_time = pattern_profile["recommended_time"]
    recommended_time_label = pattern_profile["recommended_label"]

    # ── Run Feedback Adapter ──
    updated_topics, messages, adaptive_profile = adapt_plan(
        topics            = topics,
        energy_level      = energy_level,
        quiz_feedback     = quiz_feedback,
        incomplete_topics = incomplete_topics
    )
    if added_topic_name:
        messages.append(
            f"<b>{escape(added_topic_name)}</b>: Added to this plan and included in the new schedule."
        )
    if recommended_time != study_time:
        messages.append(
            f"<b>Study-time pattern</b>: Future sessions moved from "
            f"{TIME_LABELS.get(study_time, 'Evening')} to {recommended_time_label}."
        )
    else:
        messages.append(f"<b>Study-time pattern</b>: {pattern_profile['message']}")

    capacity_multiplier = adaptive_profile.get("capacity_multiplier", 1.0)
    adaptive_hours_per_day = max(0.5, round(hours_per_day * capacity_multiplier, 1))
    adaptive_hours_label = format_duration(adaptive_hours_per_day)
    if adaptive_hours_per_day < hours_per_day:
        messages.append(
            f"<b>Daily load adjusted</b>: Next session changes from "
            f"{format_duration(hours_per_day)} to {adaptive_hours_label} based on your energy."
        )

    today = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    if deadline_date:
        adaptive_schedule, schedule_error = generate_schedule(
            name              = name,
            subject           = subject,
            topics            = updated_topics,
            hours_per_day     = adaptive_hours_per_day,
            deadline_date_str = deadline_date,
            deadline_type     = deadline_type,
            risk              = risk,
            start_date        = today,
            adaptive_profile  = adaptive_profile,
            study_time        = recommended_time
        )
    else:
        adaptive_schedule = None
        schedule_error = "Missing deadline data, so the remaining plan could not be rebuilt."

    schedule_html, remaining_schedule_html = build_split_schedule_sections(
        adaptive_schedule,
        schedule_error,
    )
    if saved_plan:
        saved_plan.update({
            "topics": updated_topics,
            "hours_per_day": adaptive_hours_per_day,
            "deadline_type": deadline_type,
            "deadline_date": deadline_date,
            "risk": risk,
            "study_time": recommended_time,
            "adaptive_profile": adaptive_profile,
            "schedule": adaptive_schedule or [],
            "last_quiz_feedback": quiz_feedback,
        })
        save_plan(saved_plan)

    # ── Build HTML ──
    final_stretch = is_final_deadline_stretch(deadline_date)
    final_sendoff_html = build_deadline_sendoff(deadline_type, deadline_date, subject)
    focus_topic = updated_topics[0]["name"] if updated_topics else subject
    energy_mode = {
        "high": "Power mode",
        "medium": "Steady mode",
        "low": "Light mode",
    }.get(energy_level, "Steady mode")
    boost_html = f"""
    <div style='padding:18px; background:linear-gradient(135deg,rgba(0,200,100,0.16),rgba(233,69,96,0.12));
                border:1px solid rgba(255,255,255,0.12); border-radius:14px;'>
        <div style='color:#00c864; font-size:11px; font-weight:700;
                    text-transform:uppercase; letter-spacing:1.4px; margin-bottom:8px;'>
            Mini Mission Unlocked
        </div>
        <h2 style='color:#fff; font-size:20px; margin-bottom:8px;'>
            Your next win is {escape(focus_topic)}
        </h2>
        <p style='color:rgba(255,255,255,0.68); font-size:13px; line-height:1.6; margin-bottom:14px;'>
            Start with a 10-minute warmup, then follow the plan below. Small win first, momentum after.
        </p>
        <div style='display:grid; grid-template-columns:repeat(3,1fr); gap:10px;'>
            <div style='background:rgba(255,255,255,0.06); border-radius:10px; padding:10px;'>
                <div style='color:rgba(255,255,255,0.38); font-size:10px; text-transform:uppercase;'>Target</div>
                <div style='color:#fff; font-weight:700; font-size:14px; margin-top:4px;'>{adaptive_hours_label}</div>
            </div>
            <div style='background:rgba(255,255,255,0.06); border-radius:10px; padding:10px;'>
                <div style='color:rgba(255,255,255,0.38); font-size:10px; text-transform:uppercase;'>Mode</div>
                <div style='color:#fff; font-weight:700; font-size:14px; margin-top:4px;'>{energy_mode}</div>
            </div>
            <div style='background:rgba(255,255,255,0.06); border-radius:10px; padding:10px;'>
                <div style='color:rgba(255,255,255,0.38); font-size:10px; text-transform:uppercase;'>Best Time</div>
                <div style='color:#fff; font-weight:700; font-size:14px; margin-top:4px;'>{recommended_time_label}</div>
            </div>
        </div>
    </div>"""

    done_form = build_done_form(
        name,
        subject,
        saved_plan["id"] if saved_plan else None
    )
    adapt_link = (
        build_adapt_link(saved_plan["id"])
        if saved_plan and not final_stretch
        else ""
    )
    quiz_link = build_quiz_link(saved_plan["id"]) if saved_plan else ""
    if final_stretch:
        after_session_html = build_finish_line_section(deadline_type, done_form)
    else:
        after_session_html = f"""
        <div class='section-title'>After This Session</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            Keep updating this same plan after each study session. It will continue adapting until you mark it done.
        </p>
        {adapt_link}
        {done_form}"""

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Plan Updated — Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:flex-start;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:580px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
            }}
            .section-title {{
                font-size:11px; font-weight:600;
                text-transform:uppercase; letter-spacing:1.5px;
                color:#e94560; margin:24px 0 12px;
            }}
            .divider {{
                height:1px; background:rgba(255,255,255,0.07); margin:20px 0;
            }}
            .back-btn {{
                display:inline-block; margin-top:20px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.7);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>

        <div style='text-align:center; margin-bottom:28px;'>
            <span style='font-size:42px;'>🔄</span>
            <h1 style='color:#fff; font-size:22px; margin-top:8px;'>Plan Updated!</h1>
            <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-top:4px;'>
                {name} · {subject}
            </p>
        </div>

        <div class='section-title'>Study Boost</div>
        {boost_html}

        <div class='divider'></div>

        <div class='section-title'>Plan For Today</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            Daily target: {adaptive_hours_label} during {recommended_time_label}. The plan now reflects your quiz results,
            unfinished topics, energy level, study-time pattern, and deadline.
        </p>
        {schedule_html}
        {remaining_schedule_html}
        {final_sendoff_html}

        <div class='divider'></div>

        <div class='section-title'>Practice Quiz</div>
        <p style='color:rgba(255,255,255,0.4); font-size:13px; margin-bottom:16px;'>
            Take an interactive quiz and let the app check your written answers.
        </p>
        {quiz_link}

        <div class='divider'></div>

        {after_session_html}

        <a href='/' class='back-btn'>← Start a New Plan</a>

    </div>
    </body>
    </html>
    """


@app.route("/done", methods=["POST"])
def done():
    name = request.form.get("name", "Student")
    subject = request.form.get("subject", "your subject")
    plan_id = request.form.get("plan_id")
    if plan_id:
        mark_done(plan_id)

    return f"""
    <!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Plan Complete - Study Planner</title>
        <style>
            * {{ box-sizing:border-box; margin:0; padding:0; }}
            body {{
                font-family:'Segoe UI', Arial, sans-serif;
                min-height:100vh;
                background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);
                display:flex; align-items:center;
                justify-content:center; padding:40px 20px;
            }}
            .card {{
                background:rgba(255,255,255,0.05);
                border:1px solid rgba(255,255,255,0.1);
                border-radius:20px; padding:40px;
                width:100%; max-width:520px;
                box-shadow:0 25px 50px rgba(0,0,0,0.4);
                text-align:center;
            }}
            .back-btn {{
                display:inline-block; margin-top:22px;
                padding:12px 24px;
                background:rgba(255,255,255,0.07);
                border:1px solid rgba(255,255,255,0.12);
                border-radius:10px; color:rgba(255,255,255,0.82);
                text-decoration:none; font-size:14px;
            }}
            .back-btn:hover {{ background:rgba(255,255,255,0.12); color:#fff; }}
        </style>
    </head>
    <body>
    <div class='card'>
        <h1 style='color:#fff; font-size:24px; margin-bottom:10px;'>Plan Completed</h1>
        <p style='color:rgba(255,255,255,0.62); font-size:14px; line-height:1.6;'>
            Nice work, {name}. You made it through {subject}. That counts.
            Come back whenever you're ready for round two.
        </p>
        <a href='/' class='back-btn'>Start a New Plan</a>
    </div>
    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(debug=True)
