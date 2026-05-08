import json
import os
import uuid
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE_PATH = os.path.join(BASE_DIR, "data", "active_plans.json")


def _empty_store():
    return {"plans": []}


def _load_store():
    if not os.path.exists(STORE_PATH):
        return _empty_store()

    try:
        with open(STORE_PATH, "r", encoding="utf-8") as store_file:
            store = json.load(store_file)
    except (json.JSONDecodeError, OSError):
        return _empty_store()

    if not isinstance(store, dict) or not isinstance(store.get("plans"), list):
        return _empty_store()

    return store


def _save_store(store):
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    with open(STORE_PATH, "w", encoding="utf-8") as store_file:
        json.dump(store, store_file, indent=2)


def list_active_plans():
    store = _load_store()
    plans = [plan for plan in store["plans"] if plan.get("status") == "active"]
    return sorted(plans, key=lambda plan: plan.get("updated_at", ""), reverse=True)


def get_plan(plan_id):
    store = _load_store()
    for plan in store["plans"]:
        if plan.get("id") == plan_id:
            return plan
    return None


def save_plan(plan):
    store = _load_store()
    plan = dict(plan)
    plan.setdefault("id", uuid.uuid4().hex[:10])
    plan.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    plan["updated_at"] = datetime.now().isoformat(timespec="seconds")
    plan.setdefault("status", "active")

    plans = store["plans"]
    for index, existing_plan in enumerate(plans):
        if existing_plan.get("id") == plan["id"]:
            plans[index] = plan
            _save_store(store)
            return plan

    plans.append(plan)
    _save_store(store)
    return plan


def create_plan(**fields):
    plan = {
        "id": uuid.uuid4().hex[:10],
        "status": "active",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    plan.update(fields)
    return save_plan(plan)


def mark_done(plan_id):
    plan = get_plan(plan_id)
    if not plan:
        return None

    plan["status"] = "done"
    return save_plan(plan)
