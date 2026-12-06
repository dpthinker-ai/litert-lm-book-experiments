"""Shared definitions for the decision-chapter experiments (ROADMAP appendix 5).

The dataset is experiments/fixtures/decide/notifications.json: 35 self-authored phone notifications, each with three
labels (alert 是/否, category 工作/私人/快递/安全/广告, urgency 1-5). Every label is a single token after the model-turn
prefix of the Gemma 4 E2B chat template (decide_e1b.py, part `labels`), so a decision takes one decode step.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "fixtures/decide/notifications.json").read_text())
ITEMS = DATA["items"]
QUESTIONS = DATA["questions"]
KINDS = ("alert", "category", "urgency")
ACK = "好"

# E2 uses four items per category, the first four of each in file order.
E2_IDS = [i["id"] for c in ("安全", "广告", "快递", "工作", "私人") for i in [x for x in ITEMS if x["category"] == c][:4]]
# E3 digests: the first K notifications, questions about the first q of them (alert question).
E3_SIZES = (12, 24, 35)
E3_QUESTIONS = (1, 4, 12)

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "alert": {"type": "string", "enum": QUESTIONS["alert"]["labels"]},
        "category": {"type": "string", "enum": QUESTIONS["category"]["labels"]},
        "urgency": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["alert", "category", "urgency"],
    "additionalProperties": False,
}


def item(item_id):
    return next(x for x in ITEMS if x["id"] == item_id)


def question_message(text, kind):
    q = QUESTIONS[kind]
    return DATA["message_format"].replace("\\n", "\n").format(text=text, question=q["question"], options=q["options"])


def regex(kind):
    return "|".join(QUESTIONS[kind]["labels"])


def json_message(text):
    return (f"下面是一条手机通知。\n通知：{text}\n"
            "请判断三件事：这条通知是否需要立即提醒用户（是或否），属于哪一类（工作、私人、快递、安全、广告），"
            "紧急程度是几级（1 最低，5 最高）。只输出一个 JSON 对象，键为 alert、category、urgency。")


def state_message(text):
    return f"下面是一条手机通知。\n通知：{text}\n先只回答“{ACK}”。"


def followup_message(kind):
    q = QUESTIONS[kind]
    return f"关于这条通知：{q['question']}\n只回答{q['options']}。"


def digest_message(k):
    lines = "\n".join(f"{n + 1}. {x['text']}" for n, x in enumerate(ITEMS[:k]))
    return f"下面是今天的 {k} 条手机通知。\n{lines}\n先只回答“{ACK}”。"


def digest_question(n):
    return f"第 {n} 条通知需要立即提醒用户吗？只回答“是”或“否”。"


def digest_separate_message(k, n):
    lines = "\n".join(f"{m + 1}. {x['text']}" for m, x in enumerate(ITEMS[:k]))
    return f"下面是今天的 {k} 条手机通知。\n{lines}\n{digest_question(n)}"
