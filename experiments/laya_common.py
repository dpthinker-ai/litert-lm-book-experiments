"""Host side of the Laya multilingual LiteRT graphs for the decision-model chapter (ROADMAP appendix 5, D13).

Model files: litert-community/Laya-Multilingual-LiteRT at revision 058cbf34ed2c6a2854ec60e9534c229d08740387
(checkpoint convaiinnovations/laya 1c5edc17, multilingual subfolder), downloaded to tmp/laya/ml/.
The prompt builder and the decoder follow HOST_CONTRACT.md and laya_host.py of that revision. Differences from
laya_host.py: the tokenizer is loaded with the `tokenizers` package (0.23.2, the version the package NOTICE names)
instead of transformers.AutoTokenizer, and the arithmetic uses the Python math module instead of NumPy. The
embedding lookup and both graph calls run in laya_run.cc on the LiteRT C API of the runtime that LiteRT-LM v0.17.0
ships (decision D13a).

The dataset is experiments/fixtures/decide/notifications.json (the same 35 notifications as the E2B experiments).
Each notification gets three questions: alert (noul), category (choice, five labels) and urgency (score, five levels
for grades 1 to 5). SCHEMAS holds the question wordings; `zh` mirrors the wording of the E2B prompts. VARIANTS pairs
a wording with the language of the notification text; `en_text` uses the English translations of
fixtures/decide/notifications_en.json.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
ASSETS = REPO / "tmp/laya/ml"
REVISION = "058cbf34ed2c6a2854ec60e9534c229d08740387"
CHECKPOINT = "1c5edc17a7acd8701df6fc341c0d179f1c62c982"
QTYPES = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES = {v: k for k, v in QTYPES.items()}
PAD, SEP, CLS, MASK = 0, 1, 2, 4
HEAD_MAX_LEN = 256

DATA = json.loads((ROOT / "fixtures/decide/notifications.json").read_text())
ITEMS = DATA["items"]
TEXTS_EN = json.loads((ROOT / "fixtures/decide/notifications_en.json").read_text())["texts"]
KINDS = ("alert", "category", "urgency")
CATEGORIES = ("工作", "私人", "快递", "安全", "广告")
CATEGORIES_EN = {"工作": "work", "私人": "personal", "快递": "delivery", "安全": "security", "广告": "advertising"}

# Question variants. Each maps a kind to a Laya question in the public schema (type, instructions, criteria) and a
# function from the model's answer to the dataset label.
SCHEMAS = {
    # zh: Chinese instructions, the E2B labels as the options, no descriptions; urgency levels carry only the
    # information the E2B prompt gave ("1 最低，5 最高").
    "zh": {
        "alert": {"type": "noul", "instructions": "这条通知需要立即提醒用户吗？",
                  "criteria": {"false": "否", "true": "是"}},
        "category": {"type": "choice", "instructions": "这条通知属于哪一类？",
                     "criteria": {c: None for c in CATEGORIES}},
        "urgency": {"type": "score", "instructions": "这条通知的紧急程度是几级？",
                    "criteria": ["1 级（最低）", "2 级", "3 级", "4 级", "5 级（最高）"]},
    },
    # zh_rubric: the same, with the labelling rubric of the dataset written into the options.
    "zh_rubric": {
        "alert": {"type": "noul", "instructions": "这条通知需要立即提醒用户吗？",
                  "criteria": {"false": "否，用户稍后再看也可以", "true": "是，用户需要在几分钟内处理，或有人正在等待"}},
        "category": {"type": "choice", "instructions": "这条通知属于哪一类？",
                     "criteria": {"工作": "同事、会议、工作系统", "私人": "家人、朋友、熟人",
                                  "快递": "包裹、驿站、派送", "安全": "账户、登录、验证码、资金风险",
                                  "广告": "促销、优惠、营销"}},
        "urgency": {"type": "score", "instructions": "这条通知的紧急程度是几级？",
                    "criteria": ["不需要处理", "几天内处理，或仅供了解", "今天内处理", "一小时内处理",
                                 "几分钟内必须处理"]},
    },
    # en: English instructions and options (the languages the model card validated), Chinese notification text.
    "en": {
        "alert": {"type": "noul", "instructions": "Should this phone notification interrupt the user right now?"},
        "category": {"type": "choice", "instructions": "Which category does this phone notification belong to?",
                     "criteria": {CATEGORIES_EN[c]: None for c in CATEGORIES}},
        "urgency": {"type": "score", "instructions": "How urgent is this phone notification?",
                    "criteria": ["no action needed", "within days, or for information", "today",
                                 "within about an hour", "within minutes"]},
    },
}


# Question variants of the experiments: name -> (schema, language of the notification text).
VARIANTS = {"zh": ("zh", "zh"), "zh_rubric": ("zh_rubric", "zh"), "en": ("en", "zh"), "en_text": ("en", "en")}


def text_of(item, language):
    return item["text"] if language == "zh" else TEXTS_EN[str(item["id"])]


def label_of(kind, schema_name, answer):
    """Map a decoded answer to the dataset label (the argmax option)."""
    if kind == "alert":
        return "是" if answer["p"][1] > answer["p"][0] else "否"
    if kind == "category":
        keys = list(SCHEMAS[schema_name]["category"]["criteria"])
        choice = keys[max(range(len(keys)), key=lambda i: answer["p"][i])]
        return {v: k for k, v in CATEGORIES_EN.items()}.get(choice, choice)
    return str(1 + max(range(5), key=lambda i: answer["p"][i]))


def display_labels(schema_name, kind):
    """Option names in dataset terms, for printed output (no spaces)."""
    if kind == "alert":
        return ["否", "是"]
    if kind == "urgency":
        return ["1", "2", "3", "4", "5"]
    back = {v: k for k, v in CATEGORIES_EN.items()}
    return [back.get(k, k) for k in SCHEMAS[schema_name]["category"]["criteria"]]


def load_tokenizer(assets=ASSETS):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(assets) / "tokenizer.json"))
    assert tok.token_to_id("<pad>") == PAD and tok.token_to_id("<eos>") == SEP
    assert tok.token_to_id("<bos>") == CLS and tok.token_to_id("<mask>") == MASK
    return tok


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


# Builder: HOST_CONTRACT.md section B and laya_host.py render_criterion, render_options, build_sequence.

def serialize_state(state):
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def render_criterion(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)


def to_internal(qdef):
    t = qdef["type"]
    crit = qdef.get("criteria")
    if t == "choice" and isinstance(crit, list):
        crit = {c: None for c in crit}
    ins = qdef["instructions"]
    if not isinstance(ins, str):
        ins = json.dumps(ins)
    return {"t": t, "ins": ins, "crit": crit}


def render_options(q):
    t, crit = q["t"], q.get("crit")
    if t == "choice":
        return [k if v is None or v == "" else "%s: %s" % (k, render_criterion(v)) for k, v in crit.items()]
    if t == "score":
        return ["level %d: %s" % (i, render_criterion(c)) for i, c in enumerate(crit)]
    crit = crit or {}
    false_crit, true_crit = crit.get("false"), crit.get("true")
    return [
        "false: " + (render_criterion(false_crit) if false_crit not in (None, "") else "no, the statement does not hold"),
        "true: " + (render_criterion(true_crit) if true_crit not in (None, "") else "yes, the statement holds"),
    ]


def build_sequence(tok, state, q, max_len, head_max_len=HEAD_MAX_LEN):
    """[CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP], cut to max_len."""
    opts = render_options(q)
    ins = str(q["ins"]).replace("<mask>", " ")
    head_ids = encode(tok, "%s question: %s" % (q["t"], ins))
    opt_ids = [[MASK] + encode(tok, " " + o.replace("<mask>", " "))[:48] for o in opts]
    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    head_ids = head_ids[: max(8, opt_budget)]
    ids = [CLS] + head_ids + [SEP]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(SEP)
    room = max(0, max_len - len(ids) - 1)
    st = encode(tok, serialize_state(state).replace("<mask>", " "))[:room]
    ids = ids + st + [SEP]
    ids, markers = ids[:max_len], [m for m in markers if m < max_len]
    if len(markers) != len(opts):
        raise ValueError("options do not fit in the window")
    return ids, markers


def request_line(qid, qdef, ids, markers):
    """One line of the laya_run input: qid qtype length k ids... markers..."""
    return " ".join(map(str, [qid, QTYPES[qdef["type"]], len(ids), len(markers), *ids, *markers]))


# Decoder: HOST_CONTRACT.md section D and laya_host.py (softmax, act_features, probabilities, confidence).

def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def temperature(calibration, qtype, k):
    size = "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"
    bucket = "%s:%s" % (qtype, size)
    return calibration.get("temperature_by_options", {}).get(
        bucket, calibration.get("temperature", [1.0, 1.0, 1.0])[QTYPES[qtype]]), bucket


def confidence(p):
    k = len(p)
    if k < 2:
        return 1.0
    ent = -sum(v * math.log(min(max(v, 1e-12), 1.0)) for v in p)
    return min(max(1.0 - ent / math.log(k), 0.0), 1.0)


def decode(raw, act_logits, qtype, calibration=None):
    """Probabilities at T=1 and calibrated, the act probability and the confidence."""
    t, bucket = temperature(calibration or {}, qtype, len(raw))
    p = softmax([v / max(1e-3, float(t)) for v in raw])
    out = {"p1": softmax(raw), "p": p, "t": t, "bucket": bucket, "act_probability": softmax(act_logits)[0]}
    out["confidence"] = max(p[1], 1 - p[1]) if qtype == "noul" else confidence(p)
    if qtype == "score":
        out["score"] = sum(i * v for i, v in enumerate(p))
    return out


def load_calibration(assets=ASSETS):
    return json.loads((Path(assets) / "laya_ml_calibration.json").read_text())


# The card's minimal example (README.md, "Minimal usage"): printed refund 0.9954, help 0.0046, confidence 0.958,
# act_probability 1.0, 37 input tokens.
CARD_EXAMPLE = {
    "state": "同じ支払いが二重に請求されました。返金をお願いします。",
    "question": {"type": "choice", "instructions": "What does the customer need?",
                 "criteria": {"refund": "money returned", "help": "technical help"}},
    "expected": {"probabilities": [0.9954, 0.0046], "confidence": 0.958, "act_probability": 1.0, "input_tokens": 37},
}
