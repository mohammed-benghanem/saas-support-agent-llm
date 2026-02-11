import json
import random
from pathlib import Path

random.seed(42)  # fix randomness so results are reproducible

IN_TRAIN = Path("data/train2.jsonl")
IN_VAL = Path("data/val2.jsonl")
OUT_TRAIN = Path("data/train2_bal.jsonl")
OUT_VAL = Path("data/val2_bal.jsonl")

# some example sentences to clearly indicate priority
HIGH_CUES_EN = [
    "This blocks our whole team.",
    "Multiple users are affected and we have a deadline today.",
    "This is a critical issue with major impact.",
]
LOW_CUES_EN = [
    "Not urgent, just a quick question when you have time.",
    "This is nice-to-have and not urgent.",
    "No rush on this one.",
]

HIGH_CUES_FR = [
    "Cela bloque toute l’équipe.",
    "Plusieurs utilisateurs sont impactés et nous avons un délai aujourd’hui.",
    "C’est critique avec un impact important.",
]
LOW_CUES_FR = [
    "Ce n’est pas urgent, juste une question quand vous pouvez.",
    "C’est une amélioration, pas urgent.",
    "Pas de presse.",
]

def pick_priority(lang: str, text: str, category: str) -> str:
    t = text.lower()

    # check urgent keywords first
    urgent_en = ["locked out", "2fa", "cannot access", "production down", "outage", "hacked", "security breach", "payment failed"]
    urgent_fr = ["bloqué", "2fa", "impossible", "panne", "incident", "piraté", "fail"]

    if lang == "fr" and any(x in t for x in urgent_fr):
        return "urgent"
    if lang == "en" and any(x in t for x in urgent_en):
        return "urgent"
    if category == "account_security":
        return "urgent"
    if category == "login_access" and ("locked out" in t or "2fa" in t or "cannot" in t or "impossible" in t):
        return "urgent"

    # then check high priority keywords
    high_en = ["blocks our whole team", "multiple users", "deadline today", "critical", "major impact"]
    high_fr = ["bloque toute l’équipe", "plusieurs utilisateurs", "délai", "critique", "impact important"]

    if lang == "fr" and any(x in t for x in high_fr):
        return "high"
    if lang == "en" and any(x in t for x in high_en):
        return "high"

    # then check low priority keywords
    low_en = ["not urgent", "no rush", "nice-to-have", "when you have time"]
    low_fr = ["pas urgent", "pas de presse", "quand vous pouvez", "amélioration"]

    if lang == "fr" and any(x in t for x in low_fr):
        return "low"
    if lang == "en" and any(x in t for x in low_en):
        return "low"

    return "medium"  # default


def rebalance(rows):
    n = len(rows)

    # target percentage for high and low
    target_high = int(0.25 * n)
    target_low = int(0.20 * n)

    # only change samples that are medium
    medium_idxs = [i for i, r in enumerate(rows) if r["response"]["priority"] == "medium"]

    random.shuffle(medium_idxs)

    # convert some medium to high
    for idx in medium_idxs[:target_high]:
        r = rows[idx]
        lang = r["response"]["language"]
        user_text = next(m for m in r["messages"] if m["role"] == "user")["content"]
        cue = random.choice(HIGH_CUES_FR if lang == "fr" else HIGH_CUES_EN)

        user_text = user_text.strip() + "\n\n" + cue

        for m in r["messages"]:
            if m["role"] == "user":
                m["content"] = user_text

        r["response"]["priority"] = pick_priority(lang, user_text, r["response"]["category"])

    # convert some medium to low
    for idx in medium_idxs[target_high:target_high + target_low]:
        r = rows[idx]
        lang = r["response"]["language"]
        user_text = next(m for m in r["messages"] if m["role"] == "user")["content"]
        cue = random.choice(LOW_CUES_FR if lang == "fr" else LOW_CUES_EN)

        user_text = user_text.strip() + "\n\n" + cue

        for m in r["messages"]:
            if m["role"] == "user":
                m["content"] = user_text

        r["response"]["priority"] = pick_priority(lang, user_text, r["response"]["category"])

    return rows


def dist(rows):
    from collections import Counter
    c = Counter(r["response"]["priority"] for r in rows)
    return dict(c)


def load(path: Path):
    # load jsonl file
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def save(path: Path, rows):
    # save back to jsonl
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8"
    )


def main():
    train = load(IN_TRAIN)
    val = load(IN_VAL)

    # rebalance priority distribution
    train = rebalance(train)
    val = rebalance(val)

    save(OUT_TRAIN, train)
    save(OUT_VAL, val)

    print("Wrote:")
    print(f"  {OUT_TRAIN} ({len(train)} rows)")
    print(f"  {OUT_VAL} ({len(val)} rows)")
    print("\nPriority distribution (train):", dist(train))
    print("Priority distribution (val):  ", dist(val))


if __name__ == "__main__":
    main()
