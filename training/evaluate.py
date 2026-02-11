import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter, defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_DIR = "outputs/qwen25-3b-saas-support-qlora"
VAL_PATH = "data/val2_bal.jsonl"

# allowed labels (so we can validate model output)
CATEGORIES = [
    "login_access",
    "billing_refund",
    "billing_invoice",
    "subscription_plan",
    "bug_report",
    "performance",
    "integration_api",
    "data_privacy",
    "feature_request",
    "how_to",
    "account_security",
    "other",
]
PRIORITIES = ["low", "medium", "high", "urgent"]
SENTIMENTS = ["calm", "frustrated", "angry"]
LANGS = ["en", "fr"]

REQUIRED_KEYS = {"language", "category", "priority", "sentiment", "confidence", "missing_info", "reply"}

SYSTEM_PROMPT = (
    "You are a SaaS customer support agent.\n"
    "Return ONLY ONE JSON object. No markdown, no extra text.\n"
    "The JSON MUST contain exactly these keys with these TYPES:\n"
    "- language: string, one of ['en','fr']\n"
    "- category: string, one of ['login_access','billing_refund','billing_invoice','subscription_plan','bug_report','performance','integration_api','data_privacy','feature_request','how_to','account_security','other']\n"
    "- priority: string, one of ['low','medium','high','urgent']\n"
    "- sentiment: string, one of ['calm','frustrated','angry']\n"
    "- confidence: number between 0 and 1\n"
    "- missing_info: array of strings\n"
    "- reply: string\n"
    "If you are unsure, still fill the fields correctly.\n"
)

def extract_all_json_objects(text: str) -> List[Dict[str, Any]]:
    # try to pull any JSON objects from the model output
    objs: List[Dict[str, Any]] = []
    i = 0
    while i < len(text):
        start = text.find("{", i)
        if start == -1:
            break

        in_str = False
        escape = False
        depth = 0
        end = None

        # brace counting to find matching { ... }
        for j in range(start, len(text)):
            ch = text[j]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            else:
                if ch == '"':
                    in_str = True
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break

        if end is None:
            break

        candidate = text[start : end + 1].strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                objs.append(parsed)
        except Exception:
            pass

        i = end + 1

    return objs

def schema_valid(obj: Dict[str, Any]) -> Tuple[bool, List[str]]:
    # check if the prediction has correct keys + values
    errs: List[str] = []

    missing = REQUIRED_KEYS - set(obj.keys())
    if missing:
        errs.append(f"missing keys {sorted(missing)}")

    extra = set(obj.keys()) - REQUIRED_KEYS
    if extra:
        errs.append(f"extra keys {sorted(extra)}")

    if obj.get("language") not in LANGS:
        errs.append(f"bad language {obj.get('language')}")
    if obj.get("category") not in CATEGORIES:
        errs.append(f"bad category {obj.get('category')}")
    if obj.get("priority") not in PRIORITIES:
        errs.append(f"bad priority {obj.get('priority')}")
    if obj.get("sentiment") not in SENTIMENTS:
        errs.append(f"bad sentiment {obj.get('sentiment')}")

    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)):
        errs.append("confidence not numeric")
    else:
        if conf < 0.0 or conf > 1.0:
            errs.append(f"confidence out of range {conf}")

    mi = obj.get("missing_info")
    if not isinstance(mi, list) or not all(isinstance(x, str) for x in mi):
        errs.append("missing_info must be list[str]")

    rep = obj.get("reply")
    if not isinstance(rep, str) or len(rep.strip()) < 10:
        errs.append("reply too short / not string")

    return (len(errs) == 0), errs

def load_model(adapter_dir: str):
    # load base model in 4bit and attach the adapter
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Evaluation expects GPU for 4-bit.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map={"": 0},
        quantization_config=bnb_config,
        dtype=torch.float16,
        max_memory={0: "5.6GiB"},
    )

    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer

@torch.no_grad()
def predict(model, tokenizer, ticket_text: str, tier: str = "pro") -> Tuple[Optional[Dict[str, Any]], str]:
    # run inference and return parsed JSON (if possible)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Ticket (language: auto, tier: {tier}):\n{ticket_text}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=min(tokenizer.model_max_length, 2048),
    ).to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    raw = tokenizer.decode(out[0], skip_special_tokens=True)

    objs = extract_all_json_objects(raw)
    if not objs:
        return None, raw

    return objs[-1], raw

def accuracy(pairs: List[Tuple[str, str]]) -> float:
    # basic exact-match accuracy
    if not pairs:
        return 0.0
    correct = sum(1 for gt, pred in pairs if gt == pred)
    return correct / len(pairs)

def print_top_confusions(pairs: List[Tuple[str, str]], title: str, top_n: int = 10):
    # show the most common mistakes
    counts = Counter()
    for gt, pred in pairs:
        if gt != pred:
            counts[(gt, pred)] += 1

    print(f"\n{title} — top confusions:")
    if not counts:
        print("  (none)")
        return
    for (gt, pred), c in counts.most_common(top_n):
        print(f"  {gt:18s} -> {pred:18s}  ({c})")

def main():
    adapter_dir = ADAPTER_DIR
    val_path = Path(VAL_PATH)

    if not Path(adapter_dir).exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation file not found: {val_path}")

    model, tokenizer = load_model(adapter_dir)

    # load validation samples
    rows = []
    with val_path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    total = len(rows)
    json_parse_ok = 0
    schema_ok = 0

    lang_pairs: List[Tuple[str, str]] = []
    cat_pairs: List[Tuple[str, str]] = []
    pr_pairs: List[Tuple[str, str]] = []
    sent_pairs: List[Tuple[str, str]] = []

    invalid_examples: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        user_msg = next(m for m in row["messages"] if m["role"] == "user")["content"]
        gold = row["response"]

        pred_obj, raw = predict(model, tokenizer, ticket_text=user_msg, tier="pro")

        if pred_obj is None:
            invalid_examples.append({"idx": idx, "reason": "no_json_found", "raw": raw[:600]})
            continue

        json_parse_ok += 1

        ok, errs = schema_valid(pred_obj)
        if not ok:
            invalid_examples.append({"idx": idx, "reason": "schema_invalid", "errors": errs, "pred": pred_obj, "raw": raw[:600]})
            continue

        schema_ok += 1

        # store label pairs for accuracy
        lang_pairs.append((gold["language"], pred_obj["language"]))
        cat_pairs.append((gold["category"], pred_obj["category"]))
        pr_pairs.append((gold["priority"], pred_obj["priority"]))
        sent_pairs.append((gold["sentiment"], pred_obj["sentiment"]))

    print("\n" + "=" * 80)
    print("EVALUATION REPORT")
    print("=" * 80)
    print(f"Validation samples: {total}")
    print(f"JSON parse OK:      {json_parse_ok}/{total}  ({json_parse_ok/total:.1%})")
    print(f"Schema valid OK:    {schema_ok}/{total}  ({schema_ok/total:.1%})")

    if schema_ok > 0:
        print("\nField accuracies (on schema-valid outputs only):")
        print(f"  language_accuracy:  {accuracy(lang_pairs):.1%}  (n={len(lang_pairs)})")
        print(f"  category_accuracy:  {accuracy(cat_pairs):.1%}  (n={len(cat_pairs)})")
        print(f"  priority_accuracy:  {accuracy(pr_pairs):.1%}  (n={len(pr_pairs)})")
        print(f"  sentiment_accuracy: {accuracy(sent_pairs):.1%}  (n={len(sent_pairs)})")

        print_top_confusions(cat_pairs, "Category")
        print_top_confusions(pr_pairs, "Priority")
        print_top_confusions(sent_pairs, "Sentiment")

    if invalid_examples:
        print("\n" + "-" * 80)
        print(f"Sample invalid outputs (showing up to 5 of {len(invalid_examples)}):")
        for ex in invalid_examples[:5]:
            print(f"\n# idx={ex['idx']} reason={ex['reason']}")
            if "errors" in ex:
                print("errors:", ex["errors"])
            if "pred" in ex:
                print("pred:", ex["pred"])
            print("raw (truncated):")
            print(ex["raw"])

if __name__ == "__main__":
    main()
