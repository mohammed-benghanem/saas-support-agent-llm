import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_DIR = "outputs/qwen25-3b-saas-support-qlora"

# required JSON structure
REQUIRED_KEYS = {
    "language",
    "category",
    "priority",
    "sentiment",
    "confidence",
    "missing_info",
    "reply",
}

ALLOWED_LANG = {"en", "fr"}
ALLOWED_PRIORITY = {"low", "medium", "high", "urgent"}
ALLOWED_SENTIMENT = {"calm", "frustrated", "angry"}
ALLOWED_CATEGORY = {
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
}

# instruction given to the model
SYSTEM_PROMPT = (
    "You are a SaaS customer support agent. "
    "Classify the ticket and draft a reply. "
    "Return ONLY a JSON object with exactly these keys:\n"
    "- language: 'en' or 'fr'\n"
    "- category: one of [login_access, billing_refund, billing_invoice, subscription_plan, bug_report, performance, integration_api, data_privacy, feature_request, how_to, account_security, other]\n"
    "- priority: one of [low, medium, high, urgent]\n"
    "- sentiment: one of [calm, frustrated, angry]\n"
    "- confidence: number between 0 and 1\n"
    "- missing_info: array of strings\n"
    "- reply: string\n"
    "Do not include any extra keys. Do not include any text outside JSON."
)

def extract_all_json_objects(text: str) -> List[Dict[str, Any]]:
    """
    Extract all JSON objects from model output.
    """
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

        # simple brace counting to detect full JSON object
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


def validate_schema(obj: Dict[str, Any]) -> Tuple[bool, List[str]]:
    # check if JSON matches required schema
    errs: List[str] = []

    missing = REQUIRED_KEYS - set(obj.keys())
    if missing:
        errs.append(f"Missing keys: {sorted(missing)}")

    lang = obj.get("language")
    if lang is not None and lang not in ALLOWED_LANG:
        errs.append(f"language invalid: {lang}")

    cat = obj.get("category")
    if cat is not None and cat not in ALLOWED_CATEGORY:
        errs.append(f"category invalid: {cat}")

    pr = obj.get("priority")
    if pr is not None and pr not in ALLOWED_PRIORITY:
        errs.append(f"priority invalid: {pr}")

    sent = obj.get("sentiment")
    if sent is not None and sent not in ALLOWED_SENTIMENT:
        errs.append(f"sentiment invalid: {sent}")

    conf = obj.get("confidence")
    if conf is not None:
        if not isinstance(conf, (int, float)):
            errs.append(f"confidence not numeric: {type(conf)}")
        elif conf < 0.0 or conf > 1.0:
            errs.append(f"confidence out of range: {conf}")

    mi = obj.get("missing_info")
    if mi is not None:
        if not isinstance(mi, list) or not all(isinstance(x, str) for x in mi):
            errs.append("missing_info must be a list[str]")

    rep = obj.get("reply")
    if rep is not None:
        if not isinstance(rep, str) or len(rep.strip()) < 10:
            errs.append("reply must be a non-empty string (>=10 chars)")

    extra = set(obj.keys()) - REQUIRED_KEYS
    if extra:
        errs.append(f"Extra keys not allowed: {sorted(extra)}")

    return (len(errs) == 0), errs


def load_model(adapter_dir: str):
    # load base model in 4-bit and attach LoRA adapter
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Inference expects GPU for 4-bit.")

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
def generate_raw(model, tokenizer, ticket_text: str, tier: str = "pro") -> str:
    # build chat messages for the model
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Ticket (language: auto, tier: {tier}):\n{ticket_text}"},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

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

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text.strip()


def pick_best_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    # pick the first valid JSON from model output
    objs = extract_all_json_objects(raw_text)
    if not objs:
        return None, ["No JSON object found in output."]

    for obj in objs:
        ok, errs = validate_schema(obj)
        if ok:
            return obj, []

    last = objs[-1]
    ok, errs = validate_schema(last)
    return last, errs


def main():
    adapter_dir = ADAPTER_DIR
    if not Path(adapter_dir).exists():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_dir}\n"
            "Update ADAPTER_DIR at top of script to point to your outputs folder."
        )

    model, tokenizer = load_model(adapter_dir)

    # simple test tickets
    tests = [
        (
            "EN login issue",
            "Subject: Locked out\n\nHi, I can’t log in since this morning. My 2FA codes are rejected and I’m locked out. "
            "I tried Chrome and Edge. Please help ASAP.",
        ),
        (
            "FR facture",
            "Objet : Facture\n\nBonjour, je voudrais télécharger la facture de janvier et modifier l’email de facturation. "
            "Je suis sur l’offre Pro. Merci.",
        ),
        (
            "EN API 401",
            "Subject: API 401\n\nOur requests started returning 401 since yesterday. We didn’t change anything. "
            "Can you check if our API key was revoked?",
        ),
    ]

    passed = 0
    for name, ticket in tests:
        print("\n" + "=" * 80)
        print(f"TEST: {name}")
        print("-" * 80)

        raw = generate_raw(model, tokenizer, ticket_text=ticket, tier="pro")
        print("MODEL OUTPUT (raw):")
        print(raw)

        obj, errs = pick_best_json(raw)
        if obj is None:
            print("\n❌ JSON PARSE: FAIL")
            for e in errs:
                print(" -", e)
            continue

        ok = len(errs) == 0
        if ok:
            passed += 1
            print("\n✅ JSON VALIDATION: PASS")
            print(json.dumps(obj, ensure_ascii=False, indent=2))
        else:
            print("\n❌ JSON VALIDATION: FAIL")
            for e in errs:
                print(" -", e)
            print(json.dumps(obj, ensure_ascii=False, indent=2))

    print("\n" + "=" * 80)
    print(f"RESULT: {passed}/{len(tests)} tests passed JSON validity checks.")


if __name__ == "__main__":
    main()
