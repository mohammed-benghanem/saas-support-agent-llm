import json
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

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

REPAIR_PROMPT = (
    "Your previous output did not match the required schema.\n"
    "Return ONLY a corrected JSON object with the exact required keys and correct types.\n"
    "No extra keys. No extra text."
)

REQUIRED_KEYS = {"language","category","priority","sentiment","confidence","missing_info","reply"}
ALLOWED_LANG = {"en","fr"}
ALLOWED_CATEGORY = {
    "login_access","billing_refund","billing_invoice","subscription_plan","bug_report",
    "performance","integration_api","data_privacy","feature_request","how_to",
    "account_security","other"
}
ALLOWED_PRIORITY = {"low","medium","high","urgent"}
ALLOWED_SENTIMENT = {"calm","frustrated","angry"}


def extract_all_json_objects(text: str) -> List[Dict[str, Any]]:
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

        candidate = text[start:end+1].strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                objs.append(parsed)
        except Exception:
            pass

        i = end + 1

    return objs


def schema_valid(obj: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if set(obj.keys()) != REQUIRED_KEYS:
        missing = REQUIRED_KEYS - set(obj.keys())
        extra = set(obj.keys()) - REQUIRED_KEYS
        if missing:
            errs.append(f"missing keys {sorted(missing)}")
        if extra:
            errs.append(f"extra keys {sorted(extra)}")

    if obj.get("language") not in ALLOWED_LANG:
        errs.append("bad language")
    if obj.get("category") not in ALLOWED_CATEGORY:
        errs.append("bad category")
    if obj.get("priority") not in ALLOWED_PRIORITY:
        errs.append("bad priority")
    if obj.get("sentiment") not in ALLOWED_SENTIMENT:
        errs.append("bad sentiment")

    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or conf < 0.0 or conf > 1.0:
        errs.append("bad confidence")

    mi = obj.get("missing_info")
    if not isinstance(mi, list) or not all(isinstance(x, str) for x in mi):
        errs.append("bad missing_info")

    rep = obj.get("reply")
    if not isinstance(rep, str) or len(rep.strip()) < 10:
        errs.append("bad reply")

    return (len(errs) == 0), errs


class SupportAgentModel:
    def __init__(self, adapter_dir: str, max_new_tokens: int = 220):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available. Needs NVIDIA GPU + CUDA.")

        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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

        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    @torch.no_grad()
    def _generate(self, system_prompt: str, user_text: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=min(self.tokenizer.model_max_length, 2048),
        ).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            min_new_tokens=30,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        return self.tokenizer.decode(out[0], skip_special_tokens=True)

    def analyze(self, ticket_text: str, tier: str = "pro") -> Dict[str, Any]:
        user_payload = f"Ticket (language: auto, tier: {tier}):\n{ticket_text}"

        raw1 = self._generate(SYSTEM_PROMPT, user_payload)
        objs1 = extract_all_json_objects(raw1)
        if objs1:
            cand = objs1[-1]
            ok, _ = schema_valid(cand)
            if ok:
                return cand

        
        raw2 = self._generate(
            REPAIR_PROMPT,
            f"Original ticket:\n{user_payload}\n\nPrevious model output:\n{raw1}",
        )
        objs2 = extract_all_json_objects(raw2)
        if objs2:
            cand2 = objs2[-1]
            ok2, errs2 = schema_valid(cand2)
            if ok2:
                return cand2
            raise ValueError(f"Schema invalid after retry: {errs2}")

        raise ValueError("No JSON found in model output (after retry).")
