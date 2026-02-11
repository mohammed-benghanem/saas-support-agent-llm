import os
from dataclasses import dataclass
from typing import Dict, Any

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

@dataclass
class Config:
    train_path: str = "data/train_chat2_bal.jsonl"
    val_path: str = "data/val_chat2_bal.jsonl"
    output_dir: str = "outputs/qwen25-3b-saas-support-qlora"

    seq_len: int = 896
    num_train_epochs: float = 2.0
    learning_rate: float = 2e-4

    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16

    warmup_steps: int = 50
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200


def format_messages(example: Dict[str, Any], tokenizer: AutoTokenizer) -> str:
    # format chat messages into one text using the model template
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )


def load_model_and_tokenizer(seq_len: int):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer.model_max_length = seq_len

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit quantization config (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=False,
    )

    # load model in 4bit to save memory
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map={"": 0},
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        max_memory={0: "5.6GiB"},
    )

    return model, tokenizer


def main() -> None:
    cfg = Config()

    # load dataset from json files
    ds = load_dataset(
        "json",
        data_files={"train": cfg.train_path, "validation": cfg.val_path},
    )

    model, tokenizer = load_model_and_tokenizer(cfg.seq_len)

    # LoRA config (train only small adapter layers)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj",
        ],
    )

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        gradient_checkpointing=True,
        max_grad_norm=0.0,
    )

    # trainer for supervised fine-tuning
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        peft_config=lora_config,
        formatting_func=lambda ex: format_messages(ex, tokenizer),
        processing_class=tokenizer,
    )

    trainer.train()  # start training

    trainer.model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    print(f"\n✅ Training complete. Adapter saved to: {cfg.output_dir}")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
