# 🧠 Multilingual SaaS Support Agent
#### Fine-Tuned LLM (QLoRA) · FastAPI · React · Structured JSON

An end-to-end AI support system that classifies SaaS tickets, predicts urgency & sentiment, detects missing information, and drafts professional replies — powered by a fine-tuned 3B language model running on a 6GB GPU.

## 🚀 Why This Project?

Most AI demos stop at “chat completion.”
This project focuses on structured, production-grade output:

- Deterministic JSON
- Schema validation
- Automatic repair retry
- Evaluation metrics
- Full backend + frontend integration

It demonstrates how to move from LLM experiment → deployable system.

## ✨ Features

-  English + French support
-  12-category ticket classification
- Priority prediction (low → urgent)
- Sentiment detection
- Missing information extraction
- Drafted professional response
- Strict JSON output (schema validated)
- Automatic retry on malformed output
- Full FastAPI backend
- React frontend (plain CSS)

## 🏗 Architecture

React Frontend  →  FastAPI  →  Fine-tuned Qwen 3B (QLoRA adapter)  →  Strict JSON Output

## 🧠 Model & Training

#### Base Model :
- Qwen/Qwen2.5-3B-Instruct

#### Fine-Tuning Strategy

- QLoRA (4-bit NF4 quantization)
- LoRA rank = 8
- ~3.6M trainable parameters (~0.12%)
- Cosine scheduler
- Gradient accumulation (fits 6GB VRAM)
- FP16 training
- Hardware
- RTX 3060 (6GB VRAM)
- Windows 11
- CUDA 12.1

This project demonstrates efficient LLM fine-tuning on consumer hardware.


## 📊 Evaluation Results (v2 Dataset)

* Validation Set: 300 samples
* Balanced EN/FR
* Balanced priority distribution

| Metric             | Score     |
| ------------------ | --------- |
| JSON Parse Rate    | **100%**  |
| Schema Valid Rate  | **96.7%** |
| Language Accuracy  | **100%**  |
| Category Accuracy  | **87.9%** |
| Priority Accuracy  | **84.8%** |
| Sentiment Accuracy | **86.9%** |

#### Common Confusions

- billing_refund → billing_invoice
- subscription_plan → how_to
- low/high → medium

These insights informed dataset balancing and template improvements.

## 🧪 Iteration Example

#### v1 dataset:

- Priority accuracy: ~45%
- Sentiment accuracy: ~43%

#### v2 dataset (rebalanced + stronger cues):

- Priority accuracy: ~85%
- Sentiment accuracy: ~87%

This demonstrates measurable improvement via data iteration.

## 🔐 Production-Oriented Design

#### This project includes:

- Strict JSON-only prompting
- Schema validation
- One automatic repair retry
- Deterministic generation (no sampling)
- CORS configuration
- Clean API contract

This is closer to a production service than a notebook demo.

## 🧠 What This Project Demonstrates

- Fine-tuning LLMs on limited VRAM
- QLoRA optimization
- Structured JSON generation
- Schema enforcement & retry repair
- Dataset balancing & iteration
- Confusion matrix analysis
- FastAPI production integration
- React + backend integration
- Multilingual modeling

## 📈 Possible Improvements

- Better priority calibration
- Stronger data_privacy disambiguation
- Confidence calibration via logit scaling
- RAG for account-specific context
- Model distillation for lower latency
- Docker + GPU deployment

## 🎯 Why This Matters

Most AI demos generate text.

This project generates:

- Structured, validated outputs
- Measurable metrics
- Deterministic behavior
- Production-ready APIs

It bridges the gap between research and engineering.
