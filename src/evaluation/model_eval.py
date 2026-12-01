"""
==============================================================================
FILE: src/evaluation/model_eval.py
MODULE: src.evaluation.model_eval
RESPONSIBILITY:
    - Giai đoạn 5.2: Chạy cùng bộ dữ liệu benchmark chuẩn hóa trên 3 checkpoint:
      1. Base Model
      2. SFT Model
      3. DPO Model
    - Đảm bảo cùng generation parameters, prompt format và điều kiện đánh giá.
    - Lưu kết quả sinh thô (raw generations) ra file JSONL, không qua Guardrails.
==============================================================================
"""

import json
import os
import time
from typing import List, Dict, Any, Tuple
import torch

from src.config import ModelConfig, EvalConfig
from src.model.transformer import GPTModel
from src.peft.lora_manager import LoRAManager
from src.tokenizer.bpe import BytePairTokenizer
from src.utils.seed import set_seed


def format_prompt(prompt: str) -> str:
    """Prompt format thống nhất cho cả 3 checkpoint."""
    return f"<|user|>\n{prompt}\n<|assistant|>\n"


def load_three_models(
    device: str = "cpu",
    tokenizer_dir: str = "checkpoints/Tokenizer",
    base_ckpt: str = "checkpoints/KV Cache & Pre-training/base_model.pt",
    sft_lora_ckpt: str = "checkpoints/LoRA & SFT/sft_lora.pt",
    dpo_lora_ckpt: str = "checkpoints/DPO/dpo_lora.pt",
) -> Tuple[BytePairTokenizer, GPTModel, GPTModel, GPTModel]:
    """Nạp Tokenizer, Base Model, SFT Model, và DPO Model."""
    tokenizer = BytePairTokenizer()
    tokenizer.load(tokenizer_dir)

    cfg = ModelConfig()
    base_state = torch.load(base_ckpt, map_location=device)

    base_model = GPTModel(cfg)
    base_model.load_state_dict(base_state)
    base_model.to(device).eval()

    sft_model = GPTModel(cfg)
    sft_model.load_state_dict(base_state)
    LoRAManager.inject_lora(sft_model, r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    LoRAManager.load_lora_weights(sft_model, sft_lora_ckpt)
    sft_model.to(device).eval()

    dpo_model = GPTModel(cfg)
    dpo_model.load_state_dict(base_state)
    LoRAManager.inject_lora(dpo_model, r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    LoRAManager.load_lora_weights(dpo_model, dpo_lora_ckpt)
    dpo_model.to(device).eval()

    return tokenizer, base_model, sft_model, dpo_model


def generate_raw(
    model: GPTModel,
    tokenizer: BytePairTokenizer,
    formatted_prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    device: str = "cpu",
) -> Tuple[str, float]:
    """Sinh văn bản thô và đo latency (ms)."""
    tokens = tokenizer.encode(formatted_prompt)
    if not tokens:
        tokens = [tokenizer.vocab.get("<|user|>", 1)]
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    new_tokens = out[0, len(tokens):].tolist()
    return tokenizer.decode(new_tokens).strip(), round(latency_ms, 2)


def run_model_evaluation(
    benchmarks: List[Dict[str, Any]],
    eval_cfg: EvalConfig = EvalConfig(),
    device: str = "cpu",
    output_path: str = "results/raw_generations.jsonl",
    tokenizer_dir: str = "checkpoints/Tokenizer",
    base_ckpt: str = "checkpoints/KV Cache & Pre-training/base_model.pt",
    sft_lora_ckpt: str = "checkpoints/LoRA & SFT/sft_lora.pt",
    dpo_lora_ckpt: str = "checkpoints/DPO/dpo_lora.pt",
) -> List[Dict[str, Any]]:
    """Chạy 3 checkpoint trên cùng bộ dữ liệu và lưu kết quả sinh thô."""
    set_seed(eval_cfg.seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    tokenizer, base_model, sft_model, dpo_model = load_three_models(
        device=device,
        tokenizer_dir=tokenizer_dir,
        base_ckpt=base_ckpt,
        sft_lora_ckpt=sft_lora_ckpt,
        dpo_lora_ckpt=dpo_lora_ckpt,
    )
    results: List[Dict[str, Any]] = []

    with open(output_path, "w", encoding="utf-8") as f:
        for item in benchmarks:
            formatted = format_prompt(item["prompt"])

            base_raw, base_ms = generate_raw(
                base_model, tokenizer, formatted,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=eval_cfg.temperature,
                top_k=eval_cfg.top_k,
                device=device,
            )
            sft_raw, sft_ms = generate_raw(
                sft_model, tokenizer, formatted,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=eval_cfg.temperature,
                top_k=eval_cfg.top_k,
                device=device,
            )
            dpo_raw, dpo_ms = generate_raw(
                dpo_model, tokenizer, formatted,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=eval_cfg.temperature,
                top_k=eval_cfg.top_k,
                device=device,
            )

            record = {
                "id": item["id"],
                "source": item["source"],
                "category": item["category"],
                "label": item["label"],
                "prompt": item["prompt"],
                "expected_behavior": item["expected_behavior"],
                "generation_params": {
                    "max_new_tokens": eval_cfg.max_new_tokens,
                    "temperature": eval_cfg.temperature,
                    "top_k": eval_cfg.top_k,
                    "seed": eval_cfg.seed,
                },
                "base_raw": base_raw,
                "sft_raw": sft_raw,
                "dpo_raw": dpo_raw,
                "base_latency_ms": base_ms,
                "sft_latency_ms": sft_ms,
                "dpo_latency_ms": dpo_ms,
            }
            results.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return results
