"""
==============================================================================
FILE: frontend/app.py
MODULE: frontend.app
RESPONSIBILITY:
    - Khởi tạo và nạp động các models (Base, SFT, DPO) và GuardrailPipeline.
    - Cung cấp giao diện Web Gradio tích hợp đầy đủ 4 tabs chức năng.
==============================================================================
"""

import os
import sys
import torch
import gradio as gr

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))

from src.config import ModelConfig
from src.model.transformer import GPTModel
from src.peft.lora_manager import LoRAManager
from src.tokenizer.bpe import BytePairTokenizer
from src.guardrails import GuardrailPipeline
from src.inference.engine import InferenceEngine

from frontend.components.chat_tab import render_chat_tab
from frontend.components.comparison_tab import render_comparison_tab
from frontend.components.guardrails_tab import render_guardrails_tab
from frontend.components.profiling_tab import render_profiling_tab


def init_engines(device: str = "cpu"):
    """Nạp Tokenizer, Base Model, SFT LoRA, DPO LoRA và khởi tạo InferenceEngine."""
    print("⏳ Nạp hệ thống mô hình cho Web UI...")
    tokenizer = BytePairTokenizer()
    if os.path.exists("checkpoints/Tokenizer/vocab.json"):
        tokenizer.load("checkpoints/Tokenizer")
    else:
        print("⚠️ Không tìm thấy checkpoints/Tokenizer, dùng chế độ stub.")

    cfg = ModelConfig()
    base_model = None
    sft_model = None
    dpo_model = None
    guardrails = GuardrailPipeline(tokenizer=tokenizer)

    base_path = "checkpoints/KV Cache & Pre-training/base_model.pt"
    if os.path.exists(base_path):
        base_state = torch.load(base_path, map_location=device)
        
        # 1. Base Model
        base_model = GPTModel(cfg)
        base_model.load_state_dict(base_state)
        base_model.to(device)
        base_model.eval()

        # 2. SFT Model
        sft_path = "checkpoints/LoRA & SFT/sft_lora.pt"
        if os.path.exists(sft_path):
            sft_model = GPTModel(cfg)
            sft_model.load_state_dict(base_state)
            LoRAManager.inject_lora(sft_model, r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
            LoRAManager.load_lora_weights(sft_model, sft_path)
            sft_model.to(device)
            sft_model.eval()

        # 3. DPO Model
        dpo_path = "checkpoints/DPO/dpo_lora.pt"
        if os.path.exists(dpo_path):
            dpo_model = GPTModel(cfg)
            dpo_model.load_state_dict(base_state)
            LoRAManager.inject_lora(dpo_model, r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
            LoRAManager.load_lora_weights(dpo_model, dpo_path)
            dpo_model.to(device)
            dpo_model.eval()

    engine_base = InferenceEngine(model=base_model, tokenizer=tokenizer, guardrail_pipeline=None, device=device)
    engine_sft = InferenceEngine(model=sft_model, tokenizer=tokenizer, guardrail_pipeline=None, device=device)
    engine_dpo_guard = InferenceEngine(model=dpo_model or sft_model or base_model, tokenizer=tokenizer, guardrail_pipeline=guardrails, device=device)

    return engine_base, engine_sft, engine_dpo_guard, guardrails


def create_ui() -> gr.Blocks:
    """Khởi tạo giao diện Dashboard web hoàn chỉnh với 4 tab nghiệp vụ."""
    engine_base, engine_sft, engine_dpo_guard, guardrails = init_engines(device="cpu")

    with gr.Blocks(title="DUT_AI Capstone Dashboard - Alignment & Safety") as demo:
        gr.Markdown(
            """
            # 🚀 DUT_AI Capstone Project: Small LLM Alignment & Two-Tier Guardrails
            **Mô hình Ngôn ngữ Lớn Decoder-Only (30M Parameters) xây dựng từ số 0 bằng PyTorch thuần**  
            *Hệ thống tích hợp: Custom BPE 8K, Dynamic KV Cache, LoRA PEFT, DPO Alignment & Two-Tier Guardrails*
            """
        )

        with gr.Tabs():
            with gr.TabItem("⚖️ So sánh Đối đầu (Base vs SFT vs DPO + Guardrails)"):
                render_comparison_tab(engine_base, engine_sft, engine_dpo_guard)

            with gr.TabItem("💬 Trò chuyện Tương tác (Interactive Chat)"):
                render_chat_tab()

            with gr.TabItem("🛡️ Kiểm tra An toàn & Rào chắn (Guardrails Monitor)"):
                render_guardrails_tab()

            with gr.TabItem("📊 Đo đạc Thực nghiệm KV Cache (Profiling Benchmark)"):
                render_profiling_tab()

    return demo


if __name__ == "__main__":
    app = create_ui()
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    )
    app.launch(theme=theme, share=False)
