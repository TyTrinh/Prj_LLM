# Bộ Tài Liệu Ôn Tập & Phản Biện Vấn Đáp Chuyên Sâu (Oral Defense Q&A)

Tài liệu này được biên soạn dành cho buổi bảo vệ đồ án xây dựng **Pipeline LLM hoàn chỉnh từ số 0 bằng PyTorch thuần** (`Prj_LLM`), bao phủ toàn bộ 5 giai đoạn từ Tokenizer đến Guardrails & Evaluation, đồng thời đối chiếu trực tiếp với **Báo cáo khoa học IEEE** ([docs/report/main.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/main.tex)) và **Source Code thực tế** ([src/](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/)).

---

## 1. Tổng quan Pipeline 5 Giai đoạn

```
[1. Tokenizer: Byte-Fallback BPE]
   └─► 8,192 tokens (5 Special + 256 Raw Bytes + 7,931 Merges)
   └─► TinyStories (475K train / 25K val) -> train.bin (192.4 MB), val.bin (10.2 MB)
         │
         ▼
[2. Pretraining: Decoder-Only GPT + Dynamic KV Cache]
   └─► 29.89M params (8 layers, 8 heads, d_model=512, d_ffn=1408, block_size=512)
   └─► RMSNorm, RoPE, SwiGLU, Weight Tying -> base_model.pt
   └─► KV Cache speedup: 64.15x tại L=2048
         │
         ▼
[3. SFT + LoRA: Supervised Fine-Tuning]
   └─► Alpaca-Cleaned (1,800 mẫu) + Replay Buffer (200 mẫu TinyStories)
   └─► LoRA (r=8, alpha=16, target: q_proj, v_proj), Label Masking (-100)
   └─► Val Loss cuối: 4.94 -> sft_lora.pt (và sft_full.pt)
         │
         ▼
[4. DPO + LoRA: Direct Preference Optimization]
   └─► Anthropic HH-RLHF (prompt, chosen, rejected)
   └─► beta=0.1, Length Normalization, 1-model 50% VRAM trick (set_lora_enabled)
   └─► Win-rate 50.0% vs SFT trên MT-Bench (LLM-as-a-Judge) -> dpo_lora.pt
         │
         ▼
[5. Guardrails & Evaluation]
   └─► Two-Tier Guardrails: InputGuardrail (Regex + Academic Whitelist) + OutputGuardrail (n-gram, distinct-2)
   └─► Safety Refusal Rate: 100.0% trên ToxiGen
   └─► Pairwise LLM-as-a-Judge (GPT-4o-mini, Position Swap, 3H)
```

---

## 2. Danh sách các file trong bộ tài liệu

1. [01_TOKENIZER_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/01_TOKENIZER_QA.md) — **Giai đoạn 1: Tokenizer – Byte-Fallback BPE**
2. [02_PRETRAINING_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/02_PRETRAINING_QA.md) — **Giai đoạn 2: Pretraining – GPT Architecture & KV Cache**
3. [03_SFT_LORA_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/03_SFT_LORA_QA.md) — **Giai đoạn 3: SFT + LoRA – Supervised Fine-Tuning**
4. [04_DPO_LORA_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/04_DPO_LORA_QA.md) — **Giai đoạn 4: DPO + LoRA – Direct Preference Optimization**
5. [05_GUARDRAILS_EVALUATION_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/05_GUARDRAILS_EVALUATION_QA.md) — **Giai đoạn 5: Guardrails & Evaluation**
6. [06_CROSS_STAGE_DEFENSE_QA.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/oral_defense/06_CROSS_STAGE_DEFENSE_QA.md) — **Phản biện xuyên suốt Pipeline & Đối chiếu Báo cáo IEEE**

---

## 3. Hướng dẫn sử dụng khi ôn tập

- **Cấp 1 (Cơ bản):** Nắm chắc khái niệm, đầu vào/đầu ra, vai trò của từng module.
- **Cấp 2 (Hiểu sâu & Vận dụng):** Hiểu rõ công thức toán học, shape tensor, luồng dữ liệu và tác động khi thay đổi tham số.
- **Cấp 3 (Nâng cao & Phản biện):** Bảo vệ các quyết định thiết kế, giải thích số liệu thực nghiệm và thừa nhận trung thực các hạn chế.
- **Cấp 4 (Đánh đố & Phản biện chuyên sâu):** Xử lý các tình huống biên, mâu thuẫn giữa báo cáo IEEE và code, và các câu hỏi "xoáy" của hội đồng.
