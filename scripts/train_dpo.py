"""
==============================================================================
FILE: scripts/train_dpo.py
MODULE: scripts.train_dpo (CLI Runner)
RESPONSIBILITY:
    - CLI script thực thi Direct Preference Optimization (DPO).
    - Nạp Base Model + sft_lora.pt (LoRA adapter).
    - Mẹo tiết kiệm 50% VRAM:
      + Tắt LoRA (set_lora_enabled=False) dưới torch.no_grad() -> ref_logps (pi_ref).
      + Bật LoRA (set_lora_enabled=True) -> policy_logps (pi_theta) và tính gradient.
    - Hỗ trợ Length-Normalized DPO (Cải tiến 2) chống Length Bias.
    - Ghi nhận metrics: DPO Loss, Implicit Reward Margin, Accuracy.
    - Lưu checkpoint: checkpoints/LoRA & SFT/dpo_lora.pt.
==============================================================================
"""

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.alignment.dpo_loss import dpo_loss, get_batch_logps
from src.alignment.preference_dataset import (
    DPODataCollator,
    PreferenceDataset,
    parse_hh_rlhf_conversation,
)
from src.config import DPOConfig, ModelConfig
from src.model.transformer import GPTModel
from src.peft.lora_manager import LoRAManager
from src.tokenizer.bpe import BytePairTokenizer
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện DPO Alignment từ số 0")
    parser.add_argument(
        "--base_model",
        type=str,
        default="checkpoints/KV Cache & Pre-training/base_model.pt",
        help="Đường dẫn file trọng số Base Model",
    )
    parser.add_argument(
        "--sft_lora",
        type=str,
        default="checkpoints/LoRA & SFT/sft_lora.pt",
        help="Đường dẫn trọng số adapter SFT LoRA",
    )
    parser.add_argument(
        "--tok_dir",
        type=str,
        default="checkpoints/Tokenizer",
        help="Thư mục chứa vocab.json và merges.txt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints/LoRA & SFT",
        help="Thư mục lưu adapter dpo_lora.pt",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="Hệ số nhiệt độ DPO beta",
    )
    parser.add_argument(
        "--length_norm",
        action="store_true",
        default=False,
        help="Kích hoạt Length Normalization (mặc định False theo chuẩn DPO)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Tốc độ học cho DPO LoRA",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Số epoch huấn luyện",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Micro-batch size",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=4,
        help="Số bước tích lũy gradient",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=10000,
        help="Số lượng mẫu tối đa từ Anthropic HH-RLHF",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=512,
        help="Chiều dài chuỗi tối đa",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser.parse_args()


def load_model_and_lora(
    base_model_path: str,
    sft_lora_path: str,
    vocab_size: int,
    device: str,
) -> GPTModel:
    """
    Khởi tạo mô hình DPO chuẩn:
    1. Nạp Base Model + SFT LoRA weights.
    2. Gập vĩnh viễn SFT weights vào Base Model (merge_and_unload).
       Lúc này Base Layer trở thành Standalone SFT Model (W_SFT).
    3. Tiêm adapter LoRA mới dành riêng cho DPO (B=0).
    4. Khi LoRAManager.set_lora_enabled(model, False): trả về chính xác Reference SFT Model!
    5. Khi LoRAManager.set_lora_enabled(model, True): cập nhật Policy Model.
    """
    ckpt = torch.load(base_model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise TypeError(f"Định dạng checkpoint không hợp lệ: {type(ckpt)}")

    d_model = state_dict["tok_embeddings.weight"].shape[1]
    n_layers = len([k for k in state_dict.keys() if k.endswith(".attn.q_proj.weight")])

    config = ModelConfig(
        vocab_size=vocab_size,
        block_size=2048,
        n_layers=n_layers if n_layers > 0 else 8,
        d_model=d_model,
        tie_weights=True,
    )
    model = GPTModel(config).to(device)
    model.load_state_dict(state_dict, strict=True)

    # Bước 1 & 2: Nạp SFT LoRA và gập vĩnh viễn vào model để tạo Reference SFT Model thực thụ
    LoRAManager.inject_lora(
        model,
        r=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    )
    LoRAManager.load_lora_weights(model, sft_lora_path, strict=True)
    LoRAManager.merge_and_unload(model)
    print("✅ Đã gập vĩnh viễn SFT LoRA vào Base Model -> Tạo Reference Model W_SFT chuẩn 100%!")

    # Bước 3: Tiêm bộ LoRA Adapter hoàn toàn mới dành riêng cho DPO (khởi tạo B=0)
    LoRAManager.inject_lora(
        model,
        r=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    )
    LoRAManager.freeze_base_model(model)
    return model


def forward_logps(
    model: GPTModel,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    length_norm: bool,
    device: str,
) -> torch.Tensor:
    """Forward qua model và tính log-probability trên response."""
    with torch.amp.autocast(
        device_type="cuda" if "cuda" in device else "cpu",
        dtype=torch.float16,
        enabled=device.startswith("cuda"),
    ):
        logits = model(input_ids)
        logps = get_batch_logps(
            logits=logits,
            labels=input_ids,
            response_mask=response_mask,
            average_log_prob=length_norm,
            is_causal=True,
        )
    return logps


def main():
    args = parse_args()
    set_seed(args.seed)

    print("=" * 70)
    print("DIRECT PREFERENCE OPTIMIZATION (DPO) ALIGNMENT")
    print(f"Beta: {args.beta} | LR: {args.lr} | LengthNorm: {args.length_norm} | Epochs: {args.epochs}")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Nạp Tokenizer
    tokenizer = BytePairTokenizer()
    tokenizer.load(args.tok_dir)
    print(f"Loaded tokenizer from {args.tok_dir} (Vocab: {len(tokenizer.vocab)})")

    # 2. Nạp Model + SFT LoRA
    model = load_model_and_lora(
        base_model_path=args.base_model,
        sft_lora_path=args.sft_lora,
        vocab_size=len(tokenizer.vocab),
        device=device,
    )
    trainable_p, total_p, ratio = LoRAManager.get_trainable_parameters(model)
    print(f"Trainable params: {trainable_p:,} / {total_p:,} ({ratio:.2f}%)")

    # 3. Tải và xử lý dataset HH-RLHF
    print("Loading Anthropic/hh-rlhf dataset...")
    from datasets import load_dataset

    hf_dataset = load_dataset("Anthropic/hh-rlhf", split="train")

    parsed_samples = []
    for item in hf_dataset:
        chosen_raw = item.get("chosen", "")
        rejected_raw = item.get("rejected", "")
        p_c, resp_chosen = parse_hh_rlhf_conversation(chosen_raw)
        p_r, resp_rejected = parse_hh_rlhf_conversation(rejected_raw)

        if not p_c or not resp_chosen or not resp_rejected:
            continue

        parsed_samples.append({
            "prompt": p_c,
            "chosen": resp_chosen,
            "rejected": resp_rejected,
        })
        if len(parsed_samples) >= args.max_samples:
            break

    print(f"Prepared {len(parsed_samples):,} preference pairs.")

    val_size = max(100, int(len(parsed_samples) * 0.05))
    train_data = parsed_samples[:-val_size]
    val_data = parsed_samples[-val_size:]

    train_ds = PreferenceDataset(train_data)
    val_ds = PreferenceDataset(val_data)

    collator = DPODataCollator(
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        dynamic_padding=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    # 4. Optimizer và Scaler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * 0.10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 5. Vòng lặp huấn luyện DPO
    best_val_margin = -float("inf")
    os.makedirs(args.output_dir, exist_ok=True)
    out_dpo_path = os.path.join(args.output_dir, "dpo_lora.pt")

    global_step = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        accum_loss = 0.0
        accum_margin = 0.0
        accum_chosen_r = 0.0
        accum_rejected_r = 0.0
        accum_acc = 0.0
        window_count = 0

        optimizer.zero_grad()

        for b_idx, batch in enumerate(train_loader):
            c_ids = batch["chosen_input_ids"].to(device)
            c_mask = batch["chosen_response_mask"].to(device)
            r_ids = batch["rejected_input_ids"].to(device)
            r_mask = batch["rejected_response_mask"].to(device)

            # Reference logps: Tắt LoRA dưới torch.no_grad()
            with torch.no_grad():
                LoRAManager.set_lora_enabled(model, False)
                ref_chosen_logps = forward_logps(model, c_ids, c_mask, args.length_norm, device)
                ref_rejected_logps = forward_logps(model, r_ids, r_mask, args.length_norm, device)

            # Policy logps: Bật LoRA có gradient
            LoRAManager.set_lora_enabled(model, True)
            policy_chosen_logps = forward_logps(model, c_ids, c_mask, args.length_norm, device)
            policy_rejected_logps = forward_logps(model, r_ids, r_mask, args.length_norm, device)

            # DPO Loss
            loss, chosen_rewards, rejected_rewards = dpo_loss(
                policy_chosen_logps=policy_chosen_logps,
                policy_rejected_logps=policy_rejected_logps,
                ref_chosen_logps=ref_chosen_logps,
                ref_rejected_logps=ref_rejected_logps,
                beta=args.beta,
            )

            loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()

            margin = (chosen_rewards - rejected_rewards).mean().item()
            acc = (chosen_rewards > rejected_rewards).float().mean().item()

            accum_loss += loss.item()
            accum_margin += margin
            accum_chosen_r += chosen_rewards.mean().item()
            accum_rejected_r += rejected_rewards.mean().item()
            accum_acc += acc
            window_count += 1

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                step_loss = accum_loss / window_count
                step_margin = accum_margin / window_count
                step_acc = accum_acc / window_count
                curr_lr = scheduler.get_last_lr()[0]

                if global_step % 20 == 0 or (b_idx + 1) == len(train_loader):
                    print(
                        f"Epoch [{epoch}/{args.epochs}] | Step [{global_step}/{total_steps}] | "
                        f"Loss: {step_loss:.4f} | Margin (rw-rl): {step_margin:+.4f} | "
                        f"Acc: {step_acc * 100:.1f}% | LR: {curr_lr:.2e}"
                    )

                accum_loss = 0.0
                accum_margin = 0.0
                accum_chosen_r = 0.0
                accum_rejected_r = 0.0
                accum_acc = 0.0
                window_count = 0

        # Đánh giá Validation cuối mỗi epoch
        model.eval()
        val_loss_sum = 0.0
        val_margin_sum = 0.0
        val_acc_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                c_ids = batch["chosen_input_ids"].to(device)
                c_mask = batch["chosen_response_mask"].to(device)
                r_ids = batch["rejected_input_ids"].to(device)
                r_mask = batch["rejected_response_mask"].to(device)

                LoRAManager.set_lora_enabled(model, False)
                ref_c = forward_logps(model, c_ids, c_mask, args.length_norm, device)
                ref_r = forward_logps(model, r_ids, r_mask, args.length_norm, device)

                LoRAManager.set_lora_enabled(model, True)
                pol_c = forward_logps(model, c_ids, c_mask, args.length_norm, device)
                pol_r = forward_logps(model, r_ids, r_mask, args.length_norm, device)

                v_loss, v_cr, v_rr = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=args.beta)
                val_loss_sum += v_loss.item()
                val_margin_sum += (v_cr - v_rr).mean().item()
                val_acc_sum += (v_cr > v_rr).float().mean().item()
                val_batches += 1

        avg_val_loss = val_loss_sum / max(1, val_batches)
        avg_val_margin = val_margin_sum / max(1, val_batches)
        avg_val_acc = val_acc_sum / max(1, val_batches)

        print("\n" + "-" * 70)
        print(f"EPOCH {epoch} EVALUATION:")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Val Margin (rw - rl): {avg_val_margin:+.4f}")
        print(f"  Val Win-rate (Accuracy): {avg_val_acc * 100:.2f}%")
        print("-" * 70 + "\n")

        if avg_val_margin > best_val_margin:
            best_val_margin = avg_val_margin
            LoRAManager.save_lora_weights(
                model,
                out_dpo_path,
                metadata={
                    "stage": "dpo",
                    "epoch": epoch,
                    "beta": args.beta,
                    "val_margin": avg_val_margin,
                    "val_loss": avg_val_loss,
                    "val_acc": avg_val_acc,
                    "length_normalization": args.length_norm,
                },
            )
            print(f"Saved best DPO LoRA checkpoint to {out_dpo_path} (Margin: {best_val_margin:+.4f})")

    duration = (time.time() - t_start) / 60
    print(f"\nDPO training completed in {duration:.2f} minutes.")
    print(f"Final best checkpoint: {out_dpo_path}")


if __name__ == "__main__":
    main()
