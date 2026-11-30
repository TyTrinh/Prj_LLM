import json

with open("notebooks/LLM_02_train_sft_lora_inspected.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

cell16 = nb["cells"][16]
src = "".join(cell16["source"])

old_code = """        # 1. Xác định trước cấu trúc micro-batches trong window (detached tensors)
        window_items = []
        window_total_target_tokens = 0

        for b_idx, sft_batch in enumerate(window_batches, start=window_start):
            sft_labels = sft_batch["labels"]
            sft_valid_tokens = int((sft_labels != -100).sum().item())

            replay_batch = None
            rep_valid_tokens = 0
            if (b_idx + 1) % 10 == 0:
                try:
                    replay_batch = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(train_replay_loader)
                    replay_batch = next(replay_iter)
                rep_valid_tokens = int((replay_batch["labels"] != -100).sum().item())

            window_total_target_tokens += (sft_valid_tokens + rep_valid_tokens)
            window_items.append((sft_batch, sft_valid_tokens, replay_batch, rep_valid_tokens))

        norm_factor = max(1, window_total_target_tokens)
        window_accum_loss = 0.0

        # 2. Forward & Backward ngay từng micro-batch (GIẢI PHÓNG COMPUTATION GRAPH NGAY LẬP TỨC)
        for sft_batch, sft_valid_tokens, replay_batch, rep_valid_tokens in window_items:
            input_ids = sft_batch["input_ids"].to(device)
            labels = sft_batch["labels"].to(device)
            with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(input_ids)
                sft_loss_sum, _ = compute_sft_loss(logits, labels, ignore_index=-100, reduction="token_sum")

            if replay_batch is not None and rep_valid_tokens > 0:
                rep_ids = replay_batch["input_ids"].to(device)
                rep_lbls = replay_batch["labels"].to(device)
                with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                    rep_logits = model(rep_ids)
                    rep_loss_sum, _ = compute_sft_loss(rep_logits, rep_lbls, ignore_index=-100, reduction="token_sum")

                micro_loss_scaled = (
                    (1.0 - REPLAY_LAMBDA) * (sft_loss_sum / max(1, sft_valid_tokens)) +
                    REPLAY_LAMBDA * (rep_loss_sum / max(1, rep_valid_tokens))
                ) / len(window_items)
                window_accum_loss += (sft_loss_sum.item() + rep_loss_sum.item())
            else:
                micro_loss_scaled = sft_loss_sum / norm_factor
                window_accum_loss += sft_loss_sum.item()

            scaler.scale(micro_loss_scaled).backward()"""

new_code = """        # 1. Xác định trước cấu trúc micro-batches trong window (detached tensors)
        # Chuẩn hóa nhất quán toàn cục: Tính riêng tổng token SFT và Replay trong cả window
        window_items = []
        window_sft_tokens = 0
        window_rep_tokens = 0

        for b_idx, sft_batch in enumerate(window_batches, start=window_start):
            sft_labels = sft_batch["labels"]
            sft_valid_tokens = int((sft_labels != -100).sum().item())

            replay_batch = None
            rep_valid_tokens = 0
            if (b_idx + 1) % 10 == 0:
                try:
                    replay_batch = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(train_replay_loader)
                    replay_batch = next(replay_iter)
                rep_valid_tokens = int((replay_batch["labels"] != -100).sum().item())

            window_sft_tokens += sft_valid_tokens
            window_rep_tokens += rep_valid_tokens
            window_items.append((sft_batch, sft_valid_tokens, replay_batch, rep_valid_tokens))

        window_total_target_tokens = window_sft_tokens + window_rep_tokens
        norm_sft = max(1, window_sft_tokens)
        norm_rep = max(1, window_rep_tokens)
        has_replay = (window_rep_tokens > 0)
        
        window_accum_sft_loss = 0.0
        window_accum_rep_loss = 0.0

        # 2. Forward & Backward ngay từng micro-batch theo đúng tỷ trọng nhất quán:
        # Nếu window có Replay: L_window = (1 - REPLAY_LAMBDA) * (sum(sft_loss) / norm_sft) + REPLAY_LAMBDA * (sum(rep_loss) / norm_rep)
        # Nếu window không có Replay: L_window = sum(sft_loss) / norm_sft
        # Mỗi micro-batch đóng góp chính xác phần tử tương ứng vào tổng gradient của window
        for sft_batch, sft_valid_tokens, replay_batch, rep_valid_tokens in window_items:
            input_ids = sft_batch["input_ids"].to(device)
            labels = sft_batch["labels"].to(device)
            with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(input_ids)
                sft_loss_sum, _ = compute_sft_loss(logits, labels, ignore_index=-100, reduction="token_sum")

            window_accum_sft_loss += sft_loss_sum.item()

            if replay_batch is not None and rep_valid_tokens > 0:
                rep_ids = replay_batch["input_ids"].to(device)
                rep_lbls = replay_batch["labels"].to(device)
                with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                    rep_logits = model(rep_ids)
                    rep_loss_sum, _ = compute_sft_loss(rep_logits, rep_lbls, ignore_index=-100, reduction="token_sum")
                window_accum_rep_loss += rep_loss_sum.item()
                
                # Cả SFT và Replay đều được chuẩn hóa theo tổng token toàn window và cân trọng số REPLAY_LAMBDA chuẩn
                micro_loss_scaled = (
                    (1.0 - REPLAY_LAMBDA) * (sft_loss_sum / norm_sft) +
                    REPLAY_LAMBDA * (rep_loss_sum / norm_rep)
                )
            else:
                if has_replay:
                    micro_loss_scaled = (1.0 - REPLAY_LAMBDA) * (sft_loss_sum / norm_sft)
                else:
                    micro_loss_scaled = sft_loss_sum / norm_sft

            scaler.scale(micro_loss_scaled).backward()"""

assert old_code in src, "Error: old_code not found in cell 16"
src = src.replace(old_code, new_code)

old_step = """            step_loss = window_accum_loss / norm_factor
            epoch_token_loss += window_accum_loss
            epoch_valid_tokens += window_total_target_tokens"""

new_step = """            if has_replay:
                step_loss = (1.0 - REPLAY_LAMBDA) * (window_accum_sft_loss / norm_sft) + REPLAY_LAMBDA * (window_accum_rep_loss / norm_rep)
            else:
                step_loss = window_accum_sft_loss / norm_sft
            
            epoch_token_loss += (window_accum_sft_loss + window_accum_rep_loss)
            epoch_valid_tokens += window_total_target_tokens"""

assert old_step in src, "Error: old_step not found in cell 16"
src = src.replace(old_step, new_step)

cell16["source"] = [l + "\n" for l in src.split("\n")]
if cell16["source"] and cell16["source"][-1] == "\n":
    cell16["source"].pop()

with open("notebooks/LLM_02_train_sft_lora_inspected.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print("Updated notebooks/LLM_02_train_sft_lora_inspected.ipynb with unified loss normalization successfully!")
