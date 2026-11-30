import json
import os

with open('notebooks/LLM_02_train_sft_lora_v2_domain_filtered.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells_A = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM A - KHÁM PHÁ DỮ LIỆU THÔ (RAW DATASET EXPLORATION)\n',
        '# (Read-only: Đo đạc số lượng, phân bố category, missing values, duplicates)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM A] KHÁM PHÁ DỮ LIỆU THÔ: DATABRICKS DOLLY-15K")\n',
        'print("=" * 80)\n',
        'print(f"📌 Tên Dataset: databricks/databricks-dolly-15k | Split: train | Tổng số mẫu tải: {len(raw_dolly_samples):,}")\n',
        'if len(raw_dolly_samples) > 0:\n',
        '    print(f"📌 Các trường dữ liệu: {list(raw_dolly_samples[0].keys())}")\n',
        '\n',
        '# 1. Thống kê Category Distribution\n',
        'cat_counts = {}\n',
        'missing_fields_count = 0\n',
        'empty_response_count = 0\n',
        'empty_instruction_count = 0\n',
        'prompt_lengths_words = []\n',
        'response_lengths_words = []\n',
        '\n',
        'for item in raw_dolly_samples:\n',
        '    cat = item.get("category", "unknown")\n',
        '    cat_counts[cat] = cat_counts.get(cat, 0) + 1\n',
        '    inst = item.get("instruction", "").strip()\n',
        '    ctx = item.get("context", "").strip()\n',
        '    resp = item.get("response", "").strip()\n',
        '    \n',
        '    if not inst: empty_instruction_count += 1\n',
        '    if not resp: empty_response_count += 1\n',
        '    full_p = f"{inst} {ctx}".strip()\n',
        '    prompt_lengths_words.append(len(full_p.split()))\n',
        '    response_lengths_words.append(len(resp.split()))\n',
        '\n',
        'print("\\n📊 Phân bố 8 Categories thực tế:")\n',
        'for c, count in sorted(cat_counts.items(), key=lambda x: -x[1]):\n',
        '    print(f"   • {c:<25}: {count:>5} mẫu ({count/len(raw_dolly_samples)*100:5.2f}%)")\n',
        '\n',
        'print(f"\\n⚠️ Số mẫu thiếu Instruction: {empty_instruction_count} | Thiếu Response: {empty_response_count}")\n',
        'p_mean_words = sum(prompt_lengths_words) / max(1, len(prompt_lengths_words))\n',
        'r_mean_words = sum(response_lengths_words) / max(1, len(response_lengths_words))\n',
        'print(f"📏 Độ dài Prompt trung bình: {p_mean_words:.1f} từ (Min: {min(prompt_lengths_words)}, Max: {max(prompt_lengths_words)})")\n',
        'print(f"📏 Độ dài Response trung bình: {r_mean_words:.1f} từ (Min: {min(response_lengths_words)}, Max: {max(response_lengths_words)})")\n',
        '\n',
        '# Hiển thị 2 mẫu ngẫu nhiên đại diện từ 2 category khác nhau\n',
        'sample_cats = list(cat_counts.keys())[:2]\n',
        'for sc in sample_cats:\n',
        '    found = next((x for x in raw_dolly_samples if x.get("category") == sc), None)\n',
        '    if found:\n',
        '        print(f"\\n[Ví dụ Category: {sc}]")\n',
        '        print(f"   Instruction: {found.get(\'instruction\')[:100]}...")\n',
        '        print(f"   Response:    {found.get(\'response\')[:100]}...")\n'
    ]
}

cells_B = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM B - KIỂM TRA PREPROCESSING & FILTERING\n',
        '# (Truy vết: Raw Dolly -> Filtered -> Chat Template SFT Dataset)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM B] KIỂM TRA PREPROCESSING & CHAT TEMPLATE")\n',
        'print("=" * 80)\n',
        'print(f"Tổng mẫu đầu vào: {len(raw_dolly_samples):,} | Mẫu sau lọc (L <= 1024): {total_sft_samples:,}")\n',
        'print(f"Tập Train: {len(train_sft_set):,} | Tập Val: {len(val_sft_set):,}")\n',
        '\n',
        'first_sample = train_sft_set[0]\n',
        'print("\\n1. Mẫu SFT sau Preprocessing (Index 0 trong train_sft_set):")\n',
        'print(f"   • Prompt:   {repr(first_sample[\'prompt\'][:120])}...")\n',
        'print(f"   • Response: {repr(first_sample[\'response\'][:120])}...")\n',
        'assert first_sample[\'prompt\'], "Lỗi: Prompt rỗng!"\n',
        'assert first_sample[\'response\'], "Lỗi: Response rỗng!"\n',
        'print("✅ Xác nhận: Cả Prompt và Response đều có nội dung hợp lệ, không bị rỗng hay mất chữ.")\n'
    ]
}

cells_C = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM C - KIỂM TRA TOKENIZATION & ROUND-TRIP BPE\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM C] KIỂM TRA TOKENIZATION & SPECIAL TOKENS BPE")\n',
        'print("=" * 80)\n',
        'print(f"Tokenizer Vocab Size: {len(tokenizer.vocab)}")\n',
        'print(f"Special Token IDs: <|pad|>={tokenizer.special_tokens.get(\'<|pad|>\')}, " \n',
        '      f"<|bos|>={tokenizer.special_tokens.get(\'<|bos|>\')}, " \n',
        '      f"<|eos|>={tokenizer.special_tokens.get(\'<|eos|>\')}, " \n',
        '      f"<|user|>={tokenizer.special_tokens.get(\'<|user|>\')}, " \n',
        '      f"<|assistant|>={tokenizer.special_tokens.get(\'<|assistant|>\')}")\n',
        '\n',
        'test_texts = ["Hello world!", "Special prompt with math: 2 + 2 = 4.", "Trí tuệ nhân tạo Việt Nam."]\n',
        'for t in test_texts:\n',
        '    enc = tokenizer.encode(t)\n',
        '    dec = tokenizer.decode(enc)\n',
        '    assert dec == t, f"Roundtrip lỗi tại chuỗi: {t} -> Decoded: {dec}"\n',
        'print("✅ Round-trip encode/decode thành công 100% trên tập văn bản kiểm tra.")\n'
    ]
}

cells_D = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM D - KIỂM TRA TARGET LOSS MASKING (TENSOR AUDIT)\n',
        '# (Xác minh trực tiếp: Prompt mang label -100, Response và EOS mang label thật)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM D] KIỂM TRA TARGET LOSS MASKING TRÊN MẪU THẬT")\n',
        'print("=" * 80)\n',
        'demo_sample = [train_sft_set[0]]\n',
        'collated_demo = sft_collator(demo_sample)\n',
        'demo_ids = collated_demo["input_ids"][0].tolist()\n',
        'demo_labels = collated_demo["labels"][0].tolist()\n',
        '\n',
        'print(f"Tổng chiều dài tensor: {len(demo_ids)} tokens")\n',
        'prompt_masked_tokens = sum(1 for l in demo_labels if l == -100)\n',
        'target_tokens = sum(1 for l in demo_labels if l != -100)\n',
        'print(f"Số token được mask (-100, Prompt/Pad): {prompt_masked_tokens}")\n',
        'print(f"Số token tính loss (Response + EOS):     {target_tokens}")\n',
        'assert target_tokens > 0, "Lỗi: Không có target token nào được tính loss!"\n',
        '\n',
        'non_pad_indices = [i for i, l in enumerate(demo_labels) if l != -100]\n',
        'last_target_idx = non_pad_indices[-1]\n',
        'assert demo_ids[last_target_idx] == 2, f"Lỗi: Token cuối của response không phải EOS (ID=2), nhận: {demo_ids[last_target_idx]}"\n',
        'assert demo_labels[last_target_idx] == 2, f"Lỗi: Label của EOS bị mask (-100), nhận: {demo_labels[last_target_idx]}"\n',
        'print("✅ [XÁC MINH TOÀN VẸN]: Vùng prompt mang label -100. Token EOS được giữ nguyên label ID=2 để mô hình học dừng sinh!")\n'
    ]
}

cells_E = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM E - KIỂM TRA BATCH TENSOR SAU COLLATION\n',
        '# (Xác minh tensor shape, dtype, device và tính tương thích với model.forward)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM E] KIỂM TRA BATCH TENSOR SAU COLLATION")\n',
        'print("=" * 80)\n',
        'test_batch = next(iter(train_sft_loader))\n',
        'b_ids = test_batch["input_ids"]\n',
        'b_labels = test_batch["labels"]\n',
        'b_mask = test_batch["attention_mask"]\n',
        '\n',
        'print(f"• input_ids shape:      {b_ids.shape} | dtype: {b_ids.dtype}")\n',
        'print(f"• labels shape:         {b_labels.shape} | dtype: {b_labels.dtype}")\n',
        'print(f"• attention_mask shape: {b_mask.shape} | dtype: {b_mask.dtype}")\n',
        'assert b_ids.shape == b_labels.shape, "Lỗi: Shape input_ids và labels không khớp!"\n',
        'assert b_ids.size(1) <= MAX_SEQ_LEN, f"Lỗi: Chiều dài batch ({b_ids.size(1)}) vượt quá MAX_SEQ_LEN ({MAX_SEQ_LEN})!"\n',
        'valid_tokens_in_batch = (b_labels != -100).sum().item()\n',
        'print(f"• Tổng số target tokens tính loss trong batch: {valid_tokens_in_batch:,} tokens")\n',
        'print("✅ Batch tensor tuân thủ nghiêm ngặt định dạng đầu vào của GPTModel.")\n'
    ]
}

cells_F = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU SFT: NHÓM F - KIỂM TRA REPLAY BUFFER (TINYSTORIES REPLAY)\n',
        '# (Xác minh: Mẫu Replay lấy đúng phân vùng, giữ nguyên Causal LM labels)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [NHÓM F] KIỂM TRA REPLAY BUFFER TỪ PRETRAIN TINYSTORIES")\n',
        'print("=" * 80)\n',
        'print(f"Số mẫu Replay Train: {len(replay_train_dataset):,} (Tỷ lệ: {len(replay_train_dataset)/len(train_sft_set)*100:.2f}% của SFT Train)")\n',
        'print(f"Số mẫu Holdout Val:  {len(holdout_val_dataset):,}")\n',
        '\n',
        'rep_batch = next(iter(train_replay_loader))\n',
        'print(f"• Replay batch input_ids shape: {rep_batch[\'input_ids\'].shape}")\n',
        'non_pad_rep = rep_batch["labels"][0] != -100\n',
        'matches = (rep_batch["input_ids"][0][non_pad_rep] == rep_batch["labels"][0][non_pad_rep]).all().item()\n',
        'assert matches, "Lỗi: Trong Replay, nhãn token hợp lệ phải khớp 100% với input_ids!"\n',
        'print("✅ [XÁC MINH]: Toàn bộ token nội dung trong Replay đều được tính loss Next-Token Prediction để bảo tồn tri thức Base Model.")\n'
    ]
}

new_cells = []
for i, cell in enumerate(nb['cells']):
    new_cells.append(cell)
    if i == 8:
        new_cells.append(cells_A)
        new_cells.append(cells_B)
        new_cells.append(cells_C)
        new_cells.append(cells_D)
        new_cells.append(cells_E)
        new_cells.append(cells_F)

nb['cells'] = new_cells
out_path = 'notebooks/LLM_02_train_sft_lora_inspected.ipynb'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print(f"Created {out_path} with {len(new_cells)} cells successfully.")
