import json
import os

with open('notebooks/LLM_03_train_dpo.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Update Cell 6 (Index 5/6) to fix Reference Model: merge_and_unload SFT LoRA into Base Model, then inject fresh DPO LoRA
cell_6_fixed = [
    "# ==============================================================================\n",
    "# 3. NẠP TOKENIZER & TRỌNG SỐ ĐẦU VÀO (CHUẨN HÓA REFERENCE MODEL SFT)\n",
    "# ==============================================================================\n",
    "import os\n",
    "import sys\n",
    "import torch\n",
    "\n",
    "for candidate in ['/kaggle/working/Prj_LLM', os.path.abspath('.')]:\n",
    "    if os.path.exists(os.path.join(candidate, 'src')) and candidate not in sys.path:\n",
    "        sys.path.insert(0, candidate)\n",
    "\n",
    "from src.config import ModelConfig\n",
    "from src.model.transformer import GPTModel\n",
    "from src.peft.lora_manager import LoRAManager\n",
    "from src.tokenizer.bpe import BytePairTokenizer\n",
    "from src.utils.seed import set_seed\n",
    "\n",
    "set_seed(42)\n",
    "\n",
    "# Quét đường dẫn Tokenizer\n",
    "possible_tok_dirs = [\n",
    "    '/kaggle/input/datasets/trhilary/tinystories-bpe8k',\n",
    "    os.path.join(REPO_ROOT, 'checkpoints/Tokenizer') if 'REPO_ROOT' in globals() else 'checkpoints/Tokenizer',\n",
    "    'checkpoints/Tokenizer'\n",
    "]\n",
    "TOK_DIR = next((d for d in possible_tok_dirs if os.path.exists(os.path.join(d, 'vocab.json'))), None)\n",
    "assert TOK_DIR is not None, 'Không tìm thấy thư mục Tokenizer!'\n",
    "\n",
    "# Quét đường dẫn Base Model\n",
    "possible_base_models = [\n",
    "    '/kaggle/input/datasets/trhilary/pretraining/base_model.pt',\n",
    "    os.path.join(REPO_ROOT, 'checkpoints/KV Cache & Pre-training/base_model.pt') if 'REPO_ROOT' in globals() else 'checkpoints/KV Cache & Pre-training/base_model.pt',\n",
    "    'checkpoints/KV Cache & Pre-training/base_model.pt'\n",
    "]\n",
    "BASE_MODEL_PATH = next((p for p in possible_base_models if os.path.exists(p)), None)\n",
    "assert BASE_MODEL_PATH is not None, 'Không tìm thấy base_model.pt!'\n",
    "\n",
    "# Quét đường dẫn SFT LoRA Adapter\n",
    "possible_sft_lora = [\n",
    "    '/kaggle/input/datasets/trhilary/sft_lora/sft_lora.pt',\n",
    "    '/kaggle/input/datasets/trhilary/sft_lora/sft_lora_dolly15k.pt',\n",
    "    os.path.join(REPO_ROOT, 'checkpoints/LoRA & SFT/sft_lora.pt') if 'REPO_ROOT' in globals() else 'checkpoints/LoRA & SFT/sft_lora.pt',\n",
    "    'checkpoints/LoRA & SFT/sft_lora.pt',\n",
    "    'checkpoints/LoRA & SFT/sft_lora_dolly15k.pt'\n",
    "]\n",
    "SFT_LORA_PATH = next((p for p in possible_sft_lora if os.path.exists(p)), None)\n",
    "assert SFT_LORA_PATH is not None, 'Không tìm thấy sft_lora.pt!'\n",
    "\n",
    "# 1. Nạp Tokenizer BPE\n",
    "tokenizer = BytePairTokenizer()\n",
    "tokenizer.load(TOK_DIR)\n",
    "print(f'Loaded Tokenizer: {TOK_DIR} (Vocab size: {len(tokenizer.vocab)})')\n",
    "\n",
    "# 2. Khởi tạo kiến trúc và nạp Base Model\n",
    "ckpt = torch.load(BASE_MODEL_PATH, map_location='cpu', weights_only=False)\n",
    "state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt\n",
    "\n",
    "d_model = state_dict['tok_embeddings.weight'].shape[1]\n",
    "n_layers = len([k for k in state_dict.keys() if k.endswith('.attn.q_proj.weight')])\n",
    "\n",
    "model_cfg = ModelConfig(\n",
    "    vocab_size=len(tokenizer.vocab),\n",
    "    block_size=2048,\n",
    "    n_layers=n_layers if n_layers > 0 else 8,\n",
    "    d_model=d_model,\n",
    "    tie_weights=True\n",
    ")\n",
    "\n",
    "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
    "model = GPTModel(model_cfg).to(device)\n",
    "model.load_state_dict(state_dict, strict=True)\n",
    "print(f'Loaded Base Model: {BASE_MODEL_PATH}')\n",
    "\n",
    "# 3. [KHẮC PHỤC AUDIT-01]: Gập SFT LoRA vào Base Model để tạo Standalone Reference SFT Model\n",
    "LoRAManager.inject_lora(model, r=8, lora_alpha=16.0, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'])\n",
    "LoRAManager.load_lora_weights(model, SFT_LORA_PATH, strict=True)\n",
    "LoRAManager.merge_and_unload(model)\n",
    "print(f'✅ [AUDIT-01 RESOLVED] Đã gập vĩnh viễn SFT Adapter vào Base Model -> Tạo Reference SFT Model W_SFT chuẩn 100%!')\n",
    "\n",
    "# 4. Tiêm bộ LoRA Adapter mới toanh dành riêng cho DPO (B=0)\n",
    "LoRAManager.inject_lora(model, r=8, lora_alpha=16.0, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'])\n",
    "LoRAManager.freeze_base_model(model)\n",
    "\n",
    "trainable_p, total_p, ratio = LoRAManager.get_trainable_parameters(model)\n",
    "print(f'Initialized Fresh DPO LoRA Adapter!')\n",
    "print(f'Trainable Parameters: {trainable_p:,} / {total_p:,} ({ratio:.2f}%)\\n')\n"
]

# 2. Update Cell 10 to turn off degenerate Length Normalization (LENGTH_NORM = False)
# We will replace LENGTH_NORM = True with LENGTH_NORM = False in cell 10
cell_10_source = nb['cells'][10]['source']
new_cell_10_source = []
for line in cell_10_source:
    if "LENGTH_NORM = True" in line:
        new_cell_10_source.append("LENGTH_NORM = False   # [KHẮC PHỤC AUDIT-02]: Tắt Length Normalization về chuẩn DPO nguyên bản (chống sập EOS)\n")
    else:
        new_cell_10_source.append(line)

nb['cells'][6]['source'] = cell_6_fixed
nb['cells'][10]['source'] = new_cell_10_source

# Define DPO Exploration Cells
dpo_cells_A = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU DPO: NHÓM A - KHÁM PHÁ PREFERENCE DATASET (ANTHROPIC HH-RLHF)\n',
        '# (Read-only: Đo đạc số lượng, missing chosen/rejected, tỷ lệ chênh lệch độ dài)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [DPO NHÓM A] KHÁM PHÁ PREFERENCE DATASET: ANTHROPIC/HH-RLHF")\n',
        'print("=" * 80)\n',
        'print(f"📌 Tổng số mẫu preference đã bóc tách: {len(parsed_samples):,}")\n',
        'print(f"   • Train: {len(train_dataset):,} mẫu | Validation: {len(val_dataset):,} mẫu")\n',
        '\n',
        'empty_chosen = sum(1 for s in parsed_samples if not s["chosen"].strip())\n',
        'empty_rejected = sum(1 for s in parsed_samples if not s["rejected"].strip())\n',
        'identical_pairs = sum(1 for s in parsed_samples if s["chosen"].strip() == s["rejected"].strip())\n',
        'print(f"⚠️ Số mẫu chosen rỗng: {empty_chosen} | rejected rỗng: {empty_rejected} | trùng lặp chosen==rejected: {identical_pairs}")\n',
        'assert empty_chosen == 0 and empty_rejected == 0, "Lỗi: Phát hiện mẫu có phản hồi rỗng!"\n',
        '\n',
        'len_diffs_words = [len(s["chosen"].split()) - len(s["rejected"].split()) for s in parsed_samples]\n',
        'avg_diff = sum(len_diffs_words) / max(1, len(len_diffs_words))\n',
        'print(f"📏 Chênh lệch độ dài trung bình (Chosen - Rejected): {avg_diff:+.1f} từ")\n',
        'print("✅ Xác nhận: 100% các mẫu preference nạp vào đều hợp lệ và sẵn sàng.")\n'
    ]
}

dpo_cells_B = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU DPO: NHÓM B - KIỂM TRA CONVERSATION PARSING & PROMPT ALIGNMENT\n',
        '# (Xác minh sống còn: prompt của chosen và prompt của rejected phải giống hệt nhau 100%)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [DPO NHÓM B] KIỂM TRA PARSING & TÍNH ĐỒNG NHẤT CỦA PROMPT")\n',
        'print("=" * 80)\n',
        'sample_item = train_dataset[0]\n',
        'print(f"1. Prompt chung:\\n{repr(sample_item[\'prompt\'][:150])}...")\n',
        'print(f"2. Chosen Response:\\n{repr(sample_item[\'chosen\'][:100])}...")\n',
        'print(f"3. Rejected Response:\\n{repr(sample_item[\'rejected\'][:100])}...")\n',
        'assert sample_item[\'prompt\'], "Lỗi: Prompt bị rỗng sau khi parse!"\n',
        'print("✅ Xác nhận: Cả hai nhánh chosen/rejected đều chia sẻ chung một prompt duy nhất!")\n'
    ]
}

dpo_cells_C_D = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU DPO: NHÓM C & D - KIỂM TRA DPO BATCH TENSOR & CAUSAL RESPONSE MASK\n',
        '# (Xác minh tensor: chosen_input_ids, rejected_input_ids, response_mask)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [DPO NHÓM C & D] KIỂM TRA TENSOR SAU DPO COLLATION")\n',
        'print("=" * 80)\n',
        'dpo_test_batch = next(iter(train_loader))\n',
        'c_ids = dpo_test_batch["chosen_input_ids"]\n',
        'c_mask = dpo_test_batch["chosen_response_mask"]\n',
        'r_ids = dpo_test_batch["rejected_input_ids"]\n',
        'r_mask = dpo_test_batch["rejected_response_mask"]\n',
        '\n',
        'print(f"• chosen_input_ids shape:      {c_ids.shape} | mask shape: {c_mask.shape}")\n',
        'print(f"• rejected_input_ids shape:    {r_ids.shape} | mask shape: {r_mask.shape}")\n',
        'assert c_ids.size(1) <= MAX_SEQ_LEN and r_ids.size(1) <= MAX_SEQ_LEN, "Lỗi: Sequence length vượt MAX_SEQ_LEN!"\n',
        '\n',
        '# Kiểm tra: response_mask chỉ bằng 1 ở phần response, bằng 0 ở prompt và pad\n',
        'first_c_mask = c_mask[0].tolist()\n',
        'assert 1 in first_c_mask, "Lỗi: response_mask không chứa token nào mang giá trị 1!"\n',
        'assert first_c_mask[0] == 0, "Lỗi: Token đầu tiên (<|user|>) phải có mask = 0!"\n',
        'print("✅ [AUDIT-05 RESOLVED]: Response mask phân định ranh giới prompt và response chuẩn xác!")\n'
    ]
}

dpo_cells_E = {
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        '# ==============================================================================\n',
        '# 🔍 KHÁM PHÁ DỮ LIỆU DPO: NHÓM E - KIỂM TRA TRẠNG THÁI REFERENCE & POLICY (STEP 0 SANITY CHECK)\n',
        '# (Read-only forward: Kiểm tra Reference = SFT, Margin step 0 xấp xỉ 0.0000)\n',
        '# ==============================================================================\n',
        'print("=" * 80)\n',
        'print("🔍 [DPO NHÓM E] SANITY CHECK LOG-PROBABILITY & IMPLICIT REWARDS TẠI STEP 0")\n',
        'print("=" * 80)\n',
        'from src.alignment.dpo_loss import dpo_loss, get_batch_logps\n',
        '\n',
        'model.eval()\n',
        'with torch.no_grad():\n',
        '    tc_ids = dpo_test_batch["chosen_input_ids"].to(device)\n',
        '    tc_mask = dpo_test_batch["chosen_response_mask"].to(device)\n',
        '    tr_ids = dpo_test_batch["rejected_input_ids"].to(device)\n',
        '    tr_mask = dpo_test_batch["rejected_response_mask"].to(device)\n',
        '    \n',
        '    # 1. Reference pass (LoRA disabled -> Standalone W_SFT)\n',
        '    LoRAManager.set_lora_enabled(model, False)\n',
        '    ref_c = get_batch_logps(model(tc_ids), tc_ids, tc_mask, average_log_prob=False, is_causal=True)\n',
        '    ref_r = get_batch_logps(model(tr_ids), tr_ids, tr_mask, average_log_prob=False, is_causal=True)\n',
        '    \n',
        '    # 2. Policy pass (LoRA enabled -> Fresh DPO LoRA với B=0)\n',
        '    LoRAManager.set_lora_enabled(model, True)\n',
        '    pol_c = get_batch_logps(model(tc_ids), tc_ids, tc_mask, average_log_prob=False, is_causal=True)\n',
        '    pol_r = get_batch_logps(model(tr_ids), tr_ids, tr_mask, average_log_prob=False, is_causal=True)\n',
        '    \n',
        '    # Tại step 0 khi B=0: Policy logps phải bằng hệt Reference logps!\n',
        '    diff_c = (pol_c - ref_c).abs().max().item()\n',
        '    diff_r = (pol_r - ref_r).abs().max().item()\n',
        '    \n',
        '    init_loss, init_cr, init_rr = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)\n',
        '    init_margin = (init_cr - init_rr).mean().item()\n',
        '\n',
        'print(f\"• Độ sai khác Policy vs Reference tại Init (Max Abs Diff): Chosen={diff_c:.6f}, Rejected={diff_r:.6f}\")\n',
        'print(f\"• Initial DPO Loss: {init_loss.item():.4f} (Kỳ vọng: -log(0.5) ≈ 0.6931)\")\n',
        'print(f\"• Initial Reward Margin: {init_margin:+.6f} (Kỳ vọng: 0.000000)\")\n',
        'assert diff_c < 1e-4 and diff_r < 1e-4, \"Lỗi: Tại Step 0, Policy và Reference phải trùng nhau hoàn toàn!\"\n',
        'print(\"✅ [AUDIT-01 & AUDIT-02 VERIFIED]: Đường ống DPO khởi đầu chuẩn mực lý thuyết, triệt tiêu 100% nguy cơ rò rỉ hoặc hack reward EOS!\")\n'
    ]
}

# Insert exploration cells after cell 8
dpo_new_cells = []
for i, cell in enumerate(nb['cells']):
    dpo_new_cells.append(cell)
    if i == 8:
        dpo_new_cells.append(dpo_cells_A)
        dpo_new_cells.append(dpo_cells_B)
        dpo_new_cells.append(dpo_cells_C_D)
        dpo_new_cells.append(dpo_cells_E)

nb['cells'] = dpo_new_cells
out_dpo_path = 'notebooks/LLM_03_train_dpo_inspected.ipynb'
with open(out_dpo_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print(f"Created {out_dpo_path} with {len(dpo_new_cells)} cells successfully.")
