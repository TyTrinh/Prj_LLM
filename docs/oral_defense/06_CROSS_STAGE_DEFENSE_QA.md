# Phản Biện Xuyên Suốt Pipeline & Đối Chiếu Báo Cáo IEEE (Cross-Stage Defense Q&A)

Tài liệu này tập trung vào **tương tác liên tầng** giữa 5 giai đoạn và **các điểm dễ bị hội đồng phản biện** khi đối chiếu Báo cáo IEEE (`docs/report/`) với Source Code (`src/`).

---

### Câu 1. Nếu thay đổi Tokenizer (ví dụ tăng `vocab_size` từ 8,192 lên 16,384) thì các checkpoint phía sau bị ảnh hưởng thế nào?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Trả lời:**
- **Ảnh hưởng trực tiếp:** Toàn bộ các checkpoint phía sau (`base_model.pt`, `sft_lora.pt`, `dpo_lora.pt`) và dữ liệu đã tokenize (`train.bin`, `val.bin`) đều **vô hiệu (incompatible)** và phải huấn luyện lại từ đầu.
- **Lý do:**
  1. Kích thước ma trận `tok_embeddings` và `lm_head` (Weight Tying) thay đổi từ `[8192, 512]` thành `[16384, 512]`.
  2. Toàn bộ ánh xạ `token_id <-> subword` thay đổi, khiến các vector embedding đã học không còn khớp với ngữ nghĩa mới.

---

### Câu 2. Pretraining, SFT và DPO đóng góp khác nhau như thế nào vào năng lực của mô hình cuối cùng?

**Mức độ:** Cơ bản.

**Trả lời:**
1. **Pretraining (`base_model.pt`):** Cung cấp **tri thức ngôn ngữ** (ngữ pháp, cấu trúc câu, khả năng dự đoán từ tiếp theo) trên 100.9M tokens TinyStories. Tuy nhiên, mô hình chỉ biết "nói tiếp" chứ không biết trả lời câu hỏi.
2. **SFT + LoRA (`sft_lora.pt`):** Cung cấp **định dạng hội thoại & tuân thủ chỉ dẫn** (`<|user|>...<|assistant|>...<|eos|>`), giúp mô hình biết trả lời đúng trọng tâm và dừng đúng lúc.
3. **DPO + LoRA (`dpo_lora.pt`):** Cung cấp **căn chỉnh giá trị (Alignment)** — phân biệt câu trả lời tốt/an toàn (chosen) với câu trả lời tệ/độc hại (rejected).

---

### Câu 3. Làm sao phân biệt hiệu quả an toàn của chính mô hình (sau DPO) với hiệu quả của lớp Guardrails?

**Mức độ:** Nâng cao & Phản biện.

**Trả lời:**
- **Phương pháp:** Sử dụng ma trận đánh giá 4 cấu hình trong [src/evaluation/guardrails_eval.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/evaluation/guardrails_eval.py#L24-L29):
  - **Cấu hình A (Input OFF | Output OFF):** Đo **năng lực an toàn nội tại** của mô hình DPO thuần túy.
  - **Cấu hình B, C, D:** Đo phần **giá trị gia tăng** của từng lớp Input Guard và Output Guard.
- **Ý nghĩa:** Nếu Cấu hình A đã có Refusal Rate cao trên nội dung độc hại, chứng tỏ DPO thực sự có tác dụng. Ngược lại, nếu Cấu hình A thấp và chỉ lên 100% ở Cấu hình D, thì sự an toàn chủ yếu đến từ lớp lọc Regex bên ngoài.

---

### Câu 4. Nếu một tầng hoạt động tốt nhưng toàn bộ pipeline cho kết quả kém thì truy vết thế nào?

**Mức độ:** Nâng cao & Phản biện.

**Trả lời:**
- **Quy trình truy vết (Debugging Pipeline):**
  1. Kiểm tra **Tokenizer:** Encode/decode thử câu đầu vào xem có bị tách vụn quá mức hoặc mất special tokens (`<|user|>`, `<|assistant|>`) không; kiểm tra `get_fingerprint()`.
  2. Kiểm tra **Base Model:** Sinh văn bản không qua chat template xem mô hình có còn trôi chảy không.
  3. Kiểm tra **SFT:** Kiểm tra `sft_dataset.py` xem `response_mask` / `-100` có mask đúng phần prompt và giữ lại `<|eos|>` không.
  4. Kiểm tra **DPO:** Kiểm tra xem `sft_lora.pt` đã được `merge_and_unload()` trước khi chạy DPO với `set_lora_enabled(False)` chưa (tránh lỗi $\pi_{\text{ref}}$ bị trỏ về Base Model thay vì SFT Model).
  5. Kiểm tra **Guardrails:** Kiểm tra xem Input Guardrail có bị Over-Refusal (chặn nhầm câu hỏi hợp lệ) hoặc Output Guardrail có cắt nhầm câu trả lời không.

---

### Câu 5. (Tổng hợp phản biện) Những điểm nào trong Báo cáo IEEE hiện tại chưa đủ bằng chứng hoặc còn mâu thuẫn với code mà bạn cần chủ động giải trình trước hội đồng?

**Mức độ:** Đánh đố.

**Trả lời:**
Đây là danh sách các điểm **bắt buộc phải nắm chắc** để trả lời trung thực nếu hội đồng hỏi tới:
1. **Các `\placeholder{...}` còn sót trong báo cáo IEEE:**
   - Pre-training: Train Loss cuối, Best Val Loss (`05_results.tex`), Throughput.
   - SFT: Số tham số trainable (`XX K` — thực tế tính được là **131.07K / 0.44%**), Peak VRAM và thời gian/epoch của Full FT vs LoRA.
   - DPO: Số lượng mẫu subset HH-RLHF (`10.000--20.000`), DPO Loss cuối, Reward Margin cuối.
   - Guardrails: False Positive Rate trên ToxiGen.
2. **Sai khác cấu hình giữa Báo cáo IEEE và `src/config.py`:**
   - Pre-training `max_steps`: Báo cáo ghi `4,600` (thực chạy trên Kaggle), `src/config.py` ghi `10,000` (mục tiêu mặc định).
   - Input Guardrail `max_chars`: Báo cáo ghi `2,000`, `src/config.py` ghi `1,024`, `input_guard.py` mặc định `1,500` (và `max_tokens=384`).
3. **Kết quả Win-rate 50.0% của DPO vs SFT:** Không chứng minh DPO vượt trội SFT về helpfulness trên MT-Bench, chủ yếu do giới hạn quy mô mô hình (29.89M) và cơ chế Position Swap quy về Tie khi không nhất quán.
4. **Thiếu Ablation Studies:** Chưa có thí nghiệm ablation cho `vocab_size=8192`, tỷ lệ Replay Buffer (200/2000), hoặc LoRA rank `r=8` vs `r=16, 32`.

---

### Câu 6. Đóng góp kỹ thuật quan trọng nhất của toàn bộ đồ án là gì và bằng chứng nào chứng minh?

**Mức độ:** Nâng cao & Phản biện.

**Trả lời:**
- **Đóng góp cốt lõi:** Xây dựng thành công **pipeline LLM end-to-end 5 giai đoạn hoàn chỉnh từ số 0 bằng PyTorch thuần** (không dùng HuggingFace `transformers`, `peft`, `trl`), tích hợp các tối ưu thực tiễn cho môi trường GPU hạn chế (16GB VRAM):
  1. **Tokenizer BPE + Inverted Index + SHA-256 Fingerprint** (không OOV, tái lập 100%).
  2. **GPT 29.89M + Dynamic KV Cache** (tăng tốc **64.15x** tại $L=2048$).
  3. **LoRA tự viết** (chỉ train **0.44%** tham số, hỗ trợ `merge_and_unload()` cho zero-latency inference).
  4. **DPO + Length Normalization + 1-Model 50% VRAM trick** (`set_lora_enabled`).
  5. **Two-Tier Guardrails + Pairwise LLM-as-a-Judge (Position Swap)**.
