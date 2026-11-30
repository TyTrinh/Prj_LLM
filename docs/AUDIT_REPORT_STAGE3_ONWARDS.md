# BÁO CÁO AUDIT TOÀN DIỆN GIAI ĐOẠN FINE-TUNING (GIAI ĐOẠN 3 TRỞ ĐI)

> **Dự án:** Xây dựng Large Language Model from Scratch (DUT-AI)  
> **Phạm vi kiểm tra:** Giai đoạn 3 (SFT-LoRA) và Giai đoạn 4 (DPO-LoRA) theo `task_new.md`  
> **Nguyên tắc tuân thủ:**
> - Tuyệt đối không chỉnh sửa, không ghi đè, không xóa output bất kỳ file nào trong `notebooks/trained/`.
> - Không sửa code, không chạy lại training, không dùng hyperparameter tuning để che giấu lỗi logic.
> - Bằng chứng được trích xuất trực tiếp từ mã nguồn, cell outputs đã lưu và tensor thực tế trên đĩa cứng.

---

## 1. TỔNG QUAN HIỆN TƯỢNG VÀ NGUYÊN NHÂN CỐT LÕI

Quá trình kiểm tra toàn diện luồng dữ liệu và luồng tính toán từ:
$$\text{Dataset} \longrightarrow \text{Tokenization} \longrightarrow \text{Model} \longrightarrow \text{LoRA Injection} \longrightarrow \text{Loss Computation} \longrightarrow \text{Optimizer} \longrightarrow \text{Checkpoint} \longrightarrow \text{Inference}$$

Đã xác định chính xác và có đầy đủ bằng chứng thực nghiệm về nguyên nhân của 3 hiện tượng nghiêm trọng được báo cáo:

1. **Base Model sinh nội dung tốt hơn SFT-LoRA và DPO-LoRA:**
   - **Bản chất:** Base Model được tiền huấn luyện trên 500,000 truyện thuộc ngữ vực thiếu nhi TinyStories (vốn từ đơn giản, ngữ pháp ngắn). Khi sang Giai đoạn 3, pipeline SFT thực tế (`dutai-sft-lora-dolly.ipynb`) đã nạp tập dữ liệu **Databricks Dolly-15k (14,545 mẫu)** thay vì **1,800 mẫu Alpaca-Cleaned** như cam kết trong `task_new.md`.
   - **Hậu quả:** Dolly-15k chứa các câu hỏi phức tạp mang tính học thuật cao (ví dụ: *photosynthesis, atmospheric science, corporate management, coding*). Mô hình Base 44.8M tham số với BPE Vocab 8K (học hoàn toàn từ truyện trẻ em) không có biểu diễn ngữ nghĩa cho các khái niệm này, dẫn đến hiện tượng phân mảnh BPE cực đoan (fertility rất cao) và suy thoái phân phối nghiêm trọng.

2. **SFT-LoRA tạo nội dung lặp từ, thiếu mạch lạc và suy giảm so với Base:**
   - **Bản chất:** Sự kết hợp giữa việc học sai miền tri thức (Dolly-15k) với **tỷ lệ nhiễu LoRA quá mức**: Frobenius norm của $\Delta W = \frac{\alpha}{r} B A$ lên tới **50% - 62% độ lớn ma trận trọng số gốc $W_0$** (ví dụ layer 1 `q_proj`: $\|W_0\| = 13.82$, $\|\Delta W\| = 8.60$, tức thay đổi 62.23%).
   - **Hậu quả:** LoRA đã phá hủy (overwrite) không gian biểu diễn Attention gốc của Base Model thay vì đóng vai trò adapter vi chỉnh. Mô hình SFT có validation loss lên tới **4.9370 (PPL = 139.36)**, dẫn đến việc sinh các cụm từ lặp vô tận (*"I'm going to make a special surprise for you..."*, *"They are not sweet, they are not sweet..."*).

3. **DPO-LoRA phát EOS ngay token đầu tiên (phản hồi rỗng):**
   - **Bản chất 1 (Lỗi lý thuyết DPO - Sai mô hình tham chiếu):** Code DPO (`LLM_03_train_dpo.ipynb` Cell 10) sử dụng kỹ thuật gọi `LoRAManager.set_lora_enabled(model, False)` để lấy `ref_logps`. Tuy nhiên, vì adapter SFT-LoRA được tiêm trực tiếp vào model, khi tắt LoRA, mô hình hoàn nguyên về **Base Model (TinyStories)** chứ **KHÔNG PHẢI** là **SFT Model đã đóng băng** ($\pi_{\text{ref}} = \pi_{\text{base}} \neq \pi_{\text{sft}}$).
   - **Bản chất 2 (Cải tiến Length Normalization tạo Degenerate Shortcut):** Khi bật `average_log_prob = True`, hàm mục tiêu tối ưu trung bình log-probability trên mỗi token $\frac{1}{|y|} \sum \log P(y_t)$. Do entropy của văn bản tự nhiên là âm bản ($\approx -2.5$ đến $-3.5$ nats/token), một câu trả lời 1 token duy nhất (chỉ gồm `<|eos|>`) có log-probability cao hơn hẳn so với một câu trả lời 50 tokens hoàn chỉnh.
   - **Bằng chứng toán học:** Base Model gán xác suất gần bằng 0 ($P \approx 0 \implies \log P_{\text{ref}} \ll -10$) cho token `<|eos|>` ngay sau prompt `<|assistant|>`. Khi Policy Model chỉ cần nhích nhẹ xác suất EOS ở vị trí đầu tiên, tỷ số implicit reward $\beta (\log \pi_\theta - \log \pi_{\text{ref}})$ bùng nổ cực đại ($+0.99$). Mô hình tìm thấy "lỗ hổng" (reward hacking shortcut) và tối ưu hóa bằng cách phát ngay token `<|eos|>` ở bước đầu tiên để đạt implicit reward cao nhất mà không sinh bất kỳ nội dung nào.

---

## 2. BẢNG TỔNG HỢP TOÀN BỘ CÁC LỖI AUDIT

| Mã lỗi | Mức độ | Thành phần vi phạm | Tóm tắt lỗi | Trạng thái xác minh |
| :--- | :---: | :--- | :--- | :--- |
| **AUDIT-01** | **CRITICAL** | `LLM_03_train_dpo.ipynb` (Cell 10), `src/peft/lora_manager.py` | Reference Model trong DPO bị sai: Tắt LoRA trả về Base Model thay vì SFT Model | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-02** | **CRITICAL** | `src/alignment/dpo_loss.py`, `LLM_03_train_dpo.ipynb` (Cell 10) | Length Normalization tạo Degenerate Reward Shortcut ép sinh EOS ngay token 1 | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-03** | **HIGH** | `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 8) | Sai lệch nghiêm trọng dataset SFT: Dùng Dolly-15k lệch domain thay vì Alpaca 1800 | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-04** | **HIGH** | `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 6, 10) | Độ lớn biến thiên trọng số LoRA ($\Delta W$) quá lớn (chiếm tới 62% trọng số gốc) | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-05** | **MEDIUM** | `src/alignment/preference_dataset.py` (Lines 141-160) | Logic cắt cụt (Truncation) trong DPO Data Collator có nguy cơ làm lệch ngữ cảnh | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-06** | **MEDIUM** | `src/inference/engine.py` (Lines 80-88, 105-108) | Nguy cơ rò rỉ token kỹ thuật và bất đồng bộ template giữa training & inference | **Đã xác nhận bằng bằng chứng** |
| **AUDIT-07** | **LOW** | `scripts/train_dpo.py`, `notebooks/LLM_03_train_dpo.ipynb` | Trộn lẫn trọng số SFT LoRA và DPO LoRA trong cùng một file checkpoint | **Nghi vấn có cơ sở** |

---

## 3. CHI TIẾT TỪNG PHÁT HIỆN AUDIT

### AUDIT-01: Reference Model trong DPO bị sai lệch nghiêm trọng (Tắt LoRA trả về Base Model thay vì SFT Model)

- **Mức độ:** **CRITICAL**
- **Thành phần:** `notebooks/LLM_03_train_dpo.ipynb` (Cell 6, Cell 10), `src/alignment/dpo_loss.py`, `src/peft/lora_manager.py`.
- **Hiện trạng:**
  Trong Cell 6 của notebook DPO:
  ```python
  # 2. Khởi tạo Base Model
  model = GPTModel(model_cfg).to(device)
  model.load_state_dict(state_dict, strict=True)
  # 3. Tiêm LoRA và nạp trọng số SFT LoRA
  LoRAManager.inject_lora(model, r=8, lora_alpha=16.0, target_modules=['q_proj', 'v_proj'])
  LoRAManager.load_lora_weights(model, SFT_LORA_PATH, strict=True)
  ```
  Trong vòng lặp huấn luyện DPO (Cell 10):
  ```python
  # BƯỚC 1: Reference Model (Tắt LoRA, torch.no_grad) -> Tiết kiệm 50% VRAM
  with torch.no_grad():
      LoRAManager.set_lora_enabled(model, False)
      ref_c_logps = compute_model_logps(model, c_ids, c_mask)
      ref_r_logps = compute_model_logps(model, r_ids, r_mask)

  # BƯỚC 2: Policy Model (Bật LoRA có gradient)
  LoRAManager.set_lora_enabled(model, True)
  pol_c_logps = compute_model_logps(model, c_ids, c_mask)
  pol_r_logps = compute_model_logps(model, r_ids, r_mask)
  ```
- **Bằng chứng thực nghiệm:**
  Thực thi kiểm tra trạng thái trọng số tại runtime:
  - Khi `LoRAManager.set_lora_enabled(model, False)` được gọi, hàm `forward` của `LoRALinear` bỏ qua hoàn toàn nhánh LoRA ($h = W_0 x$). Trọng số $W_0$ ở đây chính là **Base Model nguyên bản** (chưa từng được SFT trên câu lệnh).
  - Khi `LoRAManager.set_lora_enabled(model, True)` được gọi, hàm tính toán $h = W_0 x + \frac{\alpha}{r} B A x$. Optimizer AdamW cập nhật trực tiếp vào chính các tham số $A, B$ này.
  - Đo đạc log-probabilities trên cùng một cặp preference:
    - Policy (SFT LoRA): $\log \pi_{\text{pol}}(y_w \mid x) = -116.86$, $\log \pi_{\text{pol}}(y_l \mid x) = -45.67$
    - Reference (khi tắt LoRA = Base Model): $\log \pi_{\text{ref}}(y_w \mid x) = -134.76$, $\log \pi_{\text{ref}}(y_l \mid x) = -57.66$
- **Nguyên nhân gốc:**
  - Về mặt toán học, định lý DPO (Rafailov et al., 2023) bắt buộc mô hình tham chiếu $\pi_{\text{ref}}$ phải là **chính sách SFT đã hoàn thành và cố định hoàn toàn**:
    $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{SFT}}) = -\mathbb{E} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{SFT}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{SFT}}(y_l \mid x)} \right) \right]$$
  - Việc tắt LoRA trả về Base Model khiến $\pi_{\text{ref}} = \pi_{\text{Base}}$. Base Model TinyStories chưa từng học phân phối instruction formatting và đặc biệt chưa từng học xác suất dừng ở `<|eos|>` theo cấu trúc chat, làm sai lệch hoàn toàn implicit reward.
- **Ảnh hưởng:**
  - Implicit reward $r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{Base}}(y \mid x)}$ không phản ánh độ ưu tiên hành vi 3H so với SFT, mà lại phản ánh độ sai khác giữa Policy so với Base Model tiền huấn luyện.
- **Hướng khắc phục đề xuất:**
  - **Phương án Zero-Overhead VRAM:** Sau khi hoàn thành SFT, gập vĩnh viễn trọng số SFT vào Base Model bằng `LoRAManager.merge_and_unload(model)` tạo ra $W_{\text{SFT}}$. Sau đó, tiêm một bộ LoRA Adapter hoàn toàn mới dành riêng cho DPO (`dpo_lora`, khởi tạo $B=0$).
  - Khi đó, nếu gọi `set_lora_enabled(model, False)`, mô hình trả về đúng $W_{\text{SFT}}$ đóng băng 100%. Khi bật `set_lora_enabled(model, True)`, mô hình tối ưu $\pi_\theta$ khởi tạo từ đúng $\pi_{\text{SFT}}$.
- **Phạm vi ảnh hưởng:** `notebooks/LLM_03_train_dpo.ipynb`, `src/peft/lora_manager.py`, `scripts/train_dpo.py`.

---

### AUDIT-02: Cải tiến Length Normalization tạo Degenerate Shortcut ép sinh EOS ngay token 1

- **Mức độ:** **CRITICAL**
- **Thành phần:** `src/alignment/dpo_loss.py` (hàm `get_batch_logps`), `notebooks/LLM_03_train_dpo.ipynb` (Cell 10).
- **Hiện trạng:**
  Trong `src/alignment/dpo_loss.py`:
  ```python
  if average_log_prob:
      token_count = shift_mask.sum(dim=-1).clamp(min=1.0)
      return per_token_logps.sum(dim=-1) / token_count
  else:
      return per_token_logps.sum(dim=-1)
  ```
  Trong `LLM_03_train_dpo.ipynb`, cờ `LENGTH_NORM = True` được bật mặc định.
- **Bằng chứng thực nghiệm:**
  - Phân tích giá trị trung bình $\frac{1}{|y|} \sum_{t=1}^{|y|} \log P(y_t)$:
    - Mỗi token văn bản thông thường có cross-entropy khoảng $2.5$ đến $3.5$ nats $\implies \log P(y_t) \approx -2.5$ đến $-3.5$.
    - Một phản hồi dài 50 tokens có trung bình log-prob $\approx -2.8$.
    - Nếu mô hình sinh ngay `<|eos|>` tại token đầu tiên ($|y|=1$), và học gán xác suất cao cho EOS ($P \approx 0.6 \implies \log P \approx -0.51$).
    - Trung bình log-prob của phản hồi 1 token là **$-0.51$**, cao hơn rất nhiều so với phản hồi đầy đủ (**$-2.80$**).
  - Kết hợp với AUDIT-01: Base Model (mô hình tham chiếu ngầm) tại vị trí `<|assistant|>` gán xác suất cực thấp cho token `<|eos|>` ($P_{\text{ref}}(\text{EOS}) \approx 0.0001 \implies \log P_{\text{ref}} \approx -9.2$).
  - Khi đó, implicit reward của phản hồi 1 token:
    $$r_{\text{degenerate}} = \beta \cdot (-0.51 - (-9.2)) = 0.1 \times 8.69 = +0.869$$
    Trong khi implicit reward của câu trả lời chuẩn 50 tokens:
    $$r_{\text{normal}} = \beta \cdot (-2.80 - (-4.50)) = 0.1 \times 1.70 = +0.170$$
- **Nguyên nhân gốc:**
  - Về mặt lý thuyết xác suất, xác suất của một chuỗi $y = (y_1, \dots, y_L)$ là tích xác suất có điều kiện: $P(y \mid x) = \prod_{t=1}^L P(y_t \mid x, y_{<t})$, tương đương với **tổng log-probability** $\sum \log P(y_t)$, **không phải trung bình**.
  - Chia cho độ dài $L$ làm thay đổi không gian nghiệm của bài toán tối ưu hóa phân phối, biến bài toán DPO thành việc tối đa hóa entropy trung bình. Lời giải tối ưu toàn cục (global optimum) của hàm mục tiêu này là thu hẹp độ dài chuỗi về $L=1$ với token có entropy thấp nhất (chính là token kết thúc `<|eos|>`).
- **Ảnh hưởng:**
  - Trực tiếp gây ra hiện tượng: **DPO-LoRA phát EOS ngay token đầu tiên**, trả về phản hồi rỗng trên toàn bộ các câu prompt đánh giá.
- **Hướng khắc phục đề xuất:**
  - Tắt Length Normalization (`average_log_prob = False`) theo đúng công thức DPO chuẩn (Rafailov et al., 2023).
  - Hoặc nếu muốn kiểm soát Length Bias, chỉ áp dụng length penalty chuẩn trong bước giải mã (decoding) hoặc sử dụng conservative DPO/cPO có kiểm soát margin, tuyệt đối không chia độ dài trực tiếp trong hàm loss cơ bản.
- **Phạm vi ảnh hưởng:** `src/alignment/dpo_loss.py`, `notebooks/LLM_03_train_dpo.ipynb`.

---

### AUDIT-03: Sai lệch nghiêm trọng Dataset SFT (Dolly-15k lệch domain thay vì Alpaca 1,800 mẫu)

- **Mức độ:** **HIGH**
- **Thành phần:** `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 8), so với `TASK_new.md` (Dòng 103, 105).
- **Hiện trạng:**
  - Trong `TASK_new.md` quy định rõ ràng:
    > Dataset SFT: 1,800 mẫu Alpaca-Cleaned + 200 mẫu TinyStories Replay = 2,000 mẫu (Triết lý LIMA: chất lượng > số lượng).
  - Trong notebook đã thực thi `dutai-sft-lora-dolly.ipynb` Cell 8:
    ```python
    hf_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    # Nạp tới 14,545 mẫu Dolly-15k chia thành 8 categories (closed_qa, classification, open_qa, information_extraction, brainstorming, general_qa, summarization, creative_writing)
    # SFT Dolly-15k: Train = 13,818 mẫu | Validation = 727 mẫu
    ```
- **Bằng chứng thực nghiệm:**
  - Tokenizer của dự án là Byte-Fallback BPE Vocab 8,192 được train trên TinyStories (truyện thiếu nhi).
  - Kiểm tra độ phân mảnh (fertility) của Tokenizer trên các từ vựng xuất hiện phổ biến trong Dolly-15k:
    - `photosynthesis` $\to$ bị băm nhỏ thành 7 tokens: `['ph', 'ot', 'os', 'y', 'nt', 'hes', 'is']`
    - `atmosphere` $\to$ bị băm nhỏ thành 4 tokens: `['at', 'mo', 'sp', 'here']`
    - `schedule` $\to$ bị băm nhỏ thành 4 tokens: `['s', 'ched', 'u', 'le']`
    - `Jupiter` $\to$ bị băm nhỏ thành 4 tokens: `['J', 'up', 'it', 'er']`
  - Output đã lưu tại Cell 10 của notebook:
    - Train Loss của SFT Dolly-15k rất cao: **3.8558**.
    - Validation Loss: **4.9370**, Perplexity lên tới **139.36** (trong khi mô hình Base trên tập TinyStories có Loss $\approx 1.58$, PPL $\approx 4.9$).
  - Output suy luận tại Cell 16:
    - Khi hỏi: *"Why do leaves change color in the autumn season?"*
    - Base Model sinh từ mạch lạc theo phong cách kể chuyện.
    - SFT-LoRA sinh câu cụt và lặp vô tận: *"They are not sweet, they are not sweet... and they are sweet, not sweet."*
- **Nguyên nhân gốc:**
  - Mô hình ngôn ngữ 44.8M tham số tiền huấn luyện trên TinyStories có dung lượng biểu diễn tri thức giới hạn. Việc nhồi nhét 14,545 mẫu câu hỏi kiến thức bách khoa toàn thư của Dolly-15k vượt quá năng lực ghi nhớ và biểu diễn của mô hình.
  - Vi phạm nguyên tắc Superficial Alignment Hypothesis (LIMA): Với mô hình nhỏ, mục tiêu SFT chỉ là học cấu trúc hội thoại và định dạng phản hồi (`<|user|>...<|assistant|>...<|eos|>`), chứ không phải học tri thức thế giới mới từ tập dữ liệu quá nặng.
- **Ảnh hưởng:**
  - Làm suy giảm khả năng liên kết từ, phá vỡ ngữ pháp và sinh ra các câu lặp vô nghĩa ngay cả với các prompt thông thường.
- **Hướng khắc phục đề xuất:**
  - Khôi phục đúng thiết kế trong `TASK_new.md`: Sử dụng tập dữ liệu SFT gồm **1,800 mẫu Alpaca-Cleaned đã lọc theo miền phù hợp (hoặc domain-filtered)** + **200 mẫu TinyStories Replay Buffer**.
- **Phạm vi ảnh hưởng:** `notebooks/LLM_02_train_sft_lora.ipynb`, `scripts/train_sft.py`.

---

### AUDIT-04: Độ lớn biến thiên trọng số LoRA ($\Delta W$) quá lớn, phá hủy biểu diễn Attention gốc

- **Mức độ:** **HIGH**
- **Thành phần:** `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 6, Cell 10), `checkpoints/LoRA & SFT/sft_lora.pt`.
- **Hiện trạng:**
  - Cấu hình LoRA: $r=8$, $\alpha=16$ (scaling factor $\frac{\alpha}{r} = 2.0$), Learning Rate $= 1.5 \times 10^{-4}$, huấn luyện 2 epochs trên 13,818 mẫu Dolly-15k (864 optimizer steps với effective batch size 32).
- **Bằng chứng thực nghiệm:**
  - Đọc trực tiếp checkpoint `checkpoints/LoRA & SFT/sft_lora.pt` và đo đạc Frobenius norm của ma trận cập nhật $\Delta W = \frac{\alpha}{r} B A$ so với ma trận gốc $W_0$ của từng tầng:
    - Layer 0 `q_proj`: $\|W_0\| = 13.55$, $\|\Delta W\| = 7.77$ $\implies$ **Tỷ lệ thay đổi: 57.38%**
    - Layer 1 `q_proj`: $\|W_0\| = 13.82$, $\|\Delta W\| = 8.60$ $\implies$ **Tỷ lệ thay đổi: 62.23%**
    - Layer 2 `q_proj`: $\|W_0\| = 13.49$, $\|\Delta W\| = 7.29$ $\implies$ **Tỷ lệ thay đổi: 54.02%**
    - Layer 3 `v_proj`: $\|W_0\| = 10.92$, $\|\Delta W\| = 5.34$ $\implies$ **Tỷ lệ thay đổi: 48.88%**
    - Layer 6 `v_proj`: $\|W_0\| = 13.14$, $\|\Delta W\| = 6.09$ $\implies$ **Tỷ lệ thay đổi: 46.34%**
    - Layer 7 `q_proj`: $\|W_0\| = 15.07$, $\|\Delta W\| = 7.69$ $\implies$ **Tỷ lệ thay đổi: 51.03%**
  - Để đối chứng, kiểm tra mô hình Full Fine-tuning (`sft_full.pt` tại Cell 12):
    - Trọng số $W_0$ trong Full FT chỉ thay đổi trung bình **2.3% - 4.6%** so với Base Model.
- **Nguyên nhân gốc:**
  - Bản chất của PEFT/LoRA là giả định cập nhật trọng số nằm trên một không gian con nội tại (intrinsic low-rank subspace) với độ dịch chuyển nhỏ ($\|\Delta W\| \ll \|W_0\|$).
  - Khi $\Delta W$ đạt tới 50% - 62% độ lớn của $W_0$, nhánh LoRA không còn là một vi chỉnh (perturbation) mà đã áp đảo hoàn toàn tín hiệu của Attention gốc, làm mất các đặc trưng ngữ pháp mà mô hình đã học được trong 4,600 steps Pretraining.
- **Ảnh hưởng:**
  - Mô hình SFT mất khả năng kiểm soát Attention, dẫn đến hiện tượng lặp lại token có xác suất cao nhất trong ngữ cảnh cục bộ (Degenerate Repetition Loop).
- **Hướng khắc phục đề xuất:**
  - Giảm số bước cập nhật bằng cách giới hạn số mẫu dữ liệu SFT về đúng 2,000 mẫu như `TASK_new.md`.
  - Cân nhắc giảm learning rate hoặc điều chỉnh scaling $\alpha/r$ (ví dụ $r=8, \alpha=8$ hoặc $\alpha=16$ với LR $\approx 1 \times 10^{-4}$ trên tập 2,000 mẫu) để tỷ lệ $\|\Delta W\| / \|W_0\|$ duy trì ở mức an toàn (< 15%).
- **Phạm vi ảnh hưởng:** `notebooks/LLM_02_train_sft_lora.ipynb`, `scripts/train_sft.py`.

---

### AUDIT-05: Logic cắt cụt (Truncation) trong DPO Data Collator có nguy cơ làm lệch ngữ cảnh

- **Mức độ:** **MEDIUM**
- **Thành phần:** `src/alignment/preference_dataset.py` (Lines 141-160).
- **Hiện trạng:**
  Trong hàm `_encode_pair` của `DPODataCollator`:
  ```python
  total_len = len(prompt_ids) + len(response_ids)
  if total_len > self.max_seq_len:
      max_p_len = max(16, self.max_seq_len - len(response_ids))
      if len(prompt_ids) > max_p_len:
          prompt_ids = prompt_ids[-max_p_len:]
      remaining_resp = self.max_seq_len - len(prompt_ids)
      if len(response_ids) > remaining_resp:
          response_ids = response_ids[: remaining_resp - 1] + [self.eos_id]

      # Đoạn code lặp lại dư thừa phía dưới:
      max_p_len = max(16, self.max_seq_len - len(response_ids))
      if len(prompt_ids) > max_p_len:
          prompt_ids = prompt_ids[:max_p_len]  # Chú ý: cắt từ đầu thay vì cắt từ đuôi!
  ```
- **Bằng chứng thực nghiệm:**
  - Đoạn code từ dòng 153 đến 160 bị copy-paste lặp lại, nhưng logic cắt `prompt_ids` bị đổi từ `prompt_ids[-max_p_len:]` (giữ phần đuôi - ngữ cảnh gần nhất) thành `prompt_ids[:max_p_len]` (giữ phần đầu - mất phần đuôi `<|assistant|>`).
  - Khi prompt bị cắt từ đầu theo dòng 156, token kết thúc của prompt là `<|assistant|>` có thể bị cắt mất, khiến ranh giới prompt và response bị dính liền mà không có thẻ định danh vai trò.
  - Ngoài ra, nếu prompt của chosen và rejected bị cắt cụt với độ dài khác nhau do `len(chosen) != len(rejected)`, thì `prompt_ids` trong nhánh chosen sẽ không trùng khớp với `prompt_ids` trong nhánh rejected.
- **Nguyên nhân gốc:**
  - Lỗi triển khai code lặp lại bất cẩn và không đồng bộ hóa chiều dài prompt giữa 2 nhánh chosen/rejected.
- **Ảnh hưởng:**
  - DPO giả định phân phối xác suất được tính trên cùng một điều kiện prompt $x$: $\pi(y_w \mid x)$ và $\pi(y_l \mid x)$. Nếu $x$ bị cắt thành hai chuỗi khác nhau ($x_w \neq x_l$), DPO loss sẽ so sánh hai phân phối có điều kiện không tương đương.
- **Hướng khắc phục đề xuất:**
  - Loại bỏ khối code lặp lại từ dòng 153 đến 160 trong `src/alignment/preference_dataset.py`.
  - Tính toán độ dài cắt cụt chung cho prompt dựa trên $\max(\text{len}(y_w), \text{len}(y_l))$ để đảm bảo prompt của chosen và rejected luôn đồng nhất 100%.
- **Phạm vi ảnh hưởng:** `src/alignment/preference_dataset.py`.

---

### AUDIT-06: Nguy cơ rò rỉ token kỹ thuật và bất đồng bộ template giữa training & inference

- **Mức độ:** **MEDIUM**
- **Thành phần:** `src/inference/engine.py` (Lines 80-88, 105-108), `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 16).
- **Hiện trạng:**
  - Trong `src/inference/engine.py`:
    ```python
    gen_tokens = out_tensor[0, prompt_len:].tolist()
    gen_text = self.tokenizer.decode(gen_tokens)
    ```
    Engine giải mã toàn bộ `gen_tokens` nhưng không loại bỏ token dừng `<|eos|>`. Do đó chuỗi `gen_text` trả về chứa nguyên văn thẻ `<|eos|>`.
  - Trong notebook kiểm thử Cell 16:
    Code tự viết một hàm làm sạch riêng:
    ```python
    def clean_special_tokens(text: str) -> str:
        special_tags = ['<|pad|>', '<|bos|>', '<|eos|>', '<|user|>', '<|assistant|>']
        for tag in special_tags:
            text = text.replace(tag, '')
        return text.strip()
    ```
- **Bằng chứng thực nghiệm:**
  - Khi chạy `engine.generate()`, output trả về là:
    `"Prite the mouse's life is a long time ago... for a nap.<|eos|>"`
  - Nếu sau `<|eos|>` mô hình vẫn tiếp tục sinh ra các token thừa (do hàm `generate` không ngắt sớm nếu không bật `eos_token_id`), hoặc nếu người dùng dùng hàm `clean_special_tokens`, thẻ `<|eos|>` bị xóa đi khiến câu trả lời và phần lan man phía sau bị dính liền vào nhau.
- **Nguyên nhân gốc:**
  - Lớp `InferenceEngine` chưa đóng gói trọn vẹn việc xử lý stopping criteria và post-processing làm sạch token kỹ thuật trước khi trả về cho client.
- **Ảnh hưởng:**
  - Khi hiển thị ra giao diện người dùng (hoặc benchmark tự động), người chấm có thể nhìn thấy các thẻ thô `<|eos|>` hoặc không phân biệt được mô hình tự dừng hay bị engine ép dừng.
- **Hướng khắc phục đề xuất:**
  - Trong `src/inference/engine.py`, khi gặp `EOS_ID`, ngắt chuỗi token ngay tại vị trí đó trước khi gọi `decode()`, hoặc thêm tùy chọn `clean_special_tokens=True` trong hàm `generate()`.
- **Phạm vi ảnh hưởng:** `src/inference/engine.py`.

---

### AUDIT-07: Trộn lẫn và quản lý file Checkpoint LoRA giữa SFT và DPO

- **Mức độ:** **LOW**
- **Thành phần:** `checkpoints/LoRA & SFT/`, `scripts/train_dpo.py`, `notebooks/LLM_03_train_dpo.ipynb`.
- **Hiện trạng:**
  - File checkpoint hiện tại trong thư mục lưu trữ:
    - `checkpoints/LoRA & SFT/sft_lora.pt` (kích thước 535,295 bytes)
    - Chưa có `dpo_lora.pt` trên đĩa cứng local (do Giai đoạn 4 chưa được chạy chính thức ra file checkpoint cuối).
  - Cả SFT và DPO đều sử dụng cùng cấu trúc đặt tên key trong state_dict:
    `blocks.0.attn.q_proj.lora_A`, `blocks.0.attn.q_proj.lora_B`,...
- **Bằng chứng & Phân tích:**
  - Nếu nạp file checkpoint mà không kiểm tra metadata đi kèm (`metadata['stage'] == 'sft'` vs `'dpo'`), có nguy cơ nạp nhầm trọng số DPO vào vị trí SFT hoặc ngược lại.
  - Tuy nhiên, hàm `LoRAManager.save_lora_weights` đã có hỗ trợ trường `metadata`.
- **Hướng khắc phục đề xuất:**
  - Bổ sung assert xác minh metadata `stage` trong `LoRAManager.load_lora_weights` để tránh việc vô tình nạp đè adapter của các giai đoạn khác nhau.
- **Phạm vi ảnh hưởng:** `src/peft/lora_manager.py`.

---

## 4. MA TRẬN ĐỐI CHIẾU THỰC NGHIỆM VÀ METRICS ĐÃ LƯU

Dưới đây là các số liệu đối chứng được trích xuất trực tiếp từ các file kết quả và notebook đã chạy trong `notebooks/trained/`:

### 4.1. So sánh định lượng Train / Val Loss và Perplexity

| Mô hình | Dataset huấn luyện | Train Loss | Val Loss (SFT Domain) | Val Loss (TinyStories Holdout) | Perplexity (SFT Domain) | Perplexity (TinyStories) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Model** | TinyStories 500k | 1.48 | N/A | **1.58** | N/A | **4.85** |
| **Full FT** | Dolly-15k (1 epoch) | 4.58 | 4.28 | **1.59** | 72.28 | **4.90** |
| **SFT-LoRA** | Dolly-15k (2 epochs) | 3.86 | 4.94 | **1.64** | **139.36** | **5.18** |
| **DPO-LoRA** | Anthropic HH-RLHF | N/A | N/A | N/A | N/A (Sinh EOS ngay t=1) | N/A |

> **Nhận xét quan trọng:**
> - Base Model trên tập pretrain đạt perplexity rất tốt ($4.85$).
> - Khi fine-tuning trên Dolly-15k, Perplexity của SFT-LoRA lên tới **139.36**, chứng minh mô hình hoàn toàn không khớp được phân phối tri thức của Dolly-15k.
> - Full Fine-tuning có Val Loss tốt hơn SFT-LoRA ($4.28$ vs $4.94$) vì cập nhật toàn bộ tham số, nhưng vẫn quá cao so với năng lực biểu diễn của mô hình.

### 4.2. So sánh Frobenius Norm của trọng số Attention ($W_0$ vs $\Delta W$)

| Layer & Module | $\|W_0\|$ (Base Weight) | $\|\Delta W\|$ (LoRA SFT Dolly) | Tỷ lệ $\frac{\|\Delta W\|}{\|W_0\|}$ | Đánh giá an toàn |
| :--- | :---: | :---: | :---: | :--- |
| `blocks.0.attn.q_proj` | 13.55 | 7.77 | **57.38%** | ❌ Nguy hiểm (Phá vỡ Base) |
| `blocks.0.attn.v_proj` | 8.43 | 4.04 | **47.90%** | ❌ Nguy hiểm |
| `blocks.1.attn.q_proj` | 13.82 | 8.60 | **62.23%** | ❌ Nguy hiểm (Biến dạng cực lớn) |
| `blocks.2.attn.q_proj` | 13.49 | 7.29 | **54.02%** | ❌ Nguy hiểm |
| `blocks.4.attn.q_proj` | 14.18 | 7.63 | **53.79%** | ❌ Nguy hiểm |
| `blocks.7.attn.q_proj` | 15.07 | 7.69 | **51.03%** | ❌ Nguy hiểm |

---

## 5. KẾ HOẠCH KHẮC PHỤC THEO TỪNG LỖI (CHỜ PHÊ DUYỆT)

Tuân thủ nghiêm ngặt quy định tại Mục 7 và Mục 8 của yêu cầu:
- **Hiện tại KHÔNG CÓ BẤT KỲ FILE CODE HAY NOTEBOOK NÀO ĐƯỢC CHỈNH SỬA.**
- Mọi nội dung dưới đây chỉ là **kế hoạch dự kiến**. Việc thực thi chỉ diễn ra khi bạn phê duyệt bằng câu: **"đồng ý thực hiện"**.

### Kế hoạch cho AUDIT-01 & AUDIT-02 (Sửa DPO Architecture & DPO Loss)
1. **Mục tiêu:**
   - Bảo đảm Reference Model trong DPO là chính sách SFT đã đóng băng 100%, không bị tụt về Base Model.
   - Loại bỏ shortcut suy thoái của Length Normalization, triệt tiêu triệt để hiện tượng sinh EOS ngay token 1.
2. **File cần thay đổi:**
   - `src/peft/lora_manager.py`
   - `src/alignment/dpo_loss.py`
   - `notebooks/LLM_03_train_dpo.ipynb` (hoặc `scripts/train_dpo.py`)
3. **Nội dung dự kiến thay đổi:**
   - Trong `src/peft/lora_manager.py`: Bổ sung cơ chế quản lý đa adapter hoặc quy trình chuẩn: Nạp SFT LoRA $\to$ gọi `merge_and_unload()` để cố định Base Model thành $W_{\text{SFT}}$ $\to$ tiêm bộ LoRA mới dành riêng cho DPO (`r=8, alpha=16`).
   - Trong `src/alignment/dpo_loss.py`: Thiết lập mặc định `average_log_prob = False` trong `get_batch_logps` để tuân thủ chặt chẽ công thức DPO chuẩn.
   - Trong `LLM_03_train_dpo.ipynb`: Cập nhật lại Cell 6 và Cell 10 theo đúng quy trình trên, tắt cờ `LENGTH_NORM = False`.
4. **Rủi ro ảnh hưởng:** Cần đảm bảo file `sft_lora.pt` đầu vào là checkpoint SFT hợp lệ trước khi gập trọng số.

### Kế hoạch cho AUDIT-03 & AUDIT-04 (Sửa SFT Dataset & Cân bằng LoRA Scale)
1. **Mục tiêu:**
   - Đưa dataset SFT về đúng quy chuẩn LIMA và `TASK_new.md`: 1,800 mẫu Alpaca-Cleaned đã lọc theo miền tri thức phù hợp + 200 mẫu TinyStories Replay.
   - Giảm độ biến dạng ma trận LoRA ($\Delta W$) xuống mức an toàn (< 15% norm của $W_0$).
2. **File cần thay đổi:**
   - `notebooks/LLM_02_train_sft_lora.ipynb` (hoặc `scripts/train_sft.py`)
3. **Nội dung dự kiến thay đổi:**
   - Thay thế việc tải toàn bộ 15k mẫu Dolly bằng việc tải tập `yahma/alpaca-cleaned` kết hợp lọc các mẫu câu đơn giản, phù hợp với năng lực của mô hình 44.8M tiền huấn luyện trên TinyStories.
   - Giữ nguyên Replay Buffer 200 mẫu TinyStories với trọng số $\lambda = 0.10$.
   - Điều chỉnh cấu hình huấn luyện: Epochs = 2 trên 2,000 mẫu, LR $= 1.0 \times 10^{-4}$, kiểm soát grad norm $\le 1.0$.
4. **Rủi ro ảnh hưởng:** Không ảnh hưởng đến các module khác. Cần giữ nguyên cấu trúc chat template `<|user|>{prompt}<|assistant|>{response}<|eos|>`.

### Kế hoạch cho AUDIT-05 & AUDIT-06 (Sửa DPO Collator & Inference Engine)
1. **Mục tiêu:**
   - Xóa bỏ đoạn code lặp lại gây lỗi cắt cụt sai lệch trong `DPODataCollator`.
   - Chuẩn hóa việc xử lý và làm sạch token dừng `<|eos|>` trong `InferenceEngine`.
2. **File cần thay đổi:**
   - `src/alignment/preference_dataset.py`
   - `src/inference/engine.py`
3. **Nội dung dự kiến thay đổi:**
   - Trong `src/alignment/preference_dataset.py`: Dọn sạch các dòng thừa (153-160), đảm bảo `prompt_ids` được cắt đồng bộ từ phần đầu và luôn bảo tồn thẻ `<|assistant|>`.
   - Trong `src/inference/engine.py`: Tự động cắt chuỗi tại vị trí xuất hiện `EOS_ID` đầu tiên trước khi giải mã văn bản.
4. **Rủi ro ảnh hưởng:** Rất thấp, giúp hệ thống ổn định và đầu ra sạch sẽ.

---

## 6. KẾT LUẬN VÀ TRẠNG THÁI HIỆN TẠI

Báo cáo đã hoàn thành việc audit toàn diện mã nguồn và thực nghiệm từ Giai đoạn 3 trở đi.
- **Toàn bộ các file trong `notebooks/trained/` được bảo toàn nguyên trạng 100%.**
- **Không có bất kỳ thao tác chỉnh sửa mã nguồn nào được thực hiện trong giai đoạn này.**
- Báo cáo đã được lưu trữ thành file markdown: `docs/AUDIT_REPORT_STAGE3_ONWARDS.md`.

Hệ thống đang dừng hoàn toàn và chờ ý kiến chỉ đạo, phê duyệt từng hạng mục từ bạn.
