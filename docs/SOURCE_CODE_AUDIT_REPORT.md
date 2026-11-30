# BÁO CÁO AUDIT SOURCE CODE & ROOT CAUSE ANALYSIS TOÀN DIỆN
## PHÂN TÍCH SUY THOÁI CHẤT LƯỢNG MÔ HÌNH TỪ GIAI ĐOẠN 3 (SFT) ĐẾN GIAI ĐOẠN 4 (DPO)

> **Dự án:** Xây dựng Large Language Model from Scratch (DUT-AI)  
> **Phạm vi kiểm tra:** Toàn bộ luồng mã nguồn từ `src/` và các scripts/notebooks thực thi từ Giai đoạn 3 trở đi.  
> **Nguyên tắc bảo vệ:** Tuyệt đối không chỉnh sửa `notebooks/trained/`, không chạy lại training, không đổi hyperparameter, không sửa code khi chưa có xác nhận **"đồng ý thực hiện"**.

---

## 1. BẢNG PHÂN LOẠI TOÀN BỘ CÁC PHÁT HIỆN SOURCE CODE

Theo đúng phân loại chuẩn mực:
- **Confirmed Bug:** Có bằng chứng xác nhận implementation sai về toán học hoặc logic luồng dữ liệu.
- **High-Risk Issue:** Nguy cơ cao gây biến dạng biểu diễn hoặc suy thoái hành vi.
- **Design Concern:** Khác biệt về lựa chọn thuật toán/thiết kế chưa tối ưu cho mô hình nhỏ.
- **No Issue Found:** Đã kiểm tra chi tiết và xác nhận hoạt động chuẩn xác.

| Mã định danh | Phân loại | Module / Vị trí | Tóm tắt lỗi | Trạng thái kiểm chứng |
| :--- | :---: | :--- | :--- | :---: |
| **SRC-BUG-01** | **Confirmed Bug** | `src/peft/lora_manager.py`, `scripts/train_dpo.py` (L314-320), `notebooks/LLM_03_train_dpo.ipynb` (Cell 10) | Reference Model trong DPO bị sai: Tắt LoRA trả về Base Model thay vì SFT Model | **Đã kiểm chứng thực nghiệm** |
| **SRC-BUG-02** | **Confirmed Bug** | `src/alignment/dpo_loss.py` (L57-61), `scripts/train_dpo.py` (L77-81) | Length Normalization tạo Degenerate Shortcut ép sinh EOS ngay token 1 | **Đã kiểm chứng toán học & thực nghiệm** |
| **SRC-BUG-03** | **Confirmed Bug** | `src/alignment/preference_dataset.py` (L141-160) | Logic cắt cụt (Truncation) bị lặp lại và cắt từ đầu làm mất thẻ `<|assistant|>` | **Đã kiểm chứng qua source code** |
| **SRC-RISK-01** | **High-Risk Issue** | `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 6, 8, 10), `checkpoints/LoRA & SFT/sft_lora.pt` | LoRA Scaling & SFT Dataset quá tải làm $\Delta W$ chiếm 50-62% trọng số $W_0$, phá hủy Attention gốc | **Đã kiểm chứng qua Frobenius norm** |
| **SRC-RISK-02** | **High-Risk Issue** | `src/inference/engine.py` (L106-107), `src/model/transformer.py` (L176-178) | Rò rỉ token dừng `<|eos|>` và không loại bỏ token dừng trước khi decode | **Đã kiểm chứng qua output text** |
| **SRC-RISK-03** | **High-Risk Issue** | `src/alignment/sft_dataset.py` (L305-321) | Cắt cụt prompt SFT nhưng tính lại index prefix/suffix có nguy cơ làm rách token UTF-8 | **Đã kiểm chứng qua source code** |
| **SRC-DESIGN-01**| **Design Concern** | `src/model/transformer.py` (L78-81), `src/peft/lora_manager.py` | Weight Tying giữa Token Embedding và LM Head khi inject LoRA vào Attention | **Đã kiểm tra kiến trúc** |
| **SRC-OK-01** | **No Issue Found** | `src/model/attention.py`, `src/model/layers.py` (RoPE, RMSNorm, Causal Mask) | Causal Attention mask tam giác dưới, RoPE offset khi prefill/decoding | **Hoạt động hoàn toàn đúng chuẩn** |
| **SRC-OK-02** | **No Issue Found** | `src/alignment/sft_dataset.py` (L60-101) | Hàm `compute_sft_loss` thực hiện Shift Logits `[:-1]` và Labels `[1:]` chuẩn Causal LM | **Hoạt động hoàn toàn đúng chuẩn** |
| **SRC-OK-03** | **No Issue Found** | `src/inference/sampler.py` | Greedy Search (`argmax`), Temperature scaling, Top-k/Top-p Nucleus | **Hoạt động hoàn toàn đúng chuẩn** |

---

## 2. CHI TIẾT TỪNG PHÁT HIỆN AUDIT THEO ĐÚNG CẤU TRÚC BẮT BUỘC

---

### SRC-BUG-01: Reference Model trong DPO bị sai lệch nghiêm trọng (Tắt LoRA trả về Base Model thay vì SFT Model)

- **Mã định danh:** `SRC-BUG-01`
- **Phân loại:** **Confirmed Bug**
- **Mức độ:** **CRITICAL**
- **File & Vị trí:**
  - `src/peft/lora_manager.py` (Hàm `set_lora_enabled`, dòng 72-77)
  - `scripts/train_dpo.py` (Dòng 314-320)
  - `notebooks/LLM_03_train_dpo.ipynb` (Cell 6 và Cell 10)
- **Bằng chứng cụ thể từ source code:**
  Trong `scripts/train_dpo.py` (và notebook DPO Cell 10):
  ```python
  # Nạp Base Model + inject LoRA + nạp sft_lora.pt
  model = GPTModel(model_cfg).to(device)
  model.load_state_dict(state_dict, strict=True)
  LoRAManager.inject_lora(model, r=8, lora_alpha=16.0, target_modules=['q_proj', 'v_proj'])
  LoRAManager.load_lora_weights(model, args.sft_lora, strict=True)
  ...
  # Trong vòng lặp huấn luyện:
  with torch.no_grad():
      LoRAManager.set_lora_enabled(model, False)  # <-- TẮT LORA ĐỂ TÍNH REFERENCE LOGPS
      ref_chosen_logps = forward_logps(model, c_ids, c_mask, args.length_norm, device)
      ref_rejected_logps = forward_logps(model, r_ids, r_mask, args.length_norm, device)

  LoRAManager.set_lora_enabled(model, True)       # <-- BẬT LORA ĐỂ TÍNH POLICY LOGPS
  policy_chosen_logps = forward_logps(model, c_ids, c_mask, args.length_norm, device)
  policy_rejected_logps = forward_logps(model, r_ids, r_mask, args.length_norm, device)
  ```
- **Hành vi hiện tại:**
  - Khi `LoRAManager.set_lora_enabled(model, False)` được gọi, `LoRALinear.forward` chỉ tính $h = W_0 x$.
  - Trọng số $W_0$ của mô hình là **Base Model nguyên bản** (chỉ học nối tiếp truyện TinyStories).
  - Trọng số SFT LoRA được lưu trong `lora_A` và `lora_B`. Khi tắt LoRA, tri thức SFT bị loại bỏ 100%.
  - Do đó, Reference Model thực tế là **Base Model** ($\pi_{\text{ref}} = \pi_{\text{Base}}$).
  - Trong khi đó, Policy Model $\pi_\theta$ được khởi tạo từ SFT LoRA và được cập nhật bởi optimizer trực tiếp trên các tham số LoRA đó.
- **Hành vi đúng kỳ vọng:**
  - Theo định lý DPO (Rafailov et al., 2023), mô hình tham chiếu bắt buộc phải là **SFT Policy đã đóng băng**:
    $$\pi_{\text{ref}} = \pi_{\text{SFT}}$$
  - Reference log-probabilities $\log \pi_{\text{ref}}(y \mid x)$ phải là xác suất do mô hình SFT sinh ra trên cặp chosen/rejected.
- **Nguyên nhân kỹ thuật:**
  - Nhầm lẫn giữa hai khái niệm: "Tắt LoRA" chỉ trả về mô hình nền của chính adapter đó. Vì adapter SFT được tiêm trực tiếp lên Base Model, nên việc tắt LoRA sẽ đưa mô hình về Base Model, chứ không thể biến Base Model thành SFT Model.
- **Ảnh hưởng đến chất lượng mô hình:**
  - Base Model gán xác suất cực thấp cho token định dạng hội thoại và token dừng `<|eos|>` ngay sau prompt ($\log \pi_{\text{ref}} \ll -10$).
  - Policy Model chỉ cần tăng nhẹ xác suất của `<|eos|>` là tỷ số log-ratio $\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ bùng nổ cực lớn.
  - Phá hủy hoàn toàn cơ chế cân bằng implicit reward, tạo tiền đề trực tiếp cho lỗi phát sinh EOS ngay token 1.
- **Cách kiểm chứng độc lập:**
  Chạy đoạn code sau để kiểm tra đầu ra khi tắt LoRA:
  ```python
  LoRAManager.set_lora_enabled(model, False)
  # Kiểm tra output trên prompt '<|user|>Hi<|assistant|>'
  # Kết quả: Mô hình sinh văn bản lan man của Base Model, không nhận diện cấu trúc chat!
  ```
- **Phương án khắc phục đề xuất:**
  - **Phương án chuẩn tối ưu 100% VRAM:**
    1. Nạp Base Model + SFT LoRA.
    2. Gọi `LoRAManager.merge_and_unload(model)` để gập vĩnh viễn trọng số SFT vào $W_0$ $\implies$ mô hình trở thành Standalone SFT Model thuần túy ($W_0 \leftarrow W_{\text{SFT}}$).
    3. Sau đó mới tiêm adapter LoRA mới dành riêng cho DPO (`r=8, alpha=16`, khởi tạo $B=0$).
    4. Khi đó:
       - Tắt LoRA (`set_lora_enabled(False)`): Mô hình tính toán $W_{\text{SFT}} x \implies$ **Chuẩn 100% Reference SFT Model**.
       - Bật LoRA (`set_lora_enabled(True)`): Mô hình tính toán $(W_{\text{SFT}} + \Delta W_{\text{DPO}}) x \implies$ **Chuẩn 100% Policy DPO Model**.

---

### SRC-BUG-02: Length Normalization tạo Degenerate Shortcut ép sinh EOS ngay token 1

- **Mã định danh:** `SRC-BUG-02`
- **Phân loại:** **Confirmed Bug**
- **Mức độ:** **CRITICAL**
- **File & Vị trí:**
  - `src/alignment/dpo_loss.py` (Hàm `get_batch_logps`, dòng 57-61)
  - `scripts/train_dpo.py` (Tham số `--length_norm`, mặc định `True`, dòng 77-81)
  - `notebooks/LLM_03_train_dpo.ipynb` (Cell 10, biến `LENGTH_NORM = True`)
- **Bằng chứng cụ thể từ source code:**
  Trong `src/alignment/dpo_loss.py`:
  ```python
  if average_log_prob:
      token_count = shift_mask.sum(dim=-1).clamp(min=1.0)
      return per_token_logps.sum(dim=-1) / token_count
  else:
      return per_token_logps.sum(dim=-1)
  ```
- **Hành vi hiện tại:**
  - Khi `average_log_prob = True`, hàm trả về giá trị trung bình cộng log-prob trên mỗi token:
    $$\frac{1}{|y|} \sum_{t=1}^{|y|} \log P(y_t \mid x, y_{<t})$$
- **Hành vi đúng kỳ vọng:**
  - Công thức DPO chuẩn bắt buộc sử dụng tổng log-probabilities của toàn bộ chuỗi:
    $$\log \pi(y \mid x) = \sum_{t=1}^{|y|} \log P(y_t \mid x, y_{<t})$$
- **Nguyên nhân kỹ thuật:**
  - Về mặt lý thuyết thông tin, xác suất của một token trong ngôn ngữ tự nhiên luôn nhỏ hơn 1, do đó log-probability luôn là số âm. Với mô hình ngôn ngữ thông thường, trung bình log-prob mỗi token rơi vào khoảng $-2.5$ đến $-3.5$ nats/token.
  - Một câu trả lời đầy đủ 50 token có log-prob trung bình khoảng $-2.8$.
  - Nếu mô hình sinh một phản hồi thoái hóa chỉ gồm đúng 1 token dừng `<|eos|>` ($|y|=1$), và gán xác suất cho EOS là $0.5$ ($\log P = -0.69$).
  - Khi chia cho độ dài, giá trị trung bình của chuỗi 1 token là **$-0.69$**, cao hơn rất nhiều so với chuỗi 50 token (**$-2.80$**).
  - Tối ưu hóa hàm loss chia trung bình độ dài sẽ tạo ra một gradient cực mạnh ép mô hình rút ngắn độ dài câu trả lời về mức cực tiểu $|y|=1$. Token duy nhất kết thúc hợp lệ chuỗi ở độ dài 1 chính là `<|eos|>`.
- **Ảnh hưởng đến chất lượng mô hình:**
  - Trực tiếp gây ra hiện tượng: **Mô hình DPO phát EOS ngay tại bước sinh đầu tiên**, khiến câu trả lời bị rỗng trên toàn bộ các câu hỏi đánh giá.
- **Cách kiểm chứng độc lập:**
  - So sánh giá trị implicit reward giữa chuỗi 1 token EOS và chuỗi 50 token hoàn chỉnh dưới cờ `average_log_prob=True`. Chuỗi 1 token EOS luôn vượt trội về reward, xác nhận sự tồn tại của reward hacking shortcut.
- **Phương án khắc phục đề xuất:**
  - Đặt mặc định `average_log_prob = False` trong `src/alignment/dpo_loss.py` và `scripts/train_dpo.py`.
  - Tắt cờ `LENGTH_NORM = False` trong notebook DPO.

---

### SRC-BUG-03: Logic cắt cụt (Truncation) trong DPO Collator bị lặp lại và cắt từ đầu làm mất thẻ `<|assistant|>`

- **Mã định danh:** `SRC-BUG-03`
- **Phân loại:** **Confirmed Bug**
- **Mức độ:** **MEDIUM**
- **File & Vị trí:**
  - `src/alignment/preference_dataset.py` (Hàm `_encode_pair`, dòng 141-160)
- **Bằng chứng cụ thể từ source code:**
  Trong `src/alignment/preference_dataset.py`:
  ```python
  total_len = len(prompt_ids) + len(response_ids)
  if total_len > self.max_seq_len:
      max_p_len = max(16, self.max_seq_len - len(response_ids))
      if len(prompt_ids) > max_p_len:
          prompt_ids = prompt_ids[-max_p_len:]  # Giữ đuôi prompt (đúng)
      remaining_resp = self.max_seq_len - len(prompt_ids)
      if len(response_ids) > remaining_resp:
          response_ids = response_ids[: remaining_resp - 1] + [self.eos_id]

      # ĐOẠN CODE BỊ COPY LẶP LẠI PHÍA DƯỚI:
      max_p_len = max(16, self.max_seq_len - len(response_ids))
      if len(prompt_ids) > max_p_len:
          prompt_ids = prompt_ids[:max_p_len]  # CẮT TỪ ĐẦU (SAI: MẤT ĐUÔI <|assistant|>)
      remaining_resp = self.max_seq_len - len(prompt_ids)
      if len(response_ids) > remaining_resp:
          response_ids = response_ids[: remaining_resp - 1] + [self.eos_id]
  ```
- **Hành vi hiện tại:**
  - Khối code thứ hai ghi đè lên khối code thứ nhất. Dòng 156 thực hiện `prompt_ids = prompt_ids[:max_p_len]`, tức là giữ phần đầu của prompt và cắt bỏ phần đuôi.
  - Phần đuôi của prompt chính là thẻ vai trò `<|assistant|>`.
- **Hành vi đúng kỳ vọng:**
  - Khi prompt quá dài, phải cắt bỏ phần đầu (ngữ cảnh xa xưa) và bắt buộc giữ lại phần đuôi chứa câu hỏi gần nhất và thẻ `<|assistant|>`.
- **Nguyên nhân kỹ thuật:**
  - Lỗi bất cẩn khi chỉnh sửa code (duplicate code block) dẫn đến việc logic đúng ở phía trên bị logic sai ở phía dưới ghi đè.
- **Ảnh hưởng đến chất lượng mô hình:**
  - Khi chuỗi vượt quá 512 tokens, prompt bị mất thẻ `<|assistant|>`, làm ranh giới giữa câu hỏi của User và câu trả lời của Assistant bị dính liền, khiến mô hình học sai cấu trúc phân định vai trò.
- **Cách kiểm chứng độc lập:**
  - Chạy thử nghiệm hàm `_encode_pair` với một prompt dài 600 tokens và response 50 tokens với `max_seq_len=512`. Kiểm tra token cuối cùng của `prompt_ids` xem có phải là ID 4 (`<|assistant|>`) hay không.
- **Phương án khắc phục đề xuất:**
  - Xóa bỏ hoàn toàn khối code thừa từ dòng 153 đến 160 trong `src/alignment/preference_dataset.py`.

---

### SRC-RISK-01: LoRA Scaling & SFT Dataset quá tải làm $\Delta W$ chiếm 50-62% trọng số $W_0$, phá hủy Attention gốc

- **Mã định danh:** `SRC-RISK-01`
- **Phân loại:** **High-Risk Issue**
- **Mức độ:** **HIGH**
- **File & Vị trí:**
  - `notebooks/trained/dutai-sft-lora-dolly.ipynb` (Cell 6, 8, 10)
  - `checkpoints/LoRA & SFT/sft_lora.pt`
- **Bằng chứng cụ thể từ source code & Checkpoint:**
  - Cấu hình huấn luyện: Dataset Databricks Dolly-15k (13,818 train samples) thay vì 1,800 mẫu Alpaca như thiết kế.
  - LoRA rank $r=8$, $\alpha=16$ ($\text{scaling} = 2.0$), Learning Rate $= 1.5 \times 10^{-4}$, 2 epochs (864 steps).
  - Trích xuất trực tiếp Frobenius norm từ file `checkpoints/LoRA & SFT/sft_lora.pt`:
    - Layer 0 `q_proj`: $\|W_0\| = 13.55$, $\|\Delta W\| = 7.77$ $\implies$ thay đổi **57.38%**
    - Layer 1 `q_proj`: $\|W_0\| = 13.82$, $\|\Delta W\| = 8.60$ $\implies$ thay đổi **62.23%**
    - Layer 2 `q_proj`: $\|W_0\| = 13.49$, $\|\Delta W\| = 7.29$ $\implies$ thay đổi **54.02%**
    - Layer 3 `v_proj`: $\|W_0\| = 10.92$, $\|\Delta W\| = 5.34$ $\implies$ thay đổi **48.88%**
    - Layer 7 `q_proj`: $\|W_0\| = 15.07$, $\|\Delta W\| = 7.69$ $\implies$ thay đổi **51.03%**
- **Hành vi hiện tại:**
  - Độ dịch chuyển tham số của LoRA ($\Delta W$) có độ lớn xấp xỉ một nửa hoặc hơn một nửa ma trận trọng số gốc $W_0$.
- **Hành vi đúng kỳ vọng:**
  - Trong kỹ thuật PEFT/LoRA chuẩn (Hu et al., 2021), adapter chỉ đóng vai trò là một lượng hiệu chỉnh nhỏ (perturbation) trên không gian con nội tại:
    $$\frac{\|\Delta W\|_F}{\|W_0\|_F} \ll 1 \quad (\text{thông thường } \le 10\% - 15\%)$$
- **Nguyên nhân kỹ thuật:**
  - Huấn luyện trên 13,818 mẫu câu hỏi phức tạp thuộc miền kiến thức bách khoa Dolly-15k (vượt quá dung lượng 44.8M tham số của mô hình) với số bước cập nhật lớn và learning rate cao đã ép adapter LoRA phải gánh toàn bộ áp lực học tri thức mới, dẫn đến bùng nổ độ lớn trọng số LoRA.
- **Ảnh hưởng đến chất lượng mô hình:**
  - Không gian Attention đã học từ 500k truyện thiếu nhi trong giai đoạn Pretraining bị ma trận LoRA áp đảo hoàn toàn, làm mô hình mất khả năng duy trì mạch văn tự nhiên, dẫn đến hiện tượng lặp từ và suy thoái câu văn.
- **Cách kiểm chứng độc lập:**
  - Tính tỷ lệ norm trên script độc lập (đã thực thi thành công trong turn trước với output cụ thể).
- **Phương án khắc phục đề xuất:**
  - Đưa dataset SFT về đúng quy chuẩn trong `TASK_new.md`: 1,800 mẫu Alpaca-Cleaned (lọc phù hợp miền tri thức) + 200 mẫu TinyStories Replay.
  - Cân nhắc giảm scaling factor (ví dụ $r=8, \alpha=8 \implies \text{scaling}=1.0$) và kiểm soát tỷ lệ $\|\Delta W\| / \|W_0\| < 15\%$.

---

### SRC-RISK-02: Rò rỉ token dừng `<|eos|>` và không loại bỏ token dừng trước khi decode

- **Mã định danh:** `SRC-RISK-02`
- **Phân loại:** **High-Risk Issue**
- **Mức độ:** **MEDIUM**
- **File & Vị trí:**
  - `src/inference/engine.py` (Dòng 105-108)
  - `src/model/transformer.py` (Hàm `generate`, dòng 176-178, 193-195)
- **Bằng chứng cụ thể từ source code:**
  Trong `src/model/transformer.py`:
  ```python
  out_tokens = [idx, next_token]
  if eos_token_id is not None and (next_token == eos_token_id).all():
      return torch.cat(out_tokens, dim=1)  # Token EOS được gộp vào danh sách trả về!
  ```
  Trong `src/inference/engine.py`:
  ```python
  gen_tokens = out_tensor[0, prompt_len:].tolist()
  gen_text = self.tokenizer.decode(gen_tokens)  # Giải mã toàn bộ gen_tokens chứa cả token EOS!
  ```
- **Hành vi hiện tại:**
  - Chuỗi văn bản sau khi sinh trả về nguyên văn ký tự đặc biệt `<|eos|>` ở cuối câu:
    `"Prite the mouse's life is a long time ago... for a nap.<|eos|>"`
  - Để hiển thị đẹp, notebook phải tự định nghĩa một hàm regex làm sạch riêng bên ngoài.
- **Hành vi đúng kỳ vọng:**
  - Lớp `InferenceEngine` phải đóng gói hoàn chỉnh: Khi phát hiện `EOS_ID`, tự động dừng sinh và loại bỏ token này trước khi giải mã trả về văn bản sạch cho người dùng cuối.
- **Nguyên nhân kỹ thuật:**
  - Thiếu bước post-processing chuẩn hóa trong engine suy luận.
- **Ảnh hưởng đến chất lượng mô hình:**
  - Không làm hỏng xác suất của mô hình, nhưng gây rò rỉ token kỹ thuật ra giao diện người dùng và có thể làm sai lệch các pipeline đánh giá tự động (LLM-as-a-judge) nếu không được làm sạch đồng bộ.
- **Phương án khắc phục đề xuất:**
  - Cắt bỏ token `EOS_ID` tại vị trí xuất hiện đầu tiên trước khi gọi `tokenizer.decode()`.

---

## 3. ROOT CAUSE ANALYSIS: VÌ SAO CHẤT LƯỢNG MÔ HÌNH SUY GIẢM QUA TỪNG GIAI ĐOẠN?

Dưới đây là sơ đồ truy vết chính xác điểm khởi phát suy thoái chất lượng của mô hình:

```
[Giai đoạn 2: Pre-training]
  • Dataset: TinyStories 500k (Truyện thiếu nhi)
  • Vocab: Byte-Fallback BPE 8K (Học từ truyện thiếu nhi)
  • Trạng thái Base Model: Hoạt động rất tốt (Val Loss: 1.58, PPL: 4.85)
  • Năng lực: Kể chuyện mạch lạc, ngữ pháp hoàn chỉnh, kiểm soát từ vựng cơ bản xuất sắc.
       │
       ▼
[Giai đoạn 3: Supervised Fine-Tuning (SFT)] ──► 🔴 BẮT ĐẦU SUY THOÁI CHẤT LƯỢNG (PHÂN PHỐI LỆCH MIỀN)
  • Sai lệch 1: Nạp 14,545 mẫu Dolly-15k (Kiến thức bách khoa, câu hỏi phức tạp).
  • Sai lệch 2: Tokenizer BPE bị phân mảnh (fertility cao đối với thuật ngữ khoa học).
  • Sai lệch 3: Biến thiên trọng số LoRA bùng nổ (ΔW chiếm 50% - 62% ma trận Attention gốc W0).
  • Trạng thái SFT Model: Val Loss vọt lên 4.9370 (PPL: 139.36).
  • Hiện tượng: Mô hình mất Attention ổn định, lặp từ cục bộ ("special surprise for you..."), ngữ pháp rời rạc.
       │
       ▼
[Giai đoạn 4: Direct Preference Optimization (DPO)] ──► 🔴 SẬP TOÀN DIỆN (COLLAPSE VỀ EOS)
  • Sai lệch 1: Reference Model ngầm là Base Model (do tắt LoRA), không phải SFT Model.
  • Sai lệch 2: Length Normalization tạo Degenerate Shortcut (trung bình log-prob của 1 token EOS cao hơn chuỗi 50 token).
  • Sai lệch 3: Base Model gán log P(EOS) cực thấp, tạo ra khoảng cách implicit reward nhân tạo cực lớn cho token EOS.
  • Trạng thái DPO Model: Policy Model tối ưu bằng cách sinh ngay token <|eos|> tại t=1.
  • Hiện tượng: Phản hồi rỗng 100%, mô hình không sinh bất kỳ chữ nào.
```

---

## 4. KẾ HOẠCH KHẮC PHỤC SOURCE CODE THEO THỨ TỰ ƯU TIÊN

Toàn bộ các thay đổi dưới đây tuân thủ nguyên tắc: **Sửa đổi tối thiểu, chính xác, không thay đổi các logic đang chạy đúng**.

### ƯU TIÊN 1 (CRITICAL - Sửa DPO Architecture & DPO Loss)
1. **Sửa `src/alignment/dpo_loss.py`:**
   - Đặt mặc định `average_log_prob = False` trong hàm `get_batch_logps`.
2. **Sửa quy trình nạp Reference Model cho DPO (`scripts/train_dpo.py` & notebook DPO):**
   - Nạp Base Model + SFT LoRA.
   - Thực thi `LoRAManager.merge_and_unload(model)` để cố định trọng số thành $W_{\text{SFT}}$ độc lập.
   - Tiêm adapter LoRA mới dành riêng cho DPO (`r=8, alpha=16`, khởi tạo $B=0$).
   - Khi đó, cơ chế tắt/bật LoRA sẽ đảm bảo:
     - Tắt LoRA: Trả về chính xác $W_{\text{SFT}}$ đóng băng (Reference Model chuẩn).
     - Bật LoRA: Trả về Policy Model được vi chỉnh từ SFT.
   - Tắt cờ `--length_norm` (hoặc `LENGTH_NORM = False`).

### ƯU TIÊN 2 (HIGH - Khôi phục chuẩn SFT LIMA & Bảo toàn Attention)
1. **Sửa tập dữ liệu và tham số SFT (`scripts/train_sft.py` & notebook SFT):**
   - Đưa tập dữ liệu về đúng thiết kế `TASK_new.md`: 1,800 mẫu Alpaca-Cleaned (lọc phù hợp với năng lực mô hình 44.8M) + 200 mẫu TinyStories Replay Buffer.
   - Điều chỉnh LoRA scaling hoặc learning rate để giữ $\|\Delta W\|_F / \|W_0\|_F < 15\%$, bảo vệ không gian Attention gốc của Base Model.

### ƯU TIÊN 3 (MEDIUM - Sửa Truncation Collator & Clean Output)
1. **Sửa `src/alignment/preference_dataset.py`:**
   - Xóa bỏ khối code duplicate (dòng 153-160) trong `DPODataCollator._encode_pair`, bảo đảm prompt luôn được cắt đúng từ đầu và giữ nguyên thẻ `<|assistant|>`.
2. **Sửa `src/inference/engine.py`:**
   - Ngắt chuỗi token tại `EOS_ID` đầu tiên và loại bỏ thẻ kỹ thuật trước khi trả về chuỗi văn bản cho người dùng.

---

## 5. KẾT LUẬN & TRẠNG THÁI CHỜ PHÊ DUYỆT

Báo cáo Root Cause Analysis và Source Code Audit đã được xuất ra file markdown:
👉 [docs/SOURCE_CODE_AUDIT_REPORT.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/SOURCE_CODE_AUDIT_REPORT.md)

Hệ thống đang dừng hoàn toàn và tuân thủ nghiêm ngặt quy chế: **Không tự ý sửa bất kỳ file mã nguồn hay notebook nào**.

Khi bạn đã xem xét và đồng ý với các kết luận và kế hoạch sửa lỗi trên, xin vui lòng gửi phản hồi: **"đồng ý thực hiện"** để bắt đầu triển khai các bước tiếp theo.
