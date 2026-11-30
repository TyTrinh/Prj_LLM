# BÁO CÁO THIẾT KẾ VÀ ĐỀ XUẤT: DATASET EXPLORATION & PIPELINE INSPECTION

> **Dự án:** Xây dựng Large Language Model from Scratch (DUT-AI)  
> **Giai đoạn:** Bổ sung các Cell Khám phá Dữ liệu & Thanh tra Đường ống (Giai đoạn 3: SFT-LoRA & Giai đoạn 4: DPO-LoRA)  
> **Quy chế tuân thủ:**
> - Tuyệt đối không chỉnh sửa `notebooks/trained/` dưới mọi hình thức.
> - Kế hoạch chỉ áp dụng cho notebook làm việc mới.
> - **Chế độ Read-Only hoàn toàn:** Các cell khám phá không làm thay đổi dataset, không làm biến đổi model/optimizer/scheduler, không nạp lại dữ liệu trùng lặp.
> - Dừng lại và chờ phê duyệt với câu lệnh: **"đồng ý thực hiện"** trước khi can thiệp vào bất kỳ file nào.

---

## 1. ĐỐI CHIẾU DANH SÁCH RÀNG BUỘC TỪ `docs/agent_mistake.md`

Trước khi lên phương án bổ sung cell, toàn bộ các bài học trong `docs/agent_mistake.md` đã được đối chiếu để ngăn ngừa tái diễn:

1. **Mistake 01 & 08 (Lệch đường dẫn trên Kaggle):**
   - *Ràng buộc:* Không hardcode `'checkpoints'` hay dùng đường dẫn tương đối dễ bị trôi theo `%cd`.
   - *Áp dụng vào cell mới:* Sử dụng `REPO_ROOT` chuẩn và cơ chế quét `possible_tok_dirs`, `possible_base_models` đã có trong runtime.
2. **Mistake 02 (Kiểu dữ liệu ByteTensor cho RNG State):**
   - *Ràng buộc:* Không can thiệp vào generator/RNG state của training pipeline khi lấy mẫu khám phá.
   - *Áp dụng vào cell mới:* Mọi thao tác thống kê, vẽ biểu đồ chỉ trích xuất thuộc tính (`len`, `keys`, `shape`, `tolist()`), không gọi `random.seed()` hay `torch.manual_seed()` làm lệch nhịp shuffle của DataLoader.
3. **Mistake 04 (Lệch nhịp tính loss gradient accumulation):**
   - *Ràng buộc:* Cell khám phá không được gọi `.backward()`, `.step()` hay `scaler.scale()`.
4. **Mistake 06 (Mâu thuẫn context window và block size):**
   - *Ràng buộc:* Tôn trọng `block_size=2048` của kiến trúc và `max_seq_len` (512 hoặc 1024) của slice huấn luyện.
5. **Mistake 09 (Declare Before Use / NameError do thứ tự cell):**
   - *Ràng buộc:* Không đặt cell khám phá lên trước cell khởi tạo đối tượng. Cell khám phá nhóm A, B, C, D, E phải nằm tuần tự ngay sau khi đối tượng tương ứng (`dataset`, `tokenizer`, `collator`, `dataloader`, `model`) được sinh ra trong notebook.
6. **Mistake 13 (Thuộc tính Tokenizer):**
   - *Ràng buộc:* Dùng đúng `@property` `tokenizer.eos_token_id`, `tokenizer.pad_token_id` hoặc `EOS_ID` từ `src.tokenizer.special_tokens`, không giả định thuộc tính HuggingFace tùy tiện.

---

## 2. KIẾN TRÚC THIẾT KẾ: TÁCH BẠCH 2 LUỒNG TRONG NOTEBOOK MỚI

Nhằm đáp ứng Tiêu chuẩn nghiệm thu (Mục 7), notebook mới sẽ được tổ chức thành 2 luồng rõ ràng:

```
[Khởi tạo môi trường, Repo, W&B]
       │
[Nạp Tokenizer & Trọng số Model]
       │
[Chuẩn bị Dữ liệu: Dataset, Collator, DataLoader]
       │
       ├──────────────────────────────────────────┐
       │ LUỒNG KHÁM PHÁ (Read-Only)                │ LUỒNG HUẤN LUYỆN CHÍNH (Train)
       │ • Nhóm A: Khám phá dữ liệu thô            │ (Đóng băng/Mở khóa tham số)
       │ • Nhóm B: Thanh tra Preprocessing         │ (Vòng lặp Training SFT/DPO)
       │ • Nhóm C: Thanh tra Tokenization          │ (Validation & Lưu Checkpoint)
       │ • Nhóm D: Thanh tra Masking & Labels      │ (Suy luận đối chứng & Profiling)
       │ • Nhóm E: Thanh tra Collation Tensor      │
       │ • Nhóm F: Thanh tra Replay / Margin       │
       │ (Chạy độc lập để kiểm chứng dữ liệu,      │
       │  hoàn toàn không sửa đổi runtime state)   │
```

---

## 3. THIẾT KẾ CHI TIẾT CÁC CELL KHÁM PHÁ CHO NOTEBOOK SFT-LoRA

### Nhóm A – Khám phá dữ liệu thô (Raw Dataset Exploration)
- **Vị trí chèn:** Ngay sau Cell tải dữ liệu thô (sau Cell 8 hiện tại, trước khi split train/val).
- **Mục tiêu:**
  - Thống kê trực tiếp trên đối tượng `raw_samples` được nạp vào RAM.
  - Đo lường số lượng mẫu, danh sách trường (`instruction`, `input`, `output` hoặc `category`).
  - Đếm số lượng mẫu bị thiếu trường, `None`, hoặc chuỗi rỗng `""`.
  - Kiểm tra tỷ lệ trùng lặp nội dung (Exact duplicates & Prompt duplicates).
  - Thống kê phân bố độ dài ký tự và độ dài từ (min, max, mean, median, 95th percentile).
  - Trích xuất 3 mẫu ngẫu nhiên mang tính đại diện (ngắn, trung bình, dài) thay vì chỉ lấy mẫu đầu tiên.
- **Cam kết Read-Only:** Chỉ đọc dữ liệu dạng dictionary, không thêm/xóa/sửa phần tử trong list.

### Nhóm B – Kiểm tra Preprocessing và Filtering (Data Transformation Inspection)
- **Vị trí chèn:** Sau hàm format prompt (`format_alpaca_prompt`, `format_sft_text`) và sau khi tạo `sft_dataset`.
- **Mục tiêu:**
  - Lập bảng đối chiếu số lượng: Số mẫu ban đầu $\to$ Số mẫu bị loại (lý do: prompt rỗng, response rỗng, v.v.) $\to$ Số mẫu còn lại.
  - Hiển thị văn bản hội thoại thực tế được định dạng theo Chat Template:
    `"<|user|>{prompt}<|assistant|>{response}<|eos|>"`
  - Xác minh 100% không có hiện tượng đảo vị trí giữa prompt và response, không mất token vai trò.
  - Cung cấp hàm truy ngược index: Từ 1 mẫu trong `sft_dataset[idx]`, hiển thị lại đúng mẫu thô ban đầu để đối chiếu tính toàn vẹn.

### Nhóm C – Kiểm tra Tokenization & Truncation
- **Vị trí chèn:** Sau khi khởi tạo `tokenizer` và trước DataLoader.
- **Mục tiêu:**
  - Kiểm tra `vocab_size` và Special Token IDs (`<|pad|>: 0`, `<|bos|>: 1`, `<|eos|>: 2`, `<|user|>: 3`, `<|assistant|>: 4`).
  - Kiểm tra Round-trip `decode(encode(text)) == text` trên các mẫu văn bản đa dạng (tiếng Anh, dấu câu, số, code).
  - Đo phân bố độ dài token của `prompt`, `response` và toàn bộ chuỗi trên 100% tập dữ liệu.
  - Vẽ biểu đồ Histogram phân phối độ dài token (đánh dấu ngưỡng `max_seq_len`).
  - Tính toán chính xác **Tỷ lệ % mẫu bị vượt quá `max_seq_len`**.
  - Kiểm tra cơ chế Safe Truncation: Xác minh token `<|eos|>` luôn tồn tại ở cuối chuỗi ngay cả khi bị cắt cụt.

### Nhóm D – Kiểm tra Label & Target Loss Masking
- **Vị trí chèn:** Sau khi khởi tạo `SFTDataCollator`.
- **Mục tiêu:**
  - Chạy thử nghiệm collation trên 2 mẫu cụ thể (1 mẫu ngắn, 1 mẫu dài).
  - In ma trận song song 3 cột: `[Token Index] | [Decoded Token] | [Input ID] | [Label ID]`.
  - **Kiểm chứng trực quan:**
    - Toàn bộ vùng `<|user|>{prompt}<|assistant|>` phải có `Label == -100`.
    - Toàn bộ vùng `{response}` phải có `Label == Input ID`.
    - Token dừng `<|eos|>` ở cuối response phải có `Label == 2` (Bắt buộc được giám sát).
    - Các token đệm `<|pad|>` phải có `Label == -100`.
  - Đếm số lượng target tokens hợp lệ, bảo đảm không có mẫu nào có 0 target token.

### Nhóm E – Kiểm tra dữ liệu sau Collation (Tensor Inspection)
- **Vị trí chèn:** Lấy một batch từ `train_sft_loader`.
- **Mục tiêu:**
  - Kiểm tra thuộc tính của batch: `input_ids.shape`, `labels.shape`, `attention_mask.shape`, `dtype`, `device`.
  - Kiểm tra Dynamic Padding: Chiều dài batch thực tế phải bằng độ dài lớn nhất của mẫu trong batch đó (nhỏ hơn hoặc bằng `max_seq_len`).
  - Đối chiếu ngược lại: Lấy `input_ids[0]` giải mã bằng `tokenizer.decode()` và so sánh từng từ với chuỗi gốc trong dataset để đảm bảo không bị xáo trộn vị trí giữa các phần tử trong batch.
  - Tính toán số token thực tế sẽ tính loss: `(labels != -100).sum()`.
  - Khẳng định tensor đưa vào `model.forward(input_ids)` khớp 100% về shape và dtype với tensor đầu ra của Collator.

### Nhóm F – Kiểm tra Replay Buffer (TinyStories Replay Inspection)
- **Vị trí chèn:** Sau khi nạp `replay_train_dataset` và `replay_train_loader`.
- **Mục tiêu:**
  - Thống kê số lượng mẫu Replay (ví dụ: 200 mẫu, chiếm đúng 10% tập train).
  - Xác nhận phân vùng Replay: Lấy đúng từ dải `[200,000 - 475,000]` của tập Pretraining Train (không chạm vào Validation).
  - Kiểm tra tính chất Causal LM của Replay: Toàn bộ token văn bản phải có `Label == Input ID` (không bị mask -100 ở phần đầu như SFT).
  - Kiểm tra tỷ lệ đóng góp loss trong vòng lặp:
    $$\mathcal{L} = (1 - \lambda) \mathcal{L}_{\text{SFT}} + \lambda \mathcal{L}_{\text{Replay}} \quad (\text{với } \lambda = 0.10)$$

---

## 4. THIẾT KẾ CHI TIẾT CÁC CELL KHÁM PHÁ CHO NOTEBOOK DPO-LoRA

### Nhóm A – Khám phá Preference Dataset (Anthropic HH-RLHF)
- **Vị trí chèn:** Ngay sau khi nạp `hf_dataset = load_dataset("Anthropic/hh-rlhf")`.
- **Mục tiêu:**
  - Thống kê tổng số lượng cặp preference (split train/val).
  - Đo đạc tỷ lệ mẫu hợp lệ (cả `chosen` và `rejected` đều có nội dung).
  - Phát hiện các mẫu rỗng, mẫu chỉ có prompt mà không có câu trả lời, hoặc `chosen == rejected`.
  - Thống kê độ dài ký tự/từ của `prompt`, `chosen` và `rejected`.
  - Tính toán độ chênh lệch độ dài: $\Delta L = \text{len}(\text{chosen}) - \text{len}(\text{rejected})$ để phát hiện thiên vị độ dài tự nhiên của dataset.
  - Hiển thị 2 ví dụ thực tế đại diện cho cặp ưa thích và cặp bị từ chối.

### Nhóm B – Kiểm tra Conversation Parsing
- **Vị trí chèn:** Sau hàm `parse_hh_rlhf_conversation`.
- **Mục tiêu:**
  - Kiểm tra tính toàn vẹn của việc bóc tách lịch sử hội thoại nhiều lượt (`\n\nHuman:` và `\n\nAssistant:`).
  - **Kiểm tra then chốt:** Xác minh `prompt_chosen == prompt_rejected` trên 100% các mẫu đã parse (bảo đảm cả hai câu trả lời đều trả lời cho cùng một ngữ cảnh câu hỏi).
  - Kiểm tra ranh giới thẻ vai trò: Prompt sau parse phải bắt đầu bằng `<|user|>` và kết thúc chuẩn bị cho `<|assistant|>`.
  - Phát hiện các trường hợp parse lỗi (ví dụ: chuỗi không có thẻ `Human:` hoặc không có thẻ `Assistant:`).

### Nhóm C – Kiểm tra Tokenization và Truncation
- **Vị trí chèn:** Sau khi khởi tạo `DPODataCollator`.
- **Mục tiêu:**
  - Tokenize độc lập 3 thành phần: `prompt`, `chosen`, `rejected`.
  - Kiểm tra xem sau khi ghép `<|user|>{prompt}<|assistant|>` và `{response}<|eos|>`, độ dài tổng thể có vượt `max_seq_len` (512) không.
  - Kiểm tra logic cắt cụt: Nếu phải cắt, prompt của cả nhánh chosen và rejected phải được cắt **đồng nhất** (cùng giữ lại ngữ cảnh như nhau).
  - Xác minh cả hai nhánh đều giữ nguyên token `<|eos|>` ở cuối cùng sau khi cắt cụt.

### Nhóm D – Kiểm tra DPO Batch & Response Mask Tensor
- **Vị trí chèn:** Lấy một batch từ `train_loader` của DPO.
- **Mục tiêu:**
  - In thuộc tính tensor: `chosen_input_ids.shape`, `rejected_input_ids.shape`, `chosen_response_mask.shape`, `rejected_response_mask.shape`.
  - **Kiểm chứng Causal Masking:**
    - Causal LM shift: `shift_logits = logits[:, :-1]` dự đoán `shift_labels = input_ids[:, 1:]`.
    - Kiểm tra `shift_mask = response_mask[:, 1:]`: Xác nhận chính xác vị trí token đầu tiên của response có mask $= 1$, và toàn bộ prompt phía trước có mask $= 0$.
  - In bảng ánh xạ trực quan: So sánh song song giữa chuỗi đã decode và các vị trí mang mask $= 1$.

### Nhóm E – Kiểm tra Log-probability & Trạng thái Reference / Policy
- **Vị trí chèn:** Sau khi nạp model và adapter SFT LoRA, trước khi chạy vòng lặp huấn luyện DPO.
- **Mục tiêu (Hoàn toàn `torch.no_grad()`, không optimizer):**
  - Thực thi forward một batch qua Policy và Reference.
  - **Kiểm chứng AUDIT-01:** Xác minh Reference Model thực sự mang trọng số SFT ($W_{\text{SFT}}$) chứ không bị tụt về Base Model.
  - **Kiểm chứng AUDIT-02:** Đo đạc đồng thời 2 giá trị log-probability:
    1. Chuẩn không chia độ dài: $\sum \log P(y_t)$
    2. Chia độ dài (Length Norm): $\frac{1}{|y|} \sum \log P(y_t)$
    Xác nhận trên batch thực tế xem liệu câu trả lời ngắn có bị thổi phồng reward bất thường khi bật Length Normalization hay không.
  - Đo Implicit Reward ban đầu: Khi khởi tạo DPO LoRA ($B=0$), Policy Model trùng với Reference Model $\implies$ Margin $(r_w - r_l)$ tại step 0 phải xấp xỉ **0.0000**. Đây là sanity check quan trọng nhất để chứng minh pipeline DPO khởi đầu chuẩn xác.

---

## 5. BẢNG ĐỐI CHIẾU XUYÊN SUỐT DATA PIPELINE (END-TO-END FLOW CHECK)

Tại cuối mỗi luồng khám phá, một hàm tổng hợp sẽ xuất bảng Markdown thống kê toàn diện:

| Giai đoạn đường ống | Số lượng mẫu | Số mẫu loại | Lý do loại chính | Độ dài Token (Min / Mean / Max) | Trạng thái bảo tồn EOS |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **1. Raw Dataset** | $N_0$ | 0 | - | - | - |
| **2. Cleaned / Filtered** | $N_1$ | $N_0 - N_1$ | Null, empty, missing fields | - | - |
| **3. Preprocessed (Chat Template)** | $N_2$ | $N_1 - N_2$ | Template parsing failure | - | Gắn `<|eos|>` |
| **4. Tokenized** | $N_2$ | 0 | - | $L_{\min} / L_{\text{avg}} / L_{\max}$ | Token ID = 2 |
| **5. Truncated ($L \le L_{\max}$)** | $N_2$ | 0 | Cắt bớt prompt/response quá dài | $\le L_{\text{slice}}$ | **Ghim chắc EOS** |
| **6. Collated Batch** | $\lceil N_2 / B \rceil$ batches | 0 | Dynamic padding | Shape: $[B, T_{\text{dynamic}}]$ | Padding mask = 0 / Label = -100 |

---

## 6. DANH SÁCH FILE VÀ HÀNH ĐỘNG DỰ KIẾN (CHỜ PHÊ DUYỆT)

1. **Tạo notebook làm việc mới:**
   - Sao chép `notebooks/LLM_02_train_sft_lora.ipynb` $\longrightarrow$ `notebooks/LLM_02_train_sft_lora_inspected.ipynb` (hoặc cập nhật file working hiện hành).
   - Sao chép `notebooks/LLM_03_train_dpo.ipynb` $\longrightarrow$ `notebooks/LLM_03_train_dpo_inspected.ipynb` (hoặc cập nhật file working hiện hành).
   - *(Tuyệt đối không chạm vào bất kỳ file nào trong `notebooks/trained/`)*.
2. **Sửa đổi logic cốt lõi đã được phê duyệt từ Báo cáo Audit trước:**
   - Khắc phục **AUDIT-01 & AUDIT-02** trong DPO (chuẩn hóa Reference Model và tắt cờ degenerate Length Normalization).
   - Khắc phục **AUDIT-03 & AUDIT-04** trong SFT (chuẩn hóa tập dữ liệu và cân chỉnh LoRA scaling).
   - Khắc phục **AUDIT-05 & AUDIT-06** trong Collator và Inference Engine.
3. **Chèn các cell khám phá Nhóm A $\to$ F (SFT) và Nhóm A $\to$ E (DPO)** theo đúng thiết kế chi tiết ở Mục 3 và 4.

---

## 7. TRẠNG THÁI DỪNG & CHỜ PHÊ DUYỆT

Toàn bộ bản thiết kế, quy tắc an toàn và vị trí đặt các cell khám phá đã được hoàn thiện và lưu trữ tại:
👉 [docs/EXPLORATION_AND_INSPECTION_DESIGN.md](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/EXPLORATION_AND_INSPECTION_DESIGN.md)

Hệ thống đang dừng hoàn toàn và chờ bạn xem xét. Tôi sẽ chỉ tiến hành triển khai khi nhận được câu lệnh xác nhận: **"đồng ý thực hiện"**.
