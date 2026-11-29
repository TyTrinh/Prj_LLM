# TÀI LIỆU KỸ THUẬT: PIPELINE DỮ LIỆU SFT & TARGET LOSS MASKING

> **Giai đoạn:** Giai đoạn 3 — Lập trình LoRA từ số 0 & Huấn luyện SFT  
> **Module liên quan:** `src.alignment`, `src.tokenizer`  
> **Source Files:**
> - [`src/alignment/sft_dataset.py`](../../src/alignment/sft_dataset.py)
> - [`src/alignment/__init__.py`](../../src/alignment/__init__.py)
> - [`src/tokenizer/bpe.py`](../../src/tokenizer/bpe.py)
> - [`src/tokenizer/special_tokens.py`](../../src/tokenizer/special_tokens.py)  
> **Test File:** [`tests/test_sft_dataset.py`](../../tests/test_sft_dataset.py)  
> **Tài liệu lý thuyết tham chiếu:**
> - Taori et al. (2023) *"Stanford Alpaca: An Instruction-following LLaMA model"*
> - Zhou et al. (2023) *"LIMA: Less Is More for Alignment"* (Meta AI & CMU)

---

## 1. Tổng quan & Bản chất Kỹ thuật

### 1.1. Từ Base Model sang Instruction-Following Model
Base Model sau quá trình Pre-training là một bộ ước lượng xác suất phân phối văn bản $P(x_t \mid x_{<t})$. Nó có xu hướng sinh tiếp văn bản tương đồng với dữ liệu web thay vì trả lời câu hỏi của người dùng (ví dụ: khi gặp prompt hỏi "Thủ đô của Việt Nam là gì?", Base Model có thể sinh tiếp "Thủ đô của Pháp là gì? Thủ đô của Nhật Bản là gì?...").

Giai đoạn **Supervised Fine-Tuning (SFT)** chuyển hóa mô hình thành một trợ lý đàm thoại có cấu trúc bằng cách:
1. Đưa dữ liệu về dạng hội thoại có phân định vai trò rõ ràng qua các Special Tokens.
2. Áp dụng kỹ thuật **Target Loss Masking** để chỉ cập nhật trọng số trên phần phản hồi của Assistant, không ép mô hình học thuộc lòng câu hỏi của User.

---

## 2. Kiến Trúc Chat Template & Quyết Định Thiết Kế

### 2.1. Quyết Định Kiến Trúc Chốt: Giữ 2 Role, Không Thêm Token Mới

**Quyết định:** Dự án sử dụng đúng 2 role token hiện có, không bổ sung `<|system|>`, không thay đổi Tokenizer hay trọng số Base Model.

**Lý do kỹ thuật:**
- Tokenizer đã huấn luyện xong với Vocab 8K và `base_model.pt` đã pretrain với embedding `[8192, 512]`. Thêm bất kỳ Special Token mới nào sẽ làm lệch toàn bộ ID mapping và vô hiệu hóa checkpoint đã có.
- Các chữ cái tiếng Anh thông thường (`System`, `:`, `You`, `are`) đã nằm sẵn trong 8192 tokens, không cần token chuyên biệt cho System Prompt.
- Kiến trúc 2-role tương đương với LLaMA-2 Chat Template về mặt chức năng (Attention Mechanism học vai trò qua vị trí token, không nhất thiết qua token riêng biệt).

**Hành vi 3H và Guardrails:** Được rèn luyện gián tiếp qua phân phối dữ liệu (Alpaca-Cleaned cho SFT, HH-RLHF cho DPO) chứ không phụ thuộc bắt buộc vào System token riêng.

---

### 2.2. Cấu Trúc Chat Template

Dự án sử dụng các Special Tokens có ID cố định trong `src/tokenizer/special_tokens.py`:

| Token | ID | Vai trò |
| :---: | :---: | :--- |
| `<\|pad\|>` | 0 | Đệm độ dài (Padding) |
| `<\|bos\|>` | 1 | Bắt đầu chuỗi |
| `<\|eos\|>` | 2 | **End-of-Turn + End-of-Sequence** (kép) |
| `<\|user\|>` | 3 | Mở đầu lượt hỏi của User |
| `<\|assistant\|>` | 4 | Mở đầu lượt phản hồi của Assistant |

**Template cho 1 lượt (SFT Alpaca):**
```text
<|user|>{prompt}<|assistant|>{response}<|eos|>
```

**Template cho nhiều lượt (Multi-turn, DPO HH-RLHF):**
```text
<|user|>{user_turn_1}<|assistant|>{assistant_turn_1}<|eos|><|user|>{user_turn_2}<|assistant|>{assistant_turn_2}<|eos|>
```

> [!IMPORTANT]
> Không cần thêm token phân cách mới giữa các lượt. Thẻ `<|user|>` tự nhiên đóng vai trò ranh giới bắt đầu lượt mới. Mỗi `<|eos|>` kết thúc lượt của Assistant.

**Ngữ nghĩa của `<|eos|>` (quan trọng):**
- Trong SFT đơn lượt: vừa là End-of-Turn vừa là End-of-Sequence.
- Trong hội thoại nhiều lượt: `<|eos|>` sau mỗi lượt Assistant là End-of-Turn (nhường lượt cho User tiếp theo).
- **Quy tắc inference:** Khi sinh văn bản, mô hình dừng lại ngay khi sinh ra `<|eos|>` đầu tiên.

### 2.3. So Sánh với ChatML Tiêu Chuẩn (OpenAI/Qwen)

| Tiêu chí | ChatML (`<\|im_start\|>`, `<\|im_end\|>`) | Dự án hiện tại (Role-Token) |
| :--- | :--- | :--- |
| Thẻ mở vai trò | Cặp: `<\|im_start\|>` + tên vai trò thường | 1 Special Token: `<\|user\|>`, `<\|assistant\|>` |
| Thẻ đóng lượt | `<\|im_end\|>` (End-of-Turn riêng biệt) | `<\|eos\|>` (End-of-Turn kép) |
| Token/lượt | 3–4 tokens cho metadata | 2 tokens cho metadata |
| Hỗ trợ System Role | Có (bằng tên vai trò thường sau `<\|im_start\|>`) | Không có role riêng; System tích hợp trong dữ liệu |
| Tương thích Base Model | Cần train lại Tokenizer + Model | **Giữ nguyên 100%** |
| Phù hợp bài toán | Hệ thống production lớn | **Học thuật/nghiên cứu với tài nguyên hạn chế** |

> [!NOTE]
> Về mặt cơ chế Causal Masking và phân tách lượt đàm thoại, cả hai kiến trúc hoạt động tương đương: đều cung cấp anchor token cho Attention Heads phân biệt vai trò và đều có Stop Token để mô hình học điểm dừng.

### 2.4. Chuẩn Hóa Dữ Liệu Theo Nguồn

**Alpaca-Cleaned (SFT):** 3 trường `instruction`, `input`, `output` → 1 lượt duy nhất:
```python
prompt = f"{instruction}\n\n{input}" if input else instruction
text = f"<|user|>{prompt}<|assistant|>{output}<|eos|>"
```

**Anthropic HH-RLHF (DPO):** Nhiều lượt hội thoại, `Human` → `<|user|>`, `Assistant` → `<|assistant|>`:
```text
<|user|>{human_1}<|assistant|>{assistant_1}<|eos|><|user|>{human_2}<|assistant|>{chosen|rejected}<|eos|>
```

### 2.5. Đồng Bộ Hóa Tokenizer (`apply_chat_template`)

Lớp `BytePairTokenizer` tại [`src/tokenizer/bpe.py`](../../src/tokenizer/bpe.py) được bổ sung phương thức:

```python
def apply_chat_template(
    self,
    messages: List[Dict[str, str]],
    tokenize: bool = False,
    add_generation_prompt: bool = False,
) -> Union[str, List[int]]:
```
- Khi huấn luyện SFT: Ghép đầy đủ chuỗi hội thoại.
- Khi triển khai suy luận (Inference): Đặt cờ `add_generation_prompt=True` để tự động chèn thêm `<|assistant|>` ở cuối chuỗi làm mồi cho mô hình bắt đầu sinh phản hồi.

---

## 3. Cơ Chế Target Loss Masking

### 3.1. Cơ sở Toán học
Chuỗi huấn luyện gồm 2 phân vùng:
$$\mathbf{X} = [\underbrace{x_1, \dots, x_P}_{\text{Prompt (User + Assistant Header)}}, \underbrace{x_{P+1}, \dots, x_T}_{\text{Completion (Response + EOS)}}]$$

Nếu tính Cross-Entropy trên toàn chuỗi, mô hình sẽ lãng phí biên độ gradient vào việc ghi nhớ các biến thể ngẫu nhiên của câu hỏi (User Prompt), dẫn đến hiện tượng suy thoái hành vi (học vẹt, tự hỏi tự trả lời).

Hàm mất mát SFT chuẩn chỉ tính trên tập token phản hồi $T_{\text{assistant}}$:
$$\mathcal{L}_{\text{SFT}} = - \frac{1}{|T_{\text{assistant}}|} \sum_{t \in T_{\text{assistant}}} \log P(x_t \mid x_{<t})$$

### 3.2. Cơ chế Triệt tiêu Gradient của PyTorch (`ignore_index = -100`)
Trong `torch.nn.CrossEntropyLoss(ignore_index=-100)`:
1. **Forward Pass:** Vị trí có nhãn `-100` bị loại trừ khỏi phép cộng loss và mẫu số chuẩn hóa: $\ell_t = 0$.
2. **Backward Pass:** Đạo hàm riêng tại vị trí mang nhãn `-100` bằng `0.0` tuyệt đối:
   $$\frac{\partial \mathcal{L}_{\text{SFT}}}{\partial z_{t, i}} = 0.0, \quad \forall i \in \{1, \dots, V\}$$

### 3.3. Bảng Phân Bổ Tensor Nhãn Huấn Luyện

| Vị trí | Token Chuỗi | Phân Vùng | `input_ids` | `labels` | Trạng thái Gradient |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `<|user|>` | Special Token mở đầu | `3` | **-100** | $0.0$ (Triệt tiêu) |
| $1 \dots P-2$ | `{prompt}` | Nội dung câu hỏi | Token IDs | **-100** | $0.0$ (Triệt tiêu) |
| $P-1$ | `<|assistant|>` | Header chuyển giao vai trò | `4` | **-100** | $0.0$ (Triệt tiêu) |
| $P \dots T-2$ | `{response}` | **Phản hồi của Assistant** | Token IDs | **Token IDs** | $P - 1$ (Kích hoạt học) |
| $T-1$ | `<|eos|>` | **Stop Token bắt buộc** | `2` | **2** | $P - 1$ (Kích hoạt học) |
| $T \dots \text{max\_seq\_len}$ | `<|pad|>` | Đệm cố định độ dài | `0` | **-100** | $0.0$ (Triệt tiêu) |

> [!CAUTION]
> Token `<|eos|>` của Assistant **BẮT BUỘC PHẢI TÍNH LOSS** (giữ nguyên token ID thay vì gán -100). Nếu mask luôn token này, mô hình sẽ không bao giờ học được cách kết thúc câu trả lời và sẽ sinh chữ lan man không điểm dừng khi đưa vào thực tế!

---

## 4. Chi Tiết Cài Đặt Trong Source Code

### 4.1. Lớp `AlpacaSFTDataset` (`src/alignment/sft_dataset.py`)
- Kế thừa `torch.utils.data.Dataset`.
- Nhận danh sách raw JSON hoặc file path, chuẩn hóa trường dữ liệu thành `{"prompt": ..., "response": ...}`.
- Hỗ trợ tham số `max_samples` để lấy tập con nhỏ (ví dụ 1.000–5.000 mẫu theo triết lý LIMA nhằm tăng tốc và tránh Catastrophic Forgetting).

### 4.2. Lớp `SFTDataCollator` (`src/alignment/sft_dataset.py`)
- Nhận một mini-batch mẫu dictionary `{"prompt", "response"}`.
- Mã hóa `prompt_str = f"<|user|>{prompt}<|assistant|>"` để lấy chính xác độ dài `prompt_len`.
- Mã hóa `response_str = f"{response}<|eos|>"`.
- **Cơ chế Safe Truncation (Bảo tồn Token Dừng & Tránh NaN Loss):**
  - Đảm bảo dành tối thiểu `min_response_tokens` cho câu trả lời. Nếu prompt quá dài (`prompt_len > max_seq_len - min_response_tokens`), phần đầu của prompt sẽ được cắt bớt an toàn, bảo vệ prefix `<|user|>` và suffix `<|assistant|>`.
  - Khi tổng chuỗi vượt quá `max_seq_len`, phần thân `response` được cắt ngắn nhưng **LUÔN GHIM token cuối cùng là `<|eos|>`**. Nhờ đó, mô hình luôn học được điểm kết thúc câu trả lời và không bao giờ gặp tình trạng toàn bộ labels mang giá trị `-100` (loại bỏ triệt để lỗi chia cho 0 hoặc NaN loss).
- Gán nhãn:
  ```python
  labels = [self.ignore_index] * prompt_len + response_ids
  ```
- Tự động chèn padding `<|pad|>` cho `input_ids` và `-100` cho `labels`.

### 4.3. Cơ chế Shift Logits & Labels trong Causal LM (`compute_sft_loss`)
Trong bài toán Causal Language Modeling, logits tại bước thời gian $t$ mang nhiệm vụ dự đoán token tiếp theo tại $t+1$:
```python
shift_logits = logits[..., :-1, :].contiguous()
shift_labels = labels[..., 1:].contiguous()

loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
loss = loss_fn(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
```
- Nếu không thực hiện shift mà truyền trực tiếp vào CrossEntropyLoss, mô hình sẽ bị lệch 1 nhịp thời gian (ép học đoán từ hiện tại thay vì từ tiếp theo).
- Hàm `compute_sft_loss` được tích hợp vào `src/alignment/sft_dataset.py` và script huấn luyện `scripts/train_sft.py`.

---

## 5. Tham Số SFT Đã Chốt & 3 Kỹ Thuật Chống Catastrophic Forgetting

### 5.1. Bảng Tham Số Huấn Luyện SFT

| Tham số | Giá trị | Lý do kỹ thuật |
| :--- | :---: | :--- |
| **Learning Rate** | `1e-4` | Tối ưu riêng cho LoRA: adapter $A, B$ bắt đầu từ 0, cần LR lớn hơn Full FT ~10× để hội tụ trong 2 epoch. Full FT dùng `1e-5` để bảo vệ $W_0$. |
| **LR Scheduler** | Cosine + Warmup 10% | Warmup tránh gradient spike đầu; Cosine annealing giảm mềm về `1e-5` cuối epoch |
| **Epochs** | `2` | Superficial Alignment Hypothesis (LIMA): SFT chỉ cần dạy *format*, không dạy kiến thức. > 2 epoch gây overfit style + Catastrophic Forgetting. |
| **LoRA Rank** `r` | `8` | ~0.5% tham số trainable; đủ năng lực biểu diễn cho task instruction following |
| **LoRA Alpha** `α` | `16` | Scaling $\alpha/r = 2$; đảm bảo update của adapter đủ mạnh |
| **Dataset SFT** | `1800 mẫu Alpaca` | LIMA: chất lượng > số lượng; shuffle ngẫu nhiên seed=42 trước khi lấy subset |
| **Replay Buffer** | `200 mẫu TinyStories` | 10% dữ liệu pretrain gốc; lấy ngẫu nhiên từ index 200k–475k (Train split) |
| **Tổng dataset** | `2000 mẫu` | 1800 Alpaca + 200 TinyStories; shuffle toàn bộ trước chia Val |
| **Val Split** | `5% = 100 mẫu` | Early stopping + lưu Best Checkpoint theo Val Loss |
| **Grad Accumulation** | `4` | Effective batch = micro_batch × 4; normalize động tại batch cuối tránh lệch gradient |
| **Multi-turn Loss Mode** | **Cách 1 (Standard SFT)** | Tính loss trên **tất cả** lượt Assistant; chỉ mask phần User. DPO sẽ dùng Cách 2 (Target-turn). |

### 5.2. 3 Kỹ Thuật Chống Catastrophic Forgetting

> [!IMPORTANT]
> Catastrophic Forgetting xảy ra khi mô hình "quên" phân phối pretrain $P_{\text{pretrain}}(x)$ sau khi fine-tune trên phân phối hội thoại $P_{\text{SFT}}(x)$ hẹp hơn nhiều. 3 kỹ thuật dưới đây được áp dụng đồng thời.

#### Kỹ thuật 1: Kiểm soát Learning Rate theo kiến trúc

| Phương pháp | LR Khuyến nghị | Lý do |
| :--- | :---: | :--- |
| **Full Fine-tuning** (cập nhật $W_0$) | `1e-5` | LR cao → gradient lớn → phá vỡ cấu trúc tri thức đã học trong pretrain |
| **LoRA PEFT** (cập nhật $A, B$; freeze $W_0$) | `1e-4` đến `2e-4` | $W_0$ được bảo vệ 100% vì freeze; adapter bắt đầu từ $BA=0$ nên cần LR lớn hơn để hội tụ |

**Lưu ý quan trọng:** Mức $1 \times 10^{-5} \to 2 \times 10^{-5}$ trong tài liệu lý thuyết là dành cho Full Fine-tuning. Với LoRA, hạ LR xuống `1e-5` sẽ khiến adapter không kịp hội tụ trong 2 epoch do $B \cdot A = 0$ tại bước đầu.

#### Kỹ thuật 2: Giới hạn Epochs (Superficial Alignment Hypothesis)

Chốt **`EPOCHS = 2`** dựa trên:
- **LIMA (Zhou et al., 2023):** Năng lực ngôn ngữ, suy luận và tri thức đã được hấp thu 100% trong pretrain. SFT chỉ dạy mô hình "định dạng phản hồi" (response format/style).
- Khi train $> 2$ epochs trên 2000 mẫu: mô hình bắt đầu memorize (học vẹt), Val Loss tăng vọt trở lại, và khả năng sinh ngữ đa dạng của Base Model bị suy giảm.
- Kết hợp với **Early Stopping** theo Val Loss để dừng tự động nếu không cải thiện.

#### Kỹ thuật 3: Replay Buffer (5–10% dữ liệu Pretrain)

**Nguyên tắc:** Trộn một phần nhỏ dữ liệu pretrain vào tập SFT để "nhắc nhở" các attention head không quên phân phối gốc.

**Quyết định thiết kế:**
- **Dùng chính TinyStories** (không dùng dữ liệu tương tự): Base Model được pretrain trên TinyStories, các mạch nơ-ron được neo theo phân phối này. Dữ liệu khác sẽ không có tác dụng neo đúng phân phối cũ.
- **Nguồn dữ liệu:** Lấy ngẫu nhiên (seed=42) từ **index 200.000 đến 475.000** của Train split Pretraining. **Tuyệt đối không lấy từ 25.000 mẫu Validation** của pretrain để bảo vệ tính trong sạch của tập kiểm thử.
- **Tỷ lệ:** 200 mẫu = 10% của 2000 mẫu tổng.
- **Định dạng:** Bọc TinyStories vào cùng Chat Template (Cách 1 – kể tiếp câu chuyện) để đồng nhất pipeline xử lý dữ liệu:
  ```text
  <|user|>Continue the story: {đoạn đầu 20 tokens}<|assistant|>{phần còn lại}<|eos|>
  ```

### 5.3. So Sánh Thực Nghiệm: Full Fine-tuning vs LoRA

| Tiêu chí | Full Fine-tuning (Baseline) | LoRA SFT (Chính thức) |
| :--- | :--- | :--- |
| **Tham số trainable** | 100% (toàn bộ $W_0$) | < 1% (chỉ $A, B$) |
| **Learning Rate** | `1e-5` | `1e-4` |
| **Epochs** | 1 (baseline ngắn) | 2 |
| **Rủi ro CF** | Cao (cập nhật trực tiếp $W_0$) | Thấp ($W_0$ freeze 100%) |
| **Peak VRAM** | Cao (gradient cho toàn bộ $W_0$) | Thấp (gradient chỉ cho $A, B$) |
| **Checkpoint** | `sft_full.pt` | `sft_lora.pt` |
| **Mục đích** | Đối chứng định lượng | Phương án chính thức |

---

## 6. Kết Quả Kiểm Thử Toàn Diện (Verification)

Module đã được kiểm thử nghiêm ngặt tại [`tests/test_sft_dataset.py`](../../tests/test_sft_dataset.py) với 8/8 test cases đạt chuẩn:

| Test Case | Mục tiêu kiểm chứng | Trạng thái |
| :--- | :--- | :---: |
| `test_format_alpaca_prompt` | Kiểm tra chuẩn hóa prompt có `input` và không có `input` | **PASSED** |
| `test_format_sft_text` | Kiểm tra định dạng Chat Template chuỗi | **PASSED** |
| `test_alpaca_sft_dataset` | Kiểm tra load và parsing của `AlpacaSFTDataset` | **PASSED** |
| `test_target_loss_masking_values` | Kiểm tra giá trị tensor: 100% prompt là -100, response và EOS giữ nguyên ID, padding là -100 | **PASSED** |
| `test_compute_sft_loss_gradient_elimination` | Kiểm tra Autograd với compute_sft_loss (có shift): gradient tại prompt và pad = 0.0, gradient tại completion != 0.0, logit cuối = 0.0 | **PASSED** |
| `test_tokenizer_apply_chat_template` | Kiểm tra hàm `apply_chat_template` đồng bộ format và generation prompt | **PASSED** |
| `test_safe_truncation_preserves_eos_and_targets` | Kiểm tra cắt cụt an toàn: luôn bảo tồn token `<|eos|>` ở cuối và nhãn hợp lệ >= min_response_tokens, không bị NaN | **PASSED** |
| `test_compute_sft_loss_shift_logits` | Kiểm tra cơ chế Shift Logits và Labels $t \to t+1$, gradient khớp chuẩn Autograd | **PASSED** |

```bash
============================= test session starts =============================
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
rootdir: E:\Python\DUT_AI\A-Module LLM\Prj_LLM
collected 8 items

tests/test_sft_dataset.py::test_format_alpaca_prompt PASSED              [ 12%]
tests/test_sft_dataset.py::test_format_sft_text PASSED                   [ 25%]
tests/test_sft_dataset.py::test_alpaca_sft_dataset PASSED                [ 37%]
tests/test_sft_dataset.py::test_target_loss_masking_values PASSED        [ 50%]
tests/test_sft_dataset.py::test_compute_sft_loss_gradient_elimination PASSED [ 62%]
tests/test_sft_dataset.py::test_tokenizer_apply_chat_template PASSED     [ 75%]
tests/test_sft_dataset.py::test_safe_truncation_preserves_eos_and_targets PASSED [ 87%]
tests/test_sft_dataset.py::test_compute_sft_loss_shift_logits PASSED     [100%]

============================== 8 passed in 3.01s ==============================
```

---

## 7. Nhật Ký Sự Cố & Phân Tích Khắc Phục (Post-Mortem & Fix Log)

Tuân thủ nghiêm ngặt nguyên tắc **Constitution** ("Verify before reporting. Document root causes and fixes transparently"), bảng dưới đây tổng hợp chi tiết các lỗi phát hiện qua audit, nguyên nhân gốc rễ, hậu quả và giải pháp kỹ thuật đã thực hiện:

### 7.1. Chi tiết các lỗi phát hiện và giải pháp kỹ thuật

#### Sự cố 1: Lỗi Crash `train_sft.py` do sai kiểu dữ liệu (CRIT-01)
- **File vi phạm:** [`scripts/train_sft.py`](../../scripts/train_sft.py#L125)
- **Vi phạm gì:** Truy cập key dictionary `stats['trainable_params']` trên đối tượng `Tuple[int, int, float]`.
- **Lỗi trước vi phạm & Hậu quả:**
  - `LoRAManager.get_trainable_parameters()` trả về tuple 3 phần tử `(trainable_params, total_params, trainable_ratio)`.
  - Script `train_sft.py` truy cập `stats['trainable_params']` dẫn đến ngoại lệ `TypeError: tuple indices must be integers or slices`.
  - Script SFT crash ngay tại thời điểm khởi động, không thể thực hiện bất kỳ bước huấn luyện nào.
- **Cách khắc phục & Lý do:**
  - Chuyển sang unpacking tuple trực tiếp:
    ```python
    trainable_params, total_params, trainable_ratio = LoRAManager.get_trainable_parameters(model)
    ```
  - Lý do: Đồng bộ 100% với chữ ký hàm và bảo tồn tương thích với các test case hiện có trong `tests/test_lora_freeze.py`.

#### Sự cố 2: Lỗ hổng kiểm thử Gradient Elimination không qua Shift Logits (CRIT-02)
- **File vi phạm:** [`tests/test_sft_dataset.py`](../../tests/test_sft_dataset.py#L125)
- **Vi phạm gì:** Unit test kiểm tra gradient elimination bằng `nn.CrossEntropyLoss` không shift, trong khi mã nguồn production lại dùng `compute_sft_loss` (có shift).
- **Lỗi trước vi phạm & Hậu quả:**
  - Hai luồng thực thi khác nhau: Test kiểm tra một đằng, code chạy thực tế một nẻo.
  - Nếu cơ chế shift của `compute_sft_loss` có lỗi logic gán nhãn, test suite vẫn báo PASS, tạo ra ảo giác an toàn giả tạo (False Positive).
- **Cách khắc phục & Lý do:**
  - Viết lại test `test_compute_sft_loss_gradient_elimination`: gọi trực tiếp `compute_sft_loss(logits, labels)` $\to$ `loss.backward()` $\to$ xác minh gradient của logit tại bước $t$ tương ứng với label tại bước $t+1$.
  - Kiểm tra thêm điều kiện biên: logit tại vị trí cuối cùng sequence ($t = \text{seq\_len}-1$) bị shift loại bỏ nên gradient bắt buộc bằng 0.

#### Sự cố 3: Truncation cắt mất vùng học và làm mất Stop Token `<|eos|>`
- **File vi phạm:** [`src/alignment/sft_dataset.py`](../../src/alignment/sft_dataset.py#L182-L205)
- **Vi phạm gì:** Cắt cụt ngây thơ `input_ids[:max_seq_len]` mà không bảo vệ ranh giới response.
- **Lỗi trước vi phạm & Hậu quả:**
  - Khi prompt dài $\ge$ `max_seq_len`, toàn bộ response và `<|eos|>` bị xóa sổ $\to$ `labels` chỉ toàn `-100`.
  - Hàm `CrossEntropyLoss(ignore_index=-100)` không tìm thấy nhãn hợp lệ nào $\to$ sinh lỗi chia cho 0 hoặc trả về `NaN loss`, làm phân rã toàn bộ trọng số mạng thần kinh.
  - Khi response bị cắt ngang, token `<|eos|>` ở cuối bị văng ra ngoài khiến mô hình mất khả năng học điều kiện dừng.
- **Cách khắc phục & Lý do:**
  - Thêm tham số `min_response_tokens = 4`. Nếu prompt quá dài, cắt bớt phần đầu prompt để bảo toàn không gian cho response.
  - Khi tổng độ dài vượt quá `max_seq_len`, cắt phần giữa response nhưng **LUÔN GHIM token cuối là `<|eos|>`**.

#### Sự cố 4: `train_sft.py` thiếu Validation Loop và Random Seed (HIGH-02, LOW-02)
- **File vi phạm:** [`scripts/train_sft.py`](../../scripts/train_sft.py#L45-L180)
- **Vi phạm gì:** Không có Train/Val split, không tính validation loss, không cố định random seed.
- **Lỗi trước vi phạm & Hậu quả:**
  - Không thể phát hiện hiện tượng Overfitting khi train 2 epochs. Không có thước đo khách quan để lưu checkpoint LoRA tốt nhất.
  - Kết quả huấn luyện không thể tái lập (non-reproducible).
- **Cách khắc phục & Lý do:**
  - Thêm `--val_ratio` (5%), dùng `random_split` chia tập Train/Val.
  - Viết hàm `evaluate(model, val_loader)` tính `val_loss` dưới `torch.no_grad()`.
  - Lưu checkpoint LoRA kèm metadata khi đạt `best_val_loss`.
  - Tích hợp `set_seed(args.seed)` cố định toàn bộ các nguồn ngẫu nhiên.

#### Sự cố 5: `InferenceEngine` là Mock Stub, không kết nối Model/LoRA (HIGH-03)
- **File vi phạm:** [`src/inference/engine.py`](../../src/inference/engine.py#L1-L120)
- **Vi phạm gì:** Hàm `generate` trả về chuỗi hardcode và số liệu ảo `tokens_per_sec = 85.4`.
- **Lỗi trước vi phạm & Hậu quả:**
  - Training-Inference Mismatch hoàn toàn. Không thể dùng engine để kiểm thử câu trả lời đối chứng trước và sau khi fine-tune SFT.
- **Cách khắc phục & Lý do:**
  - Viết lại toàn bộ `InferenceEngine.generate()`: định dạng prompt qua `apply_chat_template(add_generation_prompt=True)`, gọi `model.generate()`, hỗ trợ KV Cache, Sampler và đo đạc latency/throughput thực tế.

#### Sự cố 6: Lọc dữ liệu Alpaca không đủ chặt (MED-03)
- **File vi phạm:** [`src/alignment/sft_dataset.py`](../../src/alignment/sft_dataset.py#L110-L115)
- **Vi phạm gì:** Chỉ bỏ qua khi `not instruction and not output`.
- **Lỗi trước vi phạm & Hậu quả:**
  - Mẫu có instruction hợp lệ nhưng output rỗng `""` vẫn lọt qua $\to$ tạo ra mẫu hội thoại không có câu trả lời, gây nhiễu phân phối loss.
- **Cách khắc phục & Lý do:**
  - Đổi thành `if not instruction or not output: continue`, đảm bảo cả câu hỏi và câu trả lời đều có nội dung thực sự.

---

### 7.2. Cải tiến Chất lượng Toàn diện trong Notebook Huấn luyện (`notebooks/LLM_02_train_sft_lora.ipynb`)

Dựa trên phân tích chuyên sâu về pipeline huấn luyện Cloud, các nâng cấp sau đã được bổ sung nhằm đảm bảo tính toán học và tính thực chiến cao nhất:

1. **Kiểm soát Nạp Trọng số Khắt khe (`strict=True`):**
   - Thay thế `strict=False` thành `strict=True` khi nạp Base Model nhằm phát hiện ngay lập tức bất kỳ sự sai lệch nào về tên layer hoặc shape tensor.
2. **Kiểm tra Tương thích Tokenizer & Special Tokens Mapping:**
   - Thêm các lệnh kiểm tra xác thực ID cố định: `<|pad|>=0, <|bos|>=1, <|eos|>=2, <|user|>=3, <|assistant|>=4`.
3. **Gradient Flow Sanity Check Trước Huấn Luyện:**
   - Chạy thử 1 batch giả lập và gọi `loss.backward()` để xác minh: tham số LoRA $A, B$ có gradient khác 0 và không NaN/Inf, trong khi toàn bộ tham số Base Model không nhận bất kỳ gradient nào.
4. **Xáo trộn ngẫu nhiên (Shuffle) trước khi chọn 10.000 mẫu:**
   - Dùng `random.seed(42)` và `random.shuffle()` trên toàn bộ tập dữ liệu Alpaca trước khi cắt subset để loại bỏ hoàn toàn rủi ro thiên lệch chủ đề theo thứ tự ban đầu.
5. **Chuẩn hóa Gradient Accumulation tại Batch cuối:**
   - Tính toán động `current_accum = min(GRAD_ACCUM, remaining_steps)` để đảm bảo micro-batches cuối không bị chia thừa làm giảm độ lớn gradient.
6. **Tách biệt Loss Tracking cho W&B:**
   - Tách thành `interval_loss` (đo loss của 20 optimizer steps gần nhất để log live lên W&B không bị làm phẳng) và `epoch_loss`.
7. **Validation Loss chuẩn hóa theo Tổng số Token hợp lệ:**
   - Áp dụng công thức $L_{\text{val}} = \frac{\sum \text{CrossEntropy Loss}}{\sum \text{Valid Target Tokens}}$ để tránh hiện tượng batch-weighting bias khi độ dài các câu trả lời chênh lệch.
8. **Đồng bộ Nạp Best Checkpoint trước khi Đánh giá Đối chứng:**
   - Sau khi kết thúc huấn luyện, tự động nạp lại file `sft_lora.pt` (Best Validation Checkpoint) vào mô hình trước khi chạy thử nghiệm đối chứng.
9. **Đánh giá Tất định bằng Greedy Decoding (`temperature=0.0`):**
   - Đưa mô hình về `model.eval()`, tắt tính ngẫu nhiên của sampler để kiểm chứng khách quan sự khác biệt: Base Model nói lan man vs SFT Model trả lời đúng trọng tâm và biết dừng ở `<|eos|>`.


