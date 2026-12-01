# Giai đoạn 3: SFT + LoRA – Supervised Fine-Tuning (Oral Defense Q&A)

## Mục tiêu & Tóm tắt Pipeline
Giai đoạn 3 chuyển hóa Base Model (chỉ biết hoàn thành câu chuyện TinyStories) thành **Assistant biết tuân thủ chỉ dẫn (Instruction-Following)** và biết dừng đúng lúc tại `<|eos|>`.
- **Dữ liệu:** 1,800 mẫu chất lượng cao từ **Alpaca-Cleaned** (triết lý LIMA: chất lượng > số lượng) + **200 mẫu Replay Buffer** từ TinyStories Train split (index 200k–475k, seed=42) để chống Catastrophic Forgetting. Tổng 2,000 mẫu (5% = 100 mẫu validation).
- **Chat Template:** `<|user|>{prompt}<|assistant|>{response}<|eos|>`.
- **Loss Masking:** Gán nhãn `-100` cho toàn bộ `<|user|>{prompt}<|assistant|>` và `<|pad|>`; chỉ tính Cross-Entropy Loss trên `{response}<|eos|>`.
- **LoRA Config:** `r = 8`, `lora_alpha = 16.0` (scaling $\alpha/r = 2.0$), `lora_dropout = 0.05`, `target_modules = ["q_proj", "v_proj"]`, `bias = "none"`.
- **Kết quả thực nghiệm:** Val Loss cuối của LoRA SFT đạt **4.94** (theo `03_methodology.tex` và `08_conclusion.tex`).

---

### Câu 1. LoRA (Low-Rank Adaptation) giải quyết vấn đề gì và công thức toán học cốt lõi là gì?

**Mức độ:** Cơ bản.

**Mục tiêu kiểm tra:** Hiểu bản chất của PEFT/LoRA và cách khởi tạo ma trận $A, B$.

**Trả lời:**
- **Trả lời trực tiếp:** LoRA đóng băng toàn bộ trọng số gốc $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ và chỉ huấn luyện một nhánh cập nhật hạng thấp song song $\Delta W = B A$:
  $$h = W_0 x + \frac{\alpha}{r} B A x$$
  trong đó $A \in \mathbb{R}^{r \times d_{\text{in}}}$ khởi tạo $\mathcal{N}(0, 1/\sqrt{r})$ và $B \in \mathbb{R}^{d_{\text{out}} \times r}$ khởi tạo toàn số **0**.
- **Giải thích bản chất:**
  - Vì $B = 0$ tại bước $t = 0$, nên $\Delta W = BA = 0$, đảm bảo mô hình ở đầu quá trình SFT giữ nguyên hoàn toàn hành vi của Base Model, tránh gây sốc gradient.
  - Tham số huấn luyện giảm từ $d_{\text{out}} \times d_{\text{in}}$ xuống còn $r \times (d_{\text{in}} + d_{\text{out}})$.
- **Liên hệ implementation:** `LoRALinear` trong [src/peft/lora_layer.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/peft/lora_layer.py#L26-L76).

**Phản biện sâu hơn:** Tại sao chỉ khởi tạo $B = 0$ mà không khởi tạo cả $A = 0$ và $B = 0$? Vì nếu cả hai bằng 0, gradient qua nhánh LoRA sẽ bị triệt tiêu hoàn toàn ($\frac{\partial L}{\partial A} = 0, \frac{\partial L}{\partial B} = 0$), mô hình không bao giờ học được (saddle point).

**Câu hỏi tiếp nối:** Tại sao trong `LoRALinear` lại có hàm `merge_and_unload()`? Nó mang lại lợi ích gì khi triển khai thực tế?

---

### Câu 2. Giải thích cơ chế Label Masking (`-100`) và Causal Shift trong `sft_dataset.py`.

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu chính xác cách tính Cross-Entropy Loss trong SFT và bảo vệ chống NaN.

**Trả lời:**
- **Trả lời trực tiếp:** Trong chuỗi `<|user|>{prompt}<|assistant|>{response}<|eos|>`, toàn bộ token thuộc phần prompt và `<|assistant|>` được gán nhãn `-100` (`ignore_index` mặc định của `nn.CrossEntropyLoss`). Mô hình chỉ bị phạt (tính loss) khi dự đoán sai các token thuộc `{response}` và token `<|eos|>`.
- **Causal Shift:** Trong `compute_sft_loss()`:
  - `shift_logits = logits[..., :-1, :]` (dự đoán tại bước $t$)
  - `shift_labels = labels[..., 1:]` (nhãn thực tế tại bước $t+1$)
- **Bảo vệ an toàn:** Code trong [src/alignment/sft_dataset.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/alignment/sft_dataset.py#L13-L15) bảo tồn token `<|eos|>` ở cuối ngay cả khi chuỗi bị cắt cụt (truncation) và đảm bảo không có batch nào chứa 100% nhãn `-100` (vì nếu toàn bộ là `-100`, `CrossEntropyLoss(reduction='mean')` sẽ chia cho 0 và trả về `NaN`).

**Liên hệ implementation:** `compute_sft_loss()` và `format_sft_text()` trong [src/alignment/sft_dataset.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/alignment/sft_dataset.py#L52-L100).

**Phản biện sâu hơn:** Nếu không mask phần prompt (tính loss trên cả câu hỏi của user), mô hình sẽ lãng phí dung lượng để học cách "lặp lại câu hỏi" thay vì học cách "trả lời câu hỏi".

**Câu hỏi tiếp nối:** Nếu quên không tính loss cho token `<|eos|>` (gán `<|eos|>` thành `-100`), hành vi sinh văn bản của mô hình SFT sẽ bị lỗi gì? (Gợi ý: Mô hình sẽ không biết khi nào cần dừng, sinh tràn lan đến hết `max_new_tokens`).

---

### Câu 3. Tính chính xác số lượng tham số trainable của LoRA ($r=8$, `target_modules=["q_proj", "v_proj"]`) trên mô hình 29.89M tham số.

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Khả năng tính toán trực tiếp từ kiến trúc `ModelConfig` (lấp đầy phần `\placeholder{XX K}` trong bảng báo cáo IEEE).

**Trả lời:**
- **Tính toán trực tiếp:**
  - Mỗi tầng `TransformerBlock` có 2 ma trận được gắn LoRA: `q_proj` và `v_proj`, đều có kích thước $d_{\text{in}} = 512, d_{\text{out}} = 512$.
  - Số tham số cho 1 `LoRALinear` với $r = 8$: $r \times (d_{\text{in}} + d_{\text{out}}) = 8 \times (512 + 512) = 8{,}192$ tham số.
  - Mỗi tầng có 2 module (`q_proj`, `v_proj`) $\rightarrow 2 \times 8{,}192 = 16{,}384$ tham số.
  - Mô hình có $N = 8$ tầng $\rightarrow$ Tổng tham số LoRA = $8 \times 16{,}384 = \mathbf{131{,}072}$ tham số ($\approx \mathbf{131.1\text{ K}}$).
  - Tỷ lệ trainable trên tổng 29.89M tham số: $\frac{131{,}072}{29{,}890{,}000} \approx \mathbf{0.44\%}$.
- **Liên hệ implementation:** `LoRAManager.inject_lora()` và `freeze_base_model()` trong [src/peft/lora_manager.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/peft/lora_manager.py#L35-L69).

**Phản biện sâu hơn:** Trong báo cáo IEEE (`03_methodology.tex` Bảng 1 và `04_experimental_setup.tex` Bảng 3), con số này đang để `\placeholder{XX K} (X.X%)`. Việc tự tính được chính xác **131.07K (0.44%)** ngay tại buổi bảo vệ sẽ ghi điểm rất lớn với hội đồng.

**Câu hỏi tiếp nối:** Tại sao chỉ gắn LoRA vào `q_proj` và `v_proj` mà không gắn vào `k_proj`, `out_proj` hoặc các lớp `SwiGLU` FFN?

---

### Câu 4. Tại sao trộn 200 mẫu Replay Buffer từ TinyStories vào tập SFT Alpaca-Cleaned?

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Hiểu cơ chế chống Catastrophic Forgetting và rủi ro của dữ liệu SFT nhỏ.

**Trả lời:**
- **Trả lời trực tiếp:** Việc trộn 200 mẫu Replay Buffer (10% tổng 2,000 mẫu SFT) từ TinyStories Train split nhằm **chống Catastrophic Forgetting (quên thảm khốc)** — giúp mô hình không đánh mất khả năng ngôn ngữ và phân phối từ vựng đã học ở giai đoạn Pre-training khi chuyển sang học định dạng hỏi-đáp.
- **Giải thích bản chất:**
  - Base Model chỉ có 29.89M tham số và được train trên TinyStories (văn phong truyện ngắn đơn giản).
  - Alpaca-Cleaned có văn phong hướng dẫn/kiến thức tổng quát rất khác biệt. Nếu chỉ train thuần Alpaca, trọng số (hoặc adapter) có thể bị kéo lệch quá mức, làm giảm độ trôi chảy (fluency).
- **Trung thực về bằng chứng:** Repository chưa có thí nghiệm ablation so sánh SFT *có* Replay Buffer vs *không có* Replay Buffer trên cùng một bộ eval.

**Liên hệ implementation:** [docs/report/sections/04_experimental_setup.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/sections/04_experimental_setup.tex#L26).

**Phản biện sâu hơn:** Có một rủi ro ngược lại: vì 200 mẫu Replay Buffer là truyện kể (không phải hội thoại), nếu không cẩn thận trong cách format hoặc tỷ lệ, mô hình có thể bị "lẫn" thói quen kể chuyện khi người dùng hỏi đáp.

**Câu hỏi tiếp nối:** Tại sao chọn `r = 8, lora_alpha = 16` (scaling = 2.0) và `learning_rate = 1e-4` cho SFT? Nếu tăng `r` lên 32 thì có chắc chắn tốt hơn không?

---

### Câu 5. (Đánh đố) Val Loss của LoRA SFT đạt `4.94` — con số này cao hay thấp? Tại sao Val Loss ở mức 4.94 mà mô hình vẫn được kết luận là "biết nghe lệnh và dừng ở `<|eos|>`"?

**Mức độ:** Đánh đố.

**Mục tiêu kiểm tra:** Khả năng giải thích kết quả thực nghiệm có vẻ "bất thường" (Val Loss 4.94 tương đương Perplexity $\approx e^{4.94} \approx 139.8$) dựa trên đặc thù của Base Model và dữ liệu.

**Trả lời:**
- **Trả lời trực tiếp:** Val Loss `4.94` (Perplexity $\approx 140$) là **khá cao** nếu so với các LLM lớn, nhưng hoàn toàn hợp lý với bối cảnh của đồ án vì **domain shift** và **quy mô mô hình**:
  1. Base Model (29.89M) chỉ được pre-train trên TinyStories (từ vựng trẻ em, truyện ngắn), chưa từng thấy kiến thức bách khoa trong Alpaca-Cleaned.
  2. Chỉ cập nhật 0.44% tham số (131K) trong 2 epochs trên 1,800 mẫu là không đủ để mô hình 29.89M "học thuộc" kiến thức thế giới mới, nên Cross-Entropy Loss trên nội dung kiến thức vẫn cao.
  3. Tuy nhiên, **format hội thoại** (`<|user|>...<|assistant|>...<|eos|>`) và cấu trúc câu trả lời lại rất dễ học chỉ với 131K tham số, nên mô hình vẫn chuyển hóa hành vi thành công (biết trả lời đúng cấu trúc và dừng ở `<|eos|>`).
- **Phản biện:** Đây cũng là lý do ở Giai đoạn 5, mô hình nhỏ thường gặp khó khăn với các câu hỏi đòi hỏi lý luận sâu hoặc kiến thức rộng (đã nêu trong Mục 7.2 Hạn chế của báo cáo IEEE).

**Câu hỏi tiếp nối:** Nếu dùng `sft_full.pt` (Full Fine-Tuning 29.89M tham số) so với `sft_lora.pt` trên tập dữ liệu nhỏ 2,000 mẫu này, phương pháp nào dễ bị Overfitting hơn?
