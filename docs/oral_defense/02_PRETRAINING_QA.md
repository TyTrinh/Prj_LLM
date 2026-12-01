# Giai đoạn 2: Pretraining – GPT Architecture & KV Cache (Oral Defense Q&A)

## Mục tiêu & Tóm tắt Pipeline
Giai đoạn 2 xây dựng mô hình **Decoder-Only Transformer** (`GPTModel`) từ số 0 bằng PyTorch thuần với **29.89M tham số** và huấn luyện bài toán **Next-Token Prediction** trên tập TinyStories (100.9M tokens train, 5.3M tokens val).
- **Kiến trúc:** $N = 8$ layers, $H = 8$ heads, $d_{\text{model}} = 512$, $d_{\text{head}} = 64$, $d_{\text{ffn}} = 1{,}408$, `block_size = 512`, `rope_base = 10000.0`, `norm_eps = 1e-5`, `dropout = 0.0`, **Weight Tying = True**.
- **Thành phần hiện đại:** Pre-RMSNorm, RoPE (Rotary Positional Embedding), SwiGLU FFN, Causal Multi-Head Self-Attention, Dynamic KV Cache.
- **Huấn luyện:** AdamW ($\beta_1=0.9, \beta_2=0.95$), Peak LR $5\times 10^{-4}$, Min LR $5\times 10^{-5}$, Cosine + Warmup 500 steps, Effective Batch Size $32 \times 4 = 128$, Weight Decay $0.1$, Grad Clip $1.0$, Max Steps 4,600 (~1.5 epochs) trong báo cáo IEEE (config mặc định `max_steps=10000`), Peak VRAM **2.88 GB**.
- **KV Cache Benchmark:** Tốc độ sinh tăng **64.15x** tại $L = 2048$ (từ 10.00 tokens/s lên 641.52 tokens/s).

---

### Câu 1. Mô hình `GPTModel` sử dụng kiến trúc Pre-Norm hay Post-Norm? Tại sao?

**Mức độ:** Cơ bản.

**Mục tiêu kiểm tra:** Hiểu luồng dữ liệu qua `TransformerBlock` và lý do chọn Pre-RMSNorm.

**Trả lời:**
- **Trả lời trực tiếp:** Mô hình sử dụng **Pre-Norm** với **RMSNorm** (`attn_norm` trước `CausalSelfAttention` và `ffn_norm` trước `FeedForward`), kết hợp Residual Connection: `x = x + attn(attn_norm(x))` và `x = x + ffn(ffn_norm(x))`.
- **Giải thích bản chất:**
  - Trong Post-Norm (`norm(x + sublayer(x))`), gradient phải đi qua phép chuẩn hóa ở mỗi tầng trên đường residual chính, dễ gây bất ổn định ở các tầng đầu và thường đòi hỏi warmup rất kỹ.
  - Pre-Norm giữ một "đường cao tốc" (identity path) sạch cho gradient truyền thẳng từ output về embedding, giúp quá trình pre-training ổn định hơn (không xuất hiện NaN/Inf).
- **Liên hệ implementation:** [src/model/transformer.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/model/transformer.py#L46-L61).

**Phản biện sâu hơn:** Pre-RMSNorm bỏ qua bước trừ trung bình (mean subtraction) của LayerNorm, chỉ chuẩn hóa theo căn bậc hai trung bình bình phương: $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \cdot \gamma$, giúp giảm chi phí tính toán mà vẫn giữ ổn định tương đương.

**Câu hỏi tiếp nối:** Tại sao sau 8 `TransformerBlock`, mô hình vẫn cần thêm một lớp `self.final_norm = RMSNorm(...)` trước khi nhân với `lm_head`?

---

### Câu 2. Giải thích công thức SwiGLU và cách tính $d_{\text{ffn}} = 1{,}408$ trong `ModelConfig`.

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu cơ chế gating của SwiGLU và công thức làm tròn bội số 64 trong code.

**Trả lời:**
- **Trả lời trực tiếp:** SwiGLU thay thế FFN 2 ma trận truyền thống bằng 3 ma trận với cơ chế cổng (gating):
  $$\text{FFN}_{\text{SwiGLU}}(x) = \left(\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}\right) W_{\text{down}}$$
- **Cách tính $d_{\text{ffn}} = 1{,}408$:**
  - Trong FFN truyền thống (ReLU/GELU), $d_{\text{ffn}} = 4 \times d_{\text{model}} = 2{,}048$.
  - Vì SwiGLU có 3 ma trận thay vì 2, để giữ tổng số tham số tương đương, chuẩn LLaMA nhân thêm $\frac{2}{3}$: $\frac{2}{3} \times 4 \times 512 = 1365.33$.
  - Sau đó làm tròn lên bội số của 64 để tối ưu Tensor Core trên GPU: `((1365 + 63) // 64) * 64 = 1408`.
- **Liên hệ implementation:** `ModelConfig.__post_init__()` trong [src/config.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/config.py#L27-L32).

**Phản biện sâu hơn:** Nếu không làm tròn lên bội số 64, các phép nhân ma trận trên GPU (fp16/bf16) sẽ không tận dụng tối đa Tensor Cores, làm giảm throughput.

**Câu hỏi tiếp nối:** Nếu thay SwiGLU bằng GELU truyền thống với $d_{\text{ffn}} = 2{,}048$, tổng số tham số có thay đổi nhiều không?

---

### Câu 3. RoPE (Rotary Positional Embedding) hoạt động thế nào và tương tác với `KVCache` ra sao?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu bản chất phép quay vị trí tương đối và xử lý `start_pos` khi decode.

**Trả lời:**
- **Trả lời trực tiếp:** RoPE mã hóa vị trí bằng cách quay cặp tọa độ của vector Query ($Q$) và Key ($K$) một góc tỉ lệ với vị trí $m$:
  $$q'_m = q_m \cdot \cos(m\theta_i) + \text{rotate\_half}(q_m) \cdot \sin(m\theta_i), \quad \theta_i = 10000^{-2(i-1)/d}$$
  Khi tính tích vô hướng $q'_m \cdot k'_n$, kết quả chỉ phụ thuộc vào **khoảng cách tương đối $(m - n)$**.
- **Tương tác với `KVCache`:**
  - Khi **Prefill** ($T$ tokens): `start_pos = 0`, RoPE quay các vị trí $0, 1, \dots, T-1$. Sau đó $K$ (đã quay) và $V$ được lưu vào `KVCache`.
  - Khi **Decode** (1 token mới, $T=1$): `CausalSelfAttention.forward()` lấy `start_pos = kv_cache.k_cache[layer_idx].shape[2]` (số token đã có trong cache), quay $Q$ và $K$ mới tại đúng vị trí `start_pos`, rồi mới ghép vào `KVCache`.
- **Liên hệ implementation:** [src/model/attention.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/model/attention.py#L75-L89) và [src/model/kv_cache.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/model/kv_cache.py#L32-L55).

**Phản biện sâu hơn:** Nếu quên truyền `start_pos` khi decode với KV Cache (mặc định `start_pos = 0`), mọi token sinh ra đều bị quay ở vị trí 0, khiến mô hình mất hoàn toàn nhận thức về thứ tự từ và lặp từ vô tận.

**Câu hỏi tiếp nối:** Tại sao chỉ áp dụng RoPE lên $Q$ và $K$ mà không áp dụng lên $V$?

---

### Câu 4. Tại sao sử dụng Weight Tying ($W_{\text{head}} = W_E^\top$) và tiết kiệm được bao nhiêu tham số?

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Hiểu cơ sở toán học và con số thực tế trong báo cáo IEEE.

**Trả lời:**
- **Trả lời trực tiếp:** Weight Tying chia sẻ cùng một ma trận trọng số giữa `tok_embeddings` ($W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}$) và `lm_head` ($W_{\text{head}} \in \mathbb{R}^{d_{\text{model}} \times |V|}$).
- **Con số thực tế:** Với $|V| = 8{,}192$ và $d_{\text{model}} = 512$, ma trận này có $8{,}192 \times 512 = 4{,}194{,}304 \approx \mathbf{4.19\text{M}}$ tham số, chiếm **~14.0%** tổng số 29.89M tham số của mô hình.
- **Liên hệ implementation:** [src/model/transformer.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/model/transformer.py#L79-L80): `self.lm_head.weight = self.tok_embeddings.weight`.

**Phản biện sâu hơn:** Weight Tying giả định không gian biểu diễn đầu vào (input embedding) và đầu ra (output logits) đối xứng nhau. Đối với mô hình nhỏ (29.89M), lợi ích tiết kiệm 14% VRAM/tham số và hiệu ứng regularization vượt trội so với việc tách riêng 2 ma trận.

**Câu hỏi tiếp nối:** Khi gán `self.lm_head.weight = self.tok_embeddings.weight`, trong quá trình `backward()`, gradient cập nhật cho ma trận này được tính như thế nào? (Gợi ý: Cộng dồn gradient từ cả hai nhánh).

---

### Câu 5. Phân tích biểu đồ & bảng số liệu KV Cache Benchmark (`kv_cache_benchmark.png` / Bảng 2 trong báo cáo IEEE).

**Mức độ:** Nâng cao & Phản biện (Khai thác biểu đồ & số liệu thực tế).

**Mục tiêu kiểm tra:** Đọc hiểu chính xác số liệu từ `kv_cache_metrics.json` và giải thích được xu hướng/điểm bất thường.

**Trả lời:**
- **Mô tả dữ liệu:** So sánh 4 chỉ số (Tokens/s, TTFT, TPOT, Peak VRAM) giữa `use_kv_cache = True` và `False` tại 4 mốc $L \in \{128, 512, 1024, 2048\}$:
  - $L=128$: 118.74 vs 95.48 tok/s (**1.24x**).
  - $L=512$: 124.59 vs 61.86 tok/s (**2.01x**).
  - $L=1024$: 124.85 vs 26.22 tok/s (**4.76x**).
  - $L=2048$: 641.52 vs 10.00 tok/s (**64.15x**); TPOT giảm từ 99.96 ms xuống 1.56 ms.
- **Giải thích xu hướng:**
  - Khi **tắt KV Cache**, mỗi bước sinh token mới phải tính lại Attention cho toàn bộ chuỗi từ đầu $\rightarrow$ độ phức tạp $O(L^2)$ cho mỗi bước, tổng $O(L^3)$, nên tốc độ tụt dốc từ 95.48 xuống 10.00 tok/s.
  - **TTFT (Time To First Token)** gần như giống nhau giữa Bật và Tắt (ví dụ $L=2048$: 92.16 ms vs 90.17 ms) vì bước Prefill đầu tiên vẫn phải tính toàn bộ prompt.
- **Điểm bất thường cần lưu ý (Phản biện):**
  1. Tại $L=2048$ (KV Cache BẬT), `tokens_per_sec` nhảy vọt từ **124.85** ($L=1024$) lên **641.52** ($L=2048$), tức tăng hơn 5 lần dù ngữ cảnh dài gấp đôi! Nguyên nhân có thể do cách đo benchmark (ví dụ: số token sinh ra khác nhau, GPU warm-up/caching, hoặc batching/overhead cố định được khấu hao). Cần kiểm tra lại `scripts/profile_kv.py` để xác nhận.
  2. `block_size` của mô hình là **512**, nhưng benchmark lại đo tới $L = 1024$ và $2048$! Điều này có nghĩa là mô hình đang chạy **RoPE extrapolation** vượt quá `max_seq_len=512` (nếu `RotaryEmbedding` hỗ trợ mở rộng động) để kiểm chứng hiệu năng tính toán thuần túy, chứ chất lượng ngữ nghĩa ở $L > 512$ không được đảm bảo.

**Liên hệ implementation:** [checkpoints/KV Cache & Pre-training/kv_cache_metrics.json](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/checkpoints/KV%20Cache%20&%20Pre-training/kv_cache_metrics.json) và [docs/report/sections/05_results.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/sections/05_results.tex#L56-L90).

**Câu hỏi tiếp nối:** Tại sao Peak VRAM khi BẬT KV Cache ở $L=2048$ (892.80 MB) lại thấp hơn một chút so với khi TẮT KV Cache (900.82 MB)?

---

### Câu 6. (Đánh đố) Trong `04_experimental_setup.tex`, Pre-training ghi `Max Steps = 4.600` (~1.5 epochs), nhưng `src/config.py` lại ghi `max_steps = 10000`. Nếu hội đồng hỏi tại sao có sự khác biệt này, bạn giải thích thế nào?

**Mức độ:** Đánh đố.

**Mục tiêu kiểm tra:** Phát hiện sự chênh lệch giữa cấu hình mặc định trong code và cấu hình thực chạy trên Kaggle trong báo cáo IEEE.

**Trả lời:**
- **Trả lời trực tiếp:** `src/config.py` lưu cấu hình mặc định/mục tiêu (`max_steps = 10000`), còn `4,600` steps là số bước thực tế đã chạy được trên Kaggle GPU trong giới hạn thời gian phiên (session limit), tương đương ~1.5 epochs trên 100.9M tokens với effective batch size $128 \times 512 = 65{,}536$ tokens/step ($4600 \times 65536 \approx 301\text{M}$ tokens, hoặc ~1.5–3 epochs tùy độ dài sequence thực tế).
- **Trung thực về bằng chứng:** Trong `docs/report/sections/05_results.tex` vẫn còn `\placeholder{X.XX}` cho Train Loss cuối và Best Val Loss của Pre-training, nên khi bảo vệ cần chuẩn bị sẵn log từ notebook `notebooks/trained/dutai-pretraining.ipynb` để đối chiếu.

**Câu hỏi tiếp nối:** Tại sao `dropout = 0.0` được chọn cho Pre-training trong `ModelConfig`? Nếu bật `dropout = 0.1` thì có lợi hay hại gì khi chỉ train 1.5 epochs trên 100.9M tokens?
