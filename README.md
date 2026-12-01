# DUT_AI: Small LLM Training, PEFT & Alignment (Track B)

Đồ án môn Large Language Models: **Xây dựng, Tối ưu hóa và Căn chỉnh Mô hình Ngôn ngữ Lớn Decoder-Only từ số 0 bằng PyTorch thuần**  
Quy mô: **30 triệu tham số (30M Parameters)** | Cửa sổ ngữ cảnh: **512 tokens** | Từ vựng: **BPE 8,192 tokens**  
Chuyên sâu: **Track B - Tinh chỉnh Hiệu quả (LoRA PEFT), Căn chỉnh Hành vi (DPO) & Rào chắn An toàn (Two-Tier Guardrails)**

---

## 🎯 Điểm Nổi Bật Của Hệ Thống

1. **Khung Cốt Lõi Kiến Trúc (Core Engine):**
   - Tự xây dựng kiến trúc **Decoder-Only Transformer** bằng PyTorch thuần: RMSNorm, RoPE (Rotary Position Embeddings), SwiGLU FFN, và **Weight Tying** ($W_{\text{head}} = W_{\text{embed}}^T$).
   - Thuật toán mã hóa từ vựng **Byte-Pair Encoding (BPE 8K)** tự xây dựng từ số 0 với cơ chế Byte-fallback.
   - Cơ chế bộ đệm **Dynamic KV Cache** tối ưu hóa suy luận autoregressive $O(1)$ mỗi bước sinh mới.

2. **Chuyên Sâu Track B (PEFT & Alignment):**
   - **Low-Rank Adaptation (LoRA PEFT):** Tự lập trình lớp `LoRALinear` tiêm vào $W_q, W_v$, đóng băng toàn bộ tham số gốc (< 2% trainable parameters).
   - **Direct Preference Optimization (DPO):** Tự viết hàm mất mát DPO Loss ($\beta=0.1$) căn chỉnh sở thích 3H trực tiếp trên tập Anthropic HH-RLHF mà không cần Reward Model phụ trợ.
   - **Two-Tier Hybrid Guardrails:** Màng bọc an toàn 2 tầng kết hợp Proactive Inbound Defense (lọc Prompt Injection, Jailbreak, Unicode ẩn, Smart Truncation) và Reactive Outbound Filtering (lọc từ cấm, thuật toán trượt n-gram phát hiện và cắt tỉa suy sụp lặp từ).

3. **Cải Tiến Kỹ Thuật (Rubric Khuyến khích):**
   - **Length-Normalized DPO:** Khử hiện tượng Length Bias (thiên vị câu trả lời dài lan man).
   - **Context-Aware Guardrails Whitelist:** Phân biệt rõ câu hỏi học thuật/nghiên cứu an ninh mạng vô hại với hành vi tấn công (triệt tiêu hiện tượng Over-refusal).
   - **Smart Truncation:** Tự động cắt bỏ chu kỳ lặp n-gram ở đuôi câu trả lời thay vì xóa bỏ toàn bộ nội dung.

---

## 📂 Tài Liệu Kỹ Thuật Chi Tiết (Docs)

Toàn bộ tài liệu thiết kế, phân tích mã nguồn và báo cáo nghiệm thu được lưu tại thư mục [`docs/`](docs/):

- 📐 **Kiến trúc & Thiết kế:**
  - [Tổng quan Kiến trúc Clean Architecture](docs/overview_architecture.md)
  - [Chi tiết Luồng Dữ liệu & Call Flow](docs/detailed_code_flow.md)
  - [Bảng Đơn Trách Nhiệm Từng File](docs/file_responsibilities.md)
- 🛡️ **Giai đoạn 5 (Guardrails, Evaluation & Demo):**
  - [Kiến trúc Two-Tier Guardrails](docs/giai_doan_5/Two_Tier_Guardrails.md)
  - [Phương pháp luận LLM-as-a-Judge Evaluation](docs/giai_doan_5/LLM_As_A_Judge_Evaluation.md)
  - [Báo cáo Phân tích Lỗi & Đối chứng 4 Giai đoạn (Error Analysis)](docs/giai_doan_5/Error_Analysis.md)
  - [Báo cáo Khoa học & Hướng dẫn Đóng gói Demo](docs/giai_doan_5/Scientific_Paper_And_Demo.md)
- 📌 **Checklist Nghiệm thu Dự án:** [TASK_new.md](TASK_new.md)

---

## 🚀 Hướng Dẫn Chạy Một Lệnh (One-Click Run)

### 1. Khởi chạy Giao diện Web Gradio Dashboard
Chỉ cần thực thi file batch hoặc lệnh python:
```bash
# Cách 1: Click đúp hoặc chạy file batch (Windows)
.\run_demo.bat

# Cách 2: Chạy trực tiếp bằng python
.\.venv\Scripts\python.exe demo.py --host 127.0.0.1 --port 7860
```
Truy cập trình duyệt tại: **`http://127.0.0.1:7860`** để trải nghiệm 4 tabs nghiệp vụ:
- **Tab 1: ⚖️ So sánh Đối đầu (Tri-Mode Comparison):** Cùng một prompt, chạy và so sánh trực tiếp 3 chế độ: `Base Model` vs `SFT Model` vs `DPO + Guardrails` kèm đo lường thời gian (ms) và tốc độ (tokens/s).
- **Tab 2: 💬 Trò chuyện Tương tác (Interactive Chat):** Chatbot tương tác có thanh trượt điều chỉnh siêu tham số giải mã (Temperature, Top-p, Top-k, Max tokens) và công tắc bật/tắt KV Cache, Guardrails.
- **Tab 3: 🛡️ Thanh tra An toàn (Guardrails Inspector):** Kiểm thử phòng thủ Prompt Injection, Jailbreak DAN mode, ký tự Unicode ẩn và nội dung độc hại.
- **Tab 4: 📊 Đo đạc Thực nghiệm KV Cache (Profiling Benchmark):** Biểu đồ đo tốc độ (Tokens/s), độ trễ TTFT vs. TPOT, và mức chiếm dụng Peak VRAM theo độ dài ngữ cảnh $L \in \{128, 512, 1024, 2048\}$.

---

### 2. Tái lập Đánh giá Định lượng & Xuất Báo cáo Lỗi (LLM-as-a-Judge)
Để chạy lại bài test MT-Bench Subset, ToxiGen Benchmark và tự động xuất file báo cáo Markdown:
```bash
.\.venv\Scripts\python.exe scripts/eval_judge.py --device cpu
```
Kết quả đo đạc sẽ được xuất tự động vào: `docs/giai_doan_5/Error_Analysis.md`.

---

### 3. Kiểm thử Tự động (Unit Tests)
Toàn bộ mã nguồn dự án được kiểm thử nghiêm ngặt với 49+ unit tests:
```bash
.\.venv\Scripts\python.exe -m pytest -v
```
*(Kết quả: 100% Passed).*
