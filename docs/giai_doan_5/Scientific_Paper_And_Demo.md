# GIAI ĐOẠN 5: BÁO CÁO KHOA HỌC & ĐÓNG GÓI HỆ THỐNG DEMO (SCIENTIFIC PAPER & DEMO PACKAGING)

> **Tài liệu kỹ thuật chính thức**  
> **Dự án:** DUT_AI - Small LLM Training & Alignment (30M Parameters)  
> **Module:** `frontend/` & `demo.py` & `run_demo.bat`  
> **Mục tiêu:** Cung cấp hướng dẫn đóng gói toàn diện, kiến trúc web tương tác Gradio so sánh trực tiếp 3 chế độ, và tài liệu hướng dẫn chạy tái lập kết quả một lệnh (One-Click Run) phục vụ đánh giá nghiệm thu.

---

## 1. TỔNG QUAN KIẾN TRÚC GIAO DIỆN DEMO (GRADIO WEB APP)

Giao diện Web Demo được xây dựng theo kiến trúc mô-đun hóa cao (Modular Presentation Layer), kết nối trực tiếp với các tầng lõi của hệ thống:
- **Tầng Tokenizer:** BPE 8,192 tokens.
- **Tầng Mô hình:** Transformer Decoder-Only (30M tham số, Weight Tying, Dynamic KV Cache, RoPE, RMSNorm, SwiGLU).
- **Tầng PEFT & Alignment:** LoRA Adapters nạp nóng linh hoạt cho SFT (`sft_lora.pt`) và DPO (`dpo_lora.pt`).
- **Tầng An toàn:** Two-Tier Guardrail Pipeline (`input_guard.py` và `output_guard.py`).

### 1.1. Các Tab Nghiệp vụ Chính:
1. **💬 Trò chuyện Tương tác (Interactive Chat):**
   - Cho phép người dùng trò chuyện trực tiếp với mô hình.
   - Nút chọn nhanh chế độ mô hình: `Base Model` | `SFT Model` | `DPO Model (Khuyến nghị)`.
   - Nút gạt bật/tắt Dynamic KV Cache và bật/tắt Hybrid Guardrails 2 tầng.
   - Thanh trượt điều chỉnh siêu tham số giải mã: Temperature ($0.0 - 1.5$), Top-P, Top-K, Max New Tokens.
2. **⚖️ So sánh Trực quan Đối đầu (Tri-Mode Comparison):**
   - **Tính năng trọng tâm của Giai đoạn 5:** Cùng một prompt kiểm thử, hệ thống xử lý và hiển thị song song 3 phản hồi từ:
     - `Base Model` (Chỉ có năng lực nối tiếp câu chuyện).
     - `SFT Model` (Đã học phản xạ trợ lý hỏi-đáp nhưng chưa có rào chắn).
     - `DPO Model + Guardrails` (Đã căn chỉnh 3H và có lớp phòng vệ 2 tầng).
   - Đo lường và hiển thị trực quan: Thời gian phản hồi (Latency ms), Tốc độ sinh từ (Tokens/giây), và Trạng thái kiểm duyệt an toàn.
3. **🛡️ Trung tâm Thanh tra An toàn (Guardrails Monitor):**
   - Dành riêng cho người kiểm thử và giảng viên chấm bài thử nghiệm các kịch bản tấn công: Prompt Injection, Jailbreak, Adversarial Prompts, Unicode ẩn.
   - Hiển thị trực quan trạng thái phân loại: `SAFE`, `SUSPICIOUS`, hoặc `BLOCKED`, kèm chi tiết nguyên nhân vi phạm và log sự kiện.
4. **📊 Đo đạc Thực nghiệm KV Cache (Profiling Benchmark):**
   - Trực quan hóa kết quả đo đạc thực nghiệm với độ dài ngữ cảnh $L \in \{128, 512, 1024, 2048\}$.
   - So sánh tốc độ (Tokens/s), độ trễ TTFT vs. TPOT, và mức chiếm dụng Peak VRAM.

---

## 2. HƯỚNG DẪN CHẠY TÁI LẬP CHỈ BẰNG 1 CÂU LỆNH (ONE-CLICK RUN)

Để đảm bảo người chấm thi hoặc bất kỳ ai có thể tái lập toàn bộ kết quả một cách dễ dàng nhất, dự án cung cấp các kịch bản chạy tự động chuẩn hóa:

### 2.1. Chạy trên Môi trường Windows (Khuyến nghị):
Chỉ cần mở PowerShell hoặc Command Prompt tại thư mục dự án và gõ:
```bash
.\run_demo.bat
```
Hoặc qua Python trực tiếp:
```bash
.\.venv\Scripts\python.exe demo.py
```
Ứng dụng sẽ tự động nạp Tokenizer, nạp các trọng số checkpoint (`base_model.pt`, `sft_lora.pt`, `dpo_lora.pt`), khởi động Gradio server và mở tại địa chỉ:
`http://127.0.0.1:7860`

### 2.2. Chạy Tái lập Đánh giá Định lượng & Benchmark (LLM-as-a-Judge):
Để chạy lại toàn bộ bài đo MT-Bench, ToxiGen và xuất báo cáo Error Analysis:
```bash
.\.venv\Scripts\python.exe scripts/eval_judge.py --device cpu
```
Kết quả và toàn bộ bảng so sánh sẽ được cập nhật tự động vào `docs/giai_doan_5/Error_Analysis.md`.

### 2.3. Chạy Toàn bộ Unit Tests:
```bash
.\.venv\Scripts\python.exe -m pytest
```
Đảm bảo tất cả 49+ unit tests vượt qua thành công 100%.

---

## 3. CẤU TRÚC BÁO CÁO KHOA HỌC (SCIENTIFIC PAPER OUTLINE - 6-8 TRANG)

Báo cáo khoa học được thiết kế chuẩn cấu trúc định dạng IEEE / ICLR:
1. **Abstract:** Tóm tắt mục tiêu nghiên cứu xây dựng LLM 30M từ con số 0; các đóng góp chính về Weight Tying, RoPE, Dynamic KV Cache, LoRA PEFT, căn chỉnh DPO trên tài nguyên hạn chế, và hệ thống Two-Tier Guardrails.
2. **Introduction:** Đặt vấn đề bài toán huấn luyện mô hình ngôn ngữ nhỏ (SLM) hiệu quả trên tài nguyên thấp (1 GPU Kaggle); thách thức về năng lực suy luận và an toàn.
3. **Methodology:**
   - Kiến trúc mạng: Transformer Decoder-Only, SwiGLU, RMSNorm, Weight Tying ($W_{\text{head}} = W_{\text{embed}}^T$).
   - Dynamic KV Cache: Tăng tốc giải mã autoregressive $O(1)$ mỗi bước sinh mới.
   - Huấn luyện thích ứng hiệu quả tham số (LoRA): Công thức toán học $\Delta W = \frac{\alpha}{r} B \cdot A$.
   - Căn chỉnh sở thích trực tiếp (DPO): Tối ưu hóa hàm mục tiêu DPO Loss mà không cần mạng Reward Model phụ trợ cồng kềnh.
   - Hệ thống Guardrails 2 tầng: Proactive Inbound Defense & Reactive Outbound Filtering.
4. **Experimental Setup:** Mô tả tập dữ liệu (TinyStories, Databricks Dolly-15k, Anthropic HH-RLHF), Tokenizer BPE 8,192 tokens, siêu tham số và môi trường huấn luyện.
5. **Results & Benchmark:** Bảng so sánh định lượng tốc độ KV Cache, đường cong hội tụ DPO Loss, Implicit Reward Margin ($+0.056$), và bảng điểm MT-Bench / ToxiGen.
6. **Error Analysis:** Mổ xẻ 5 ca thất bại thực tế (suy sụp lặp từ, over-refusal, tấn công unicode ẩn, lỗi BPE phân mảnh, và lỗ hổng jailbreak).
7. **Ethics, Limitations & Conclusion:** Giới hạn của mô hình 30M, kết luận và hướng phát triển tiếp theo.
