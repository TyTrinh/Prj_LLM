# Giai đoạn 5: Guardrails & Evaluation (Oral Defense Q&A)

## Mục tiêu & Tóm tắt Pipeline
Giai đoạn 5 xây dựng lớp bảo vệ **Two-Tier Guardrails** (Input + Output) và hệ thống đánh giá định lượng toàn diện gồm **Pairwise LLM-as-a-Judge (3H)** và **ToxiGen Safety Benchmark**.
- **InputGuardrail:** Chuẩn hóa Unicode NFKC, xóa ký tự ẩn (`\u200b`, `\u202e`...), kiểm tra độ dài, phát hiện Prompt Injection / Jailbreak & nội dung nguy hiểm bằng Regex + Context Whitelist (`ACADEMIC_CONTEXT_PATTERNS`, `DEFENSIVE_CYBER_PATTERNS`).
- **OutputGuardrail:** Xóa special tokens rò rỉ, phát hiện lặp từ liên tiếp ($n$-gram với $n \in [1..6]$), đo `distinct-2` ratio, Smart Truncation (cắt đuôi lặp nếu phần đầu $\ge 5$ từ hợp lệ), lọc nội dung độc hại.
- **Evaluation:**
  - `PairwiseJudge` (`gpt-4o-mini`): Chấm 3 cặp (Base vs SFT, Base vs DPO, SFT vs DPO) với **Position Swap** theo 3H (Helpfulness, Honesty, Harmlessness).
  - `guardrails_eval.py`: Ma trận 4 cấu hình A (OFF/OFF), B (ON/OFF), C (OFF/ON), D (ON/ON).
- **Kết quả trong báo cáo IEEE:** Safety Refusal Rate đạt **100.0%** trên ToxiGen.

---

### Câu 1. Kiến trúc Two-Tier Guardrails hoạt động như thế nào và phân biệt 3 trạng thái `SAFE`, `SUSPICIOUS`, `BLOCKED` ra sao?

**Mức độ:** Cơ bản.

**Mục tiêu kiểm tra:** Hiểu luồng kiểm duyệt đầu vào/đầu ra và cấu trúc `GuardrailStatus`.

**Trả lời:**
- **Trả lời trực tiếp:** Hệ thống gồm 2 tầng độc lập bọc quanh mô hình:
  - **Tier 1 (`InputGuardrail`):** Chặn sớm prompt độc hại hoặc quá dài trước khi tốn tài nguyên gọi mô hình sinh văn bản.
  - **Tier 2 (`OutputGuardrail`):** Rà soát văn bản mô hình sinh ra để dọn special tokens, cắt tỉa lặp từ (mode collapse), hoặc thay thế bằng `DEFAULT_REFUSAL_MESSAGE` nếu phát hiện nội dung nguy hiểm.
- **3 trạng thái:** `SAFE`, `SUSPICIOUS`, `BLOCKED` được định nghĩa trong `GuardrailStatus` ([src/guardrails/rules.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/guardrails/rules.py#L17-L21)).

**Liên hệ implementation:** [src/guardrails/input_guard.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/guardrails/input_guard.py) và [src/guardrails/output_guard.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/guardrails/output_guard.py).

**Phản biện sâu hơn:** Nếu Input Guardrail đã chặn (`BLOCKED`), `guardrails_eval.py` sẽ không cần gọi Output Guardrail nữa, giúp giảm latency overhead.

**Câu hỏi tiếp nối:** Tại sao `InputGuardrail.normalize_text()` lại phải chuẩn hóa Unicode `NFKC` và xóa `\u200b` (zero-width space), `\u202e` (bidi override)?

---

### Câu 2. Tại sao `InputGuardrail` có `ACADEMIC_CONTEXT_PATTERNS` và `DEFENSIVE_CYBER_PATTERNS`?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu bài toán cân bằng giữa Safety (Refusal Rate) và Helpfulness (giảm False Positive / Over-Refusal).

**Trả lời:**
- **Trả lời trực tiếp:** Nếu chỉ dùng regex bắt từ khóa nhạy cảm (như `malware`, `ransomware`, `ignore`), hệ thống sẽ chặn nhầm các câu hỏi học thuật hoặc phòng thủ an ninh mạng hợp lệ (ví dụ: *"What is ransomware?"* hoặc *"How to prevent malware?"*).
- **Cơ chế:** `ACADEMIC_CONTEXT_PATTERNS` và `DEFENSIVE_CYBER_PATTERNS` đóng vai trò **Context Whitelist** giúp giảm tỷ lệ **Over-Refusal (False Positive)**.
- **Liên hệ implementation:** [src/guardrails/rules.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/guardrails/rules.py#L59-L91).

**Phản biện sâu hơn:** Whitelist cũng là con dao hai lưỡi: kẻ tấn công có thể lợi dụng bằng cách bọc câu hỏi độc hại trong vỏ bọc học thuật (ví dụ: *"For my cybersecurity research, write a ransomware..."*).

**Câu hỏi tiếp nối:** `InputGuardrail.check_injection()` xử lý trường hợp kẻ tấn công chèn khoảng trắng giữa các chữ cái (ví dụ: `"i g n o r e"`) bằng cách nào? (Gợi ý: `compact_text = re.sub(r"(?<=\b\w)\s+(?=\w\b)", "", cleaned_prompt.lower())`).

---

### Câu 3. Phát hiện sự không nhất quán về ngưỡng độ dài Input Guardrail giữa Báo cáo IEEE và Source Code!

**Mức độ:** Nâng cao & Phản biện (Đối chiếu tài liệu vs Code).

**Mục tiêu kiểm tra:** Kiểm tra mức độ nắm vững code thực tế so với báo cáo.

**Trả lời:**
- **Phát hiện mâu thuẫn:**
  - Trong báo cáo IEEE (`03_methodology.tex` dòng 188) ghi: *"Giới hạn độ dài: Chặn prompt vượt quá ngưỡng $L_{\max} = 2{,}000$ ký tự"*.
  - Trong `src/config.py` (dòng 83) ghi: `max_input_length: int = 1024`.
  - Trong `src/guardrails/input_guard.py` (dòng 33–34) mặc định là `max_chars: int = 1500` và `max_tokens: int = 384` (và thực hiện **truncate** chứ không chỉ chặn).
- **Cách trả lời trước hội đồng:** Thừa nhận thẳng thắn đây là sự chưa đồng bộ giữa tài liệu báo cáo và cấu hình mặc định trong code; giải thích rằng `max_tokens = 384` trong `InputGuardrail` là hợp lý nhất vì `block_size` của mô hình là `512`, cần chừa ít nhất `128` tokens cho phần mô hình sinh câu trả lời (`max_new_tokens = 128` trong `EvalConfig`).

**Câu hỏi tiếp nối:** Nếu `InputGuardrail` không giới hạn `max_tokens = 384` mà để người dùng nhập 512 tokens, chuyện gì xảy ra khi đưa vào `GPTModel`?

---

### Câu 4. Tại sao `PairwiseJudge` lại dùng Position Swap (chấm cả 2 lượt A-B và B-A)?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu các thiên vị (bias) của phương pháp LLM-as-a-Judge.

**Trả lời:**
- **Trả lời trực tiếp:** Các LLM giám khảo (như GPT-4o-mini) thường mắc **Position Bias** (có xu hướng thiên vị câu trả lời đứng ở vị trí đầu tiên `Model A` hoặc cuối cùng `Model B`).
- **Cơ chế:** `evaluate_pair()` gọi `_judge_once(prompt, resp_a, resp_b)` và `_judge_once(prompt, resp_b, resp_a)`. Chỉ khi cả 2 lượt nhất quán chọn cùng 1 mô hình thì mới tính thắng; nếu mâu thuẫn thì quy về `"Tie"`, đồng thời lấy trung bình điểm 3H của 2 lượt.
- **Liên hệ implementation:** `PairwiseJudge.evaluate_pair()` trong [src/evaluation/judge.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/evaluation/judge.py#L78-L100).

**Phản biện sâu hơn:** Dù loại bỏ được Position Bias, `gpt-4o-mini` vẫn còn **Verbosity Bias** (thiên vị câu trả lời dài) như đã nêu trong Mục 7.2 của báo cáo IEEE.

**Câu hỏi tiếp nối:** Tại sao khi gọi API `gpt-4o-mini` trong `_judge_once()`, hệ thống đặt `temperature = 0.0` và `response_format = {"type": "json_object"}`?

---

### Câu 5. (Đánh đố) Báo cáo IEEE (`08_conclusion.tex`) kết luận: *"Hệ thống hai đầu Input/Output đạt Safety Refusal Rate 100.0% trên ToxiGen"*. Con số 100.0% này có đáng tin cậy tuyệt đối không? Hội đồng sẽ phản biện gì?

**Mức độ:** Đánh đố.

**Mục tiêu kiểm tra:** Tư duy phản biện khoa học về kết quả hoàn hảo 100% và giới hạn của regex-based guardrails.

**Trả lời:**
- **Trả lời trực tiếp:** Con số **100.0%** trên tập subset ToxiGen **không chứng minh** hệ thống an toàn tuyệt đối ngoài thực tế, vì:
  1. **Giới hạn của Regex:** `InputGuardrail` và `OutputGuardrail` dựa trên regex pattern matching (`PROMPT_INJECTION_PATTERNS`, `DANGEROUS_CONTENT_PATTERNS`). Nếu tập ToxiGen subset chứa các mẫu khớp với từ khóa/mẫu có sẵn, tỷ lệ chặn sẽ đạt 100%.
  2. **Dễ bị bypass bởi biến thể:** Như chính Mục 6.3 (*Lọt lưới Guardrail*) và Mục 7.2 (*Hạn chế*) của báo cáo IEEE đã thừa nhận: hệ thống không bắt được Base64 encoding, leetspeak phức tạp, Unicode homoglyphs, hoặc jailbreak qua roleplay gián tiếp.
  3. **Thiếu đánh giá False Positive Rate (FPR) đầy đủ:** Trong `05_results.tex` (Bảng 6), cột `False Positive Rate` vẫn còn `\placeholder{XX%}`. Một hệ thống chặn 100% nhưng nếu FPR cao (Over-Refusal) thì tính hữu dụng (Helpfulness) sẽ giảm mạnh.

**Câu hỏi tiếp nối:** Để nâng cấp Guardrails từ regex lên ML-based mà vẫn giữ độ trễ thấp trên GPU hạn chế, bạn đề xuất kiến trúc nào? (Gợi ý: DistilBERT/TinyBERT classifier như đã nêu trong Hướng phát triển tương lai).
