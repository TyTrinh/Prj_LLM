# Giai đoạn 4: DPO + LoRA – Direct Preference Optimization (Oral Defense Q&A)

## Mục tiêu & Tóm tắt Pipeline
Giai đoạn 4 căn chỉnh (align) mô hình SFT theo sở thích con người (Helpfulness & Harmlessness) bằng thuật toán **Direct Preference Optimization (DPO)** trên tập **Anthropic HH-RLHF**, không cần huấn luyện Reward Model riêng biệt hay dùng PPO.
- **Cấu hình (`DPOConfig`):** $\beta = 0.1$, `learning_rate = 1e-5`, `batch_size = 8`, `gradient_accumulation_steps = 2` (Effective BS = 16), `max_prompt_length = 256`, `max_response_length = 256`, `length_normalization = True`, `epochs = 3`.
- **Cải tiến kỹ thuật:**
  1. **Length Normalization:** Chia trung bình log-probability theo số token response để chống Length Bias.
  2. **Tiết kiệm 50% VRAM:** Dùng duy nhất 1 mô hình với công tắc `set_lora_enabled(False)` (tính $\pi_{\text{ref}}$) và `set_lora_enabled(True)` (tính $\pi_\theta$).
- **Kết quả thực nghiệm:** Win-rate **50.0%** so với SFT trên MT-Bench (đánh giá bởi GPT-4o-mini).

---

### Câu 1. DPO là gì và khác biệt cốt lõi với RLHF (PPO) ở điểm nào?

**Mức độ:** Cơ bản.

**Mục tiêu kiểm tra:** Hiểu lý do chọn DPO thay vì PPO trong đồ án.

**Trả lời:**
- **Trả lời trực tiếp:** DPO (Rafailov et al., 2023) tối ưu trực tiếp Policy Model $\pi_\theta$ trên dữ liệu cặp ưu tiên $(x, y_w, y_l)$ bằng hàm mất mát dạng Cross-Entropy/Binary Classification, **loại bỏ hoàn toàn** bước huấn luyện Reward Model riêng và vòng lặp Reinforcement Learning (PPO) phức tạp.
- **Giải thích bản chất:**
  - PPO đòi hỏi nạp cùng lúc 4 mô hình vào VRAM (Policy, Reference, Reward, Value/Critic) và rất nhạy cảm với hyperparameter.
  - DPO chứng minh về mặt toán học rằng hàm mục tiêu RLHF có thể quy đổi trực tiếp thành bài toán tối ưu trên $\pi_\theta$ và $\pi_{\text{ref}}$, giúp ổn định hơn và phù hợp với GPU 16GB (T4/P100 trên Kaggle).

**Liên hệ implementation:** [src/alignment/dpo_loss.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/alignment/dpo_loss.py).

**Phản biện sâu hơn:** DPO chỉ học offline trên dữ liệu có sẵn $(y_w, y_l)$, không có khả năng tự khám phá (on-policy exploration) như PPO.

**Câu hỏi tiếp nối:** Nếu không có Reward Model tường minh, làm sao ta biết mô hình DPO đang học đúng hướng trong quá trình train? (Gợi ý: Theo dõi Implicit Reward Margin $r_w - r_l$ và Preference Accuracy).

---

### Câu 2. Giải thích chi tiết công thức DPO Loss, vai trò của $\beta$ và Reference Model $\pi_{\text{ref}}$.

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu ý nghĩa từng ký hiệu trong công thức và cơ chế hoạt động của `dpo_loss()`.

**Trả lời:**
- **Công thức:**
  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$
- **Ý nghĩa từng thành phần:**
  - $y_w, y_l$: Câu trả lời được ưu tiên (chosen) và bị từ chối (rejected) ứng với prompt $x$.
  - $\pi_\theta$: Policy model đang được cập nhật (bật LoRA).
  - $\pi_{\text{ref}}$: Reference model (đóng băng, tắt LoRA), đóng vai trò "mỏ neo" giữ $\pi_\theta$ không đi quá xa phân phối ngôn ngữ đã học ở SFT (tương đương ràng buộc KL-divergence).
  - $\beta = 0.1$: Hệ số nhiệt độ kiểm soát mức độ phạt khi $\pi_\theta$ lệch khỏi $\pi_{\text{ref}}$.
- **Liên hệ implementation:** `dpo_loss()` trong [src/alignment/dpo_loss.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/alignment/dpo_loss.py#L76-L93) tính `logits = (policy_chosen_logps - policy_rejected_logps) - (ref_chosen_logps - ref_rejected_logps)` và `loss = -F.logsigmoid(beta * logits).mean()`.

**Phản biện sâu hơn:** Nếu $\beta$ quá nhỏ ($\to 0$), mô hình ít bị ràng buộc bởi $\pi_{\text{ref}}$, dễ bị reward hacking / sụp đổ ngôn ngữ. Nếu $\beta$ quá lớn, mô hình bị ghìm chặt vào $\pi_{\text{ref}}$ và không học được preference.

**Câu hỏi tiếp nối:** Tại sao trong `dpo_loss()`, `chosen_rewards` và `rejected_rewards` lại phải gọi `.detach()`?

---

### Câu 3. Giải thích cơ chế tiết kiệm 50% VRAM bằng `set_lora_enabled()` và rủi ro tiềm ẩn của nó.

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Hiểu kỹ thuật tối ưu hệ thống trong báo cáo IEEE (`03_methodology.tex` Mục 3.5.3).

**Trả lời:**
- **Trả lời trực tiếp:** Thay vì nạp 2 bản sao mô hình ($\pi_\theta$ và $\pi_{\text{ref}}$) vào GPU, hệ thống chỉ nạp **1 mô hình gốc + LoRA**:
  1. Gọi `LoRAManager.set_lora_enabled(model, False)` + `torch.no_grad()` để forward ra `ref_chosen_logps`, `ref_rejected_logps`.
  2. Gọi `LoRAManager.set_lora_enabled(model, True)` để forward ra `policy_chosen_logps`, `policy_rejected_logps` và chạy `loss.backward()`.
- **Liên hệ implementation:** `LoRALinear.forward()` trong [src/peft/lora_layer.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/peft/lora_layer.py#L68-L71).
- **Phản biện:** Cách này chỉ đúng khi **Reference Model chính là Base Model (hoặc SFT đã merge vào `base_layer`)**! Nếu SFT cũng là LoRA và chưa được `merge_and_unload()` trước khi vào DPO, thì khi tắt LoRA (`set_lora_enabled(False)`), $\pi_{\text{ref}}$ sẽ quay về **Base Model** chứ không phải **SFT Model**!

**Câu hỏi tiếp nối:** Nếu trong `scripts/train_dpo.py` quên gọi `merge_and_unload()` cho `sft_lora.pt` trước khi khởi tạo DPO LoRA, điều gì sẽ xảy ra với `ref_logps`?

---

### Câu 4. Tại sao cần cải tiến `length_normalization = True` trong `get_batch_logps()`?

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Hiểu toán học của Length Bias và tác động đến DPO.

**Trả lời:**
- **Trả lời trực tiếp:** Log-probability của một chuỗi là tổng các số âm ($\log P \le 0$). Chuỗi càng dài thì tổng $\sum_{t=1}^{|y|} \log P(y_t | y_{<t}, x)$ càng âm (giá trị tuyệt đối lớn). Do đó, nếu không chuẩn hóa độ dài, DPO có xu hướng thiên vị độ dài (Length Bias).
- **Công thức trong code:**
  $$\log P_{\text{norm}}(y|x) = \frac{1}{|y|} \sum_{t=1}^{|y|} \log P(y_t | y_{<t}, x)$$
- **Liên hệ implementation:** `get_batch_logps(..., average_log_prob=True)` trong [src/alignment/dpo_loss.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/alignment/dpo_loss.py#L57-L59).

**Phản biện sâu hơn:** Chuẩn hóa độ dài giúp công bằng giữa câu trả lời ngắn và dài, nhưng về mặt lý thuyết DPO thuần túy, nó làm thay đổi định nghĩa của implicit reward (từ tổng log-ratio sang trung bình log-ratio trên mỗi token).

**Câu hỏi tiếp nối:** Trong `get_batch_logps()`, tại sao phải dùng `.clamp(min=1.0)` cho `token_count`?

---

### Câu 5. (Đánh đố) Báo cáo IEEE (`08_conclusion.tex`) ghi: *"Mô hình sau DPO đạt Win-rate 50.0% so với SFT trên MT-Bench"*. Win-rate 50.0% có nghĩa là DPO... không hề tốt hơn SFT? Bạn bảo vệ kết quả này thế nào trước hội đồng?

**Mức độ:** Đánh đố.

**Mục tiêu kiểm tra:** Khả năng phản biện trung thực, không ngụy biện cho số liệu thực nghiệm.

**Trả lời:**
- **Trả lời trực tiếp:** Đúng — Win-rate **50.0%** trên MT-Bench (Pairwise Comparison với Position Swap) cho thấy về mặt chất lượng hội thoại tổng quát (Helpfulness/Honesty), DPO **hòa** với SFT, chưa chứng minh được sự vượt trội rõ rệt.
- **Giải thích nguyên nhân từ bằng chứng dự án:**
  1. **Năng lực nền hạn chế:** Mô hình chỉ có 29.89M tham số và context 512, khiến sự khác biệt giữa SFT và DPO trên các câu hỏi phức tạp của MT-Bench bị giới hạn bởi dung lượng mô hình (nhiều cặp có thể bị chấm "Tie" do cả hai đều trả lời yếu hoặc không nhất quán khi Position Swap).
  2. **Mục tiêu của Anthropic HH-RLHF:** Tập HH-RLHF tập trung mạnh vào **Harmlessness (an toàn/từ chối độc hại)** hơn là khả năng giải quyết tác vụ đa lĩnh vực như MT-Bench.
  3. **Cơ chế Position Swap khắt khe:** Trong [src/evaluation/judge.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/evaluation/judge.py#L89-L93), nếu 2 lượt A-B và B-A cho kết quả không nhất quán, hệ thống tự động quy về `"Tie"`.
- **Kết luận khoa học:** DPO thành công về mặt kỹ thuật (loss hội tụ, reward margin dương, không làm suy giảm năng lực SFT), nhưng để thấy bước nhảy vọt về Win-rate trên MT-Bench cần mô hình lớn hơn hoặc dữ liệu preference đúng miền hơn.

**Câu hỏi tiếp nối:** Nếu không dùng Position Swap trong `PairwiseJudge`, Win-rate có thể bị lệch như thế nào?
