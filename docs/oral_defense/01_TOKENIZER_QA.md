# Giai đoạn 1: Tokenizer – Byte-Fallback BPE (Oral Defense Q&A)

## Mục tiêu & Tóm tắt Pipeline
Giai đoạn 1 xây dựng bộ tách từ **Byte-Fallback BPE** (`BytePairTokenizer`) từ số 0 bằng Python thuần, không phụ thuộc thư viện `tiktoken` hay `tokenizers` của HuggingFace.
- **Không gian từ điển:** $|V| = 8{,}192$ tokens (`0..4`: 5 Special Tokens, `5..260`: 256 Raw Bytes, `261..8191`: 7,931 Merge Tokens).
- **Tiền phân tách:** Regex chuẩn GPT-4/LLaMA-3 hỗ trợ Unicode properties (`\p{L}`, `\p{N}`).
- **Tối ưu huấn luyện:** Sử dụng `word_counts` kết hợp **Inverted Index** (`where_pair`) để cập nhật cục bộ thay vì duyệt lại toàn bộ corpus.
- **Dữ liệu:** TinyStories (500,000 truyện: 475,000 train / 25,000 val, seed=42) $\rightarrow$ `train.bin` (192.4 MB, 100.9M tokens) và `val.bin` (10.2 MB, 5.3M tokens), lưu dưới dạng `uint16`.

---

### Câu 1. Byte-Fallback BPE là gì và giải quyết vấn đề gì so với Word-level hoặc BPE truyền thống?

**Mức độ:** Cơ bản.

**Mục tiêu kiểm tra:** Hiểu bản chất của cơ chế Byte-Fallback và lý do tồn tại trong LLM hiện đại.

**Trả lời:**
- **Trả lời trực tiếp:** Byte-Fallback BPE là biến thể của thuật toán Byte-Pair Encoding hoạt động trên cấp độ byte UTF-8 (0–255) thay vì ký tự Unicode thô, đảm bảo **mọi chuỗi văn bản bất kỳ đều mã hóa được mà không bao giờ gặp lỗi Out-Of-Vocabulary (OOV / `<unk>`)**.
- **Giải thích bản chất:**
  - Word-level tokenizer có kích thước từ điển khổng lồ và không xử lý được từ mới/từ sai chính tả.
  - Character-level BPE truyền thống vẫn có thể gặp `<unk>` nếu xuất hiện ký tự Unicode hiếm (emoji, ký tự toán học, ngôn ngữ khác) không có trong tập train.
  - Byte-Fallback BPE khởi tạo 256 token cơ bản tương ứng với 256 giá trị byte (`0x00` đến `0xFF`). Mọi ký tự UTF-8 đều phân rã thành 1–4 byte, nên luôn nằm trong từ điển.
- **Liên hệ implementation:** Trong [src/tokenizer/bpe.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/tokenizer/bpe.py#L81-L97), hàm `_init_base_vocab()` đăng ký 5 special tokens ở ID `0..4`, sau đó đăng ký 256 raw bytes ở ID `5..260` (`BYTE_OFFSET = 5`).

**Liên hệ implementation:** `BytePairTokenizer._init_base_vocab()` trong [src/tokenizer/bpe.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/tokenizer/bpe.py).

**Phản biện sâu hơn:** Dù không bao giờ OOV, nhưng nếu gặp văn bản ngoài phân phối huấn luyện (như tiếng Việt có dấu khi train trên TinyStories tiếng Anh), nhiều ký tự sẽ bị tách thành từng raw byte riêng lẻ, làm tăng mạnh độ dài chuỗi (fertility cao).

**Câu hỏi tiếp nối:** Nếu một ký tự tiếng Việt như `"ệ"` (3 bytes UTF-8) không xuất hiện trong tập train, tokenizer sẽ xử lý thế nào khi `encode` và `decode`? (Gợi ý: `encode` tách thành 3 byte IDs trong khoảng `5..260`; `decode` ghép lại thành bytes và gọi `.decode("utf-8", errors="replace")`).

---

### Câu 2. Tại sao phải khóa cứng ID của 5 Special Tokens từ 0 đến 4 ngay từ đầu?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu sự phụ thuộc giữa Tokenizer với các tầng SFT, DPO và Inference.

**Trả lời:**
- **Trả lời trực tiếp:** Việc khóa cứng ID (`<|pad|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|user|>=3`, `<|assistant|>=4`) giúp các module phía sau (DataLoader, Loss Masking, Chat Template, Sampler) tham chiếu trực tiếp bằng hằng số mà không phụ thuộc vào thứ tự merge ngẫu nhiên của corpus.
- **Giải thích bản chất:**
  - `PAD_ID = 0` và `EOS_ID = 2` được dùng làm điều kiện dừng khi sinh văn bản (`generate()`) và xử lý padding.
  - `USER_ID = 3` và `ASSISTANT_ID = 4` định hình cấu trúc `<|user|>{prompt}<|assistant|>{response}<|eos|>` trong SFT.
  - Nếu special tokens được thêm sau khi train BPE, hoặc ID thay đổi giữa các lần train, toàn bộ logic mask và checkpoint sẽ bị lệch.

**Liên hệ implementation:** [src/tokenizer/special_tokens.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/tokenizer/special_tokens.py#L20-L42) định nghĩa `SPECIAL_TOKENS_MAP` và các hằng số `PAD_ID`, `BOS_ID`, `EOS_ID`, `USER_ID`, `ASSISTANT_ID`.

**Phản biện sâu hơn:** Trong SFT (`src/alignment/sft_dataset.py`), loss masking sử dụng `ignore_index = -100` thay vì `PAD_ID = 0`, vì `PAD_ID = 0` vẫn có thể gây nhầm lẫn nếu không tách biệt rõ giữa padding và token hợp lệ.

**Câu hỏi tiếp nối:** Điều gì xảy ra nếu trong văn bản người dùng nhập vào có chứa chuỗi văn bản thuần `"<|eos|>"`? Tokenizer có tách nó thành Special Token ID `2` không? (Gợi ý: Kiểm tra cơ chế `_get_special_tokens_regex()` trong `bpe.py`).

---

### Câu 3. Giải thích cơ chế tiền phân tách Regex GPT-4 và tại sao không chạy BPE trực tiếp trên toàn bộ chuỗi văn bản?

**Mức độ:** Trung bình (Hiểu sâu & vận dụng).

**Mục tiêu kiểm tra:** Hiểu vai trò của pre-tokenization trong việc ngăn merge xuyên ranh giới từ/dấu câu.

**Trả lời:**
- **Trả lời trực tiếp:** Regex GPT-4 (`GPT4_SPLIT_PATTERN`) chia văn bản thành các đoạn nhỏ (từ, số 1–3 chữ số, dấu câu, khoảng trắng, viết tắt `'s`, `'t`, `'ll`, ...) **trước khi** chạy BPE, nhằm ngăn thuật toán BPE ghép nhầm dấu câu hoặc khoảng trắng vào giữa các từ.
- **Giải thích bản chất:**
  - Nếu chạy BPE trực tiếp trên cả câu, các cặp như `"dog."` và `"dog!"` và `"dog "` sẽ bị học thành các token khác nhau, gây lãng phí vocabulary và giảm khả năng tổng quát hóa.
  - Regex sử dụng `\p{L}` (chữ cái Unicode) và `\p{N}{1,3}` (nhóm tối đa 3 chữ số) giúp tách số thành các cụm nhỏ nhất quán, hỗ trợ mô hình học toán/số học tốt hơn.

**Liên hệ implementation:** `GPT4_SPLIT_PATTERN` trong [src/tokenizer/bpe.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/tokenizer/bpe.py#L36-L37) dùng thư viện `regex` (không phải `re` chuẩn của Python vì `re` không hỗ trợ `\p{L}`).

**Phản biện sâu hơn:** Việc tách `\p{N}{1,3}` ép mọi số dài phải chia thành nhóm 3 chữ số. Điều này tốt cho số lớn nhưng có thể làm tăng độ dài chuỗi nếu dữ liệu chứa nhiều ID hoặc mã số dài.

**Câu hỏi tiếp nối:** Tại sao phải dùng thư viện `regex` bên ngoài thay vì module `re` có sẵn của Python?

---

### Câu 4. Tại sao chọn `vocab_size = 8,192` (7,931 merges) thay vì 32,000 hoặc 50,257 (GPT-2)? Có ablation nào chứng minh không?

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Đánh giá khả năng bảo vệ hyperparameter dựa trên trade-off kiến trúc và nhận diện điểm chưa có ablation.

**Trả lời:**
- **Trả lời trực tiếp:** `vocab_size = 8,192` ($2^{13}$) được chọn để cân bằng giữa **tỷ lệ tham số Embedding** và **độ dài chuỗi** cho một mô hình nhỏ (29.89M tham số) train trên tập TinyStories.
- **Cơ sở tính toán thực tế:**
  - Với $d_{\text{model}} = 512$ và Weight Tying, ma trận Embedding chiếm $8{,}192 \times 512 = 4{,}194{,}304 \approx 4.19\text{M}$ tham số (~14.0% tổng 29.89M tham số).
  - Nếu dùng vocab GPT-2 ($50{,}257$), chỉ riêng Embedding đã chiếm $50{,}257 \times 512 \approx 25.73\text{M}$ tham số — gần bằng toàn bộ mô hình hiện tại, gây lãng phí dung lượng cho các token hiếm không xuất hiện trong TinyStories.
  - Ngoài ra, $8{,}192 < 65{,}535$ nên toàn bộ token ID lưu vừa vặn trong kiểu `uint16` (2 bytes/token), giúp `train.bin` (100.9M tokens) chỉ nặng **192.4 MB**.
- **Trung thực về bằng chứng:** Repository **chưa có thí nghiệm ablation** so sánh trực tiếp hiệu năng/loss giữa `vocab_size = 4096`, `8192`, và `16384`. Đây là quyết định thiết kế dựa trên quy mô mô hình và tài nguyên.

**Liên hệ implementation:** [src/config.py](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/src/config.py#L16), [checkpoints/Tokenizer/metadata.json](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/checkpoints/Tokenizer/metadata.json), và [docs/report/sections/03_methodology.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/sections/03_methodology.tex#L15-L20).

**Phản biện sâu hơn:** Trong [docs/report/sections/06_error_analysis.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/sections/06_error_analysis.tex#L34), báo cáo thừa nhận vocab 8K kết hợp với việc chỉ train trên TinyStories (tiếng Anh) khiến tiếng Việt bị tách vụn (fertility cao), ảnh hưởng đến chất lượng sinh đa ngữ.

**Câu hỏi tiếp nối:** Nếu tăng `vocab_size` lên 32,000 nhưng giữ nguyên `d_model = 512` và ngân sách VRAM, chúng ta phải đánh đổi điều gì ở các tầng Transformer?

---

### Câu 5. Thuật toán Inverted Index trong `bpe.py` hoạt động thế nào và giảm độ phức tạp ra sao?

**Mức độ:** Nâng cao & Phản biện.

**Mục tiêu kiểm tra:** Hiểu chi tiết tối ưu hóa thuật toán huấn luyện BPE trong code.

**Trả lời:**
- **Trả lời trực tiếp:** Thay vì duyệt lại toàn bộ corpus sau mỗi lần merge (độ phức tạp $O(M \times N)$ với $M = 7{,}931$ merges và $N$ là tổng số token), thuật toán xây dựng `word_counts` (tần suất từ duy nhất) và `where_pair` (Inverted Index ánh xạ mỗi cặp `(id1, id2)` tới tập các từ chứa cặp đó).
- **Giải thích bản chất:**
  1. Tiền phân tách corpus thành các từ duy nhất kèm tần suất (`word_counts`).
  2. Đếm tần suất cặp (`pair_counts`) và ghi nhận vị trí xuất hiện (`where_pair`).
  3. Tại mỗi bước merge: chọn cặp có tần suất cao nhất, chỉ lấy danh sách từ từ `where_pair[best_pair]` để thay thế cặp đó và cập nhật lại `pair_counts` cục bộ cho các từ bị ảnh hưởng.
- **Liên hệ báo cáo IEEE:** Được trình bày tại Mục 3.1.3 của [docs/report/sections/03_methodology.tex](file:///e:/Python/DUT_AI/A-Module%20LLM/Prj_LLM/docs/report/sections/03_methodology.tex#L30-L36).

**Phản biện sâu hơn:** Nếu không dùng Inverted Index, việc train 7,931 merges trên 475,000 truyện TinyStories (~100M tokens) bằng Python thuần sẽ mất hàng giờ hoặc không thể chạy nổi trong giới hạn phiên Kaggle.

**Câu hỏi tiếp nối:** Tại sao hàm `get_fingerprint()` lại băm SHA-256 trên cả regex pattern, special tokens, vocab và merges theo thứ tự rank? Nếu đổi thứ tự merge của 2 cặp có cùng tần suất thì `encode()` có thay đổi không?

---

### Câu 6. (Đánh đố) Nếu ta thay đổi một ký tự trong `GPT4_SPLIT_PATTERN` hoặc đổi thứ tự `merges` nhưng giữ nguyên `vocab.json`, chuyện gì sẽ xảy ra với mô hình đã pre-train?

**Mức độ:** Đánh đố.

**Mục tiêu kiểm tra:** Kiểm tra sự hiểu biết về tính nhất quán (integrity) giữa Tokenizer và Embedding weights.

**Trả lời:**
- **Trả lời trực tiếp:** Mô hình sẽ bị **sụp đổ hoàn toàn về mặt ngữ nghĩa (semantic mismatch)** dù không báo lỗi runtime, vì cùng một chuỗi văn bản có thể bị tách thành chuỗi token ID khác nhau, không khớp với các vector đã học trong `tok_embeddings`.
- **Giải thích bản chất:**
  - BPE `encode()` áp dụng các quy tắc merge theo **thứ tự rank** (từ ID 261 đến 8191). Đổi thứ tự merge làm thay đổi cây phân tách subword.
  - Đó là lý do `get_fingerprint()` trong `bpe.py` băm SHA-256 toàn bộ: regex pattern + special tokens + vocab + merges theo thứ tự. Trong `checkpoints/Tokenizer/metadata.json`, fingerprint được khóa cứng là `b8fc079735666d40941eadecf1d0ddf6b3c4c44b43aba1600cac6f447f9418ad`.

**Phản biện sâu hơn:** Trong thực tế, nếu chỉ kiểm tra `vocab_size == 8192` mà không kiểm tra `fingerprint`, người dùng có thể nạp nhầm tokenizer khác phiên bản và nhận về output vô nghĩa.

**Câu hỏi tiếp nối:** Làm thế nào để phát hiện sớm lỗi này trong pipeline? (Gợi ý: So sánh `tokenizer.get_fingerprint()` với `metadata.json` khi load checkpoint).
