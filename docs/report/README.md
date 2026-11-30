% ==============================================================================
% BÁO CÁO KHOA HỌC - CHUẨN IEEE
% Dự án: Xây dựng Mô hình Ngôn ngữ Lớn từ Số 0
%
% HƯỚNG DẪN SỬ DỤNG:
%   1. Cài đặt TeX Live hoặc MiKTeX (bao gồm gói IEEEtran, babel-vietnamese)
%   2. Mở terminal tại thư mục docs/report/
%   3. Chạy: build.bat (Windows) hoặc:
%        pdflatex main.tex
%        bibtex main
%        pdflatex main.tex
%        pdflatex main.tex
%   4. Kết quả: main.pdf
%
% CẤU TRÚC THƯ MỤC:
%   docs/report/
%   ├── main.tex                    # File chính (master document)
%   ├── references.bib              # Tài liệu tham khảo BibTeX
%   ├── build.bat                   # Script biên dịch Windows
%   ├── README.md                   # File này
%   ├── figures/                    # Thư mục chứa hình ảnh
%   │   └── (chèn hình vào đây)
%   └── sections/                   # Các phần nội dung (mỗi mục 1 file)
%       ├── 00_abstract.tex         # Tóm tắt
%       ├── 01_introduction.tex     # Giới thiệu
%       ├── 02_related_work.tex     # Các công trình liên quan
%       ├── 03_methodology.tex      # Phương pháp luận
%       ├── 04_experimental_setup.tex # Thiết lập thực nghiệm
%       ├── 05_results.tex          # Kết quả thực nghiệm
%       ├── 06_error_analysis.tex   # Phân tích lỗi
%       ├── 07_ethics_limitations.tex # Đạo đức & Hạn chế
%       └── 08_conclusion.tex       # Kết luận
%
% QUY ƯỚC:
%   - Các vị trí chưa có số liệu được đánh dấu bằng:
%     \placeholder{nội dung} → hiển thị [nội dung] màu ĐỎ
%   - Tìm kiếm tất cả placeholder: grep -rn "\\placeholder" sections/
%   - Sau khi điền số liệu xong, thay \placeholder{XX} bằng giá trị thực
%
% ==============================================================================
