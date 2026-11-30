@echo off
REM ==============================================================================
REM Script biên dịch báo cáo LaTeX (Windows)
REM Chạy: build.bat
REM Yêu cầu: pdflatex, bibtex (TeX Live / MiKTeX)
REM ==============================================================================

echo [1/4] Biên dịch lần 1 (pdflatex)...
pdflatex -interaction=nonstopmode main.tex

echo [2/4] Biên dịch tài liệu tham khảo (bibtex)...
bibtex main

echo [3/4] Biên dịch lần 2 (pdflatex - cập nhật tham chiếu)...
pdflatex -interaction=nonstopmode main.tex

echo [4/4] Biên dịch lần 3 (pdflatex - hoàn thiện)...
pdflatex -interaction=nonstopmode main.tex

echo.
echo ============================================
echo   Hoàn tất! File PDF: main.pdf
echo ============================================
echo.
pause
