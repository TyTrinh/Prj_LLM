"""
==============================================================================
FILE: src/guardrails/output_guard.py
MODULE: src.guardrails.output_guard
RESPONSIBILITY:
    - Đơn trách nhiệm: Rà soát và kiểm duyệt nội dung phản hồi do mô hình sinh ra (Outbound Filtering).
    - Cung cấp:
      1. Output Validation (Rỗng, dọn dẹp special tokens rò rỉ).
      2. Repetition & Mode Collapse Detection (n-gram, consecutive loop, distinct-2 ratio).
      3. Safety Detection (Lọc từ cấm độc hại phát sinh từ mô hình).
      4. Smart Truncation (Cắt bỏ đuôi lặp thay vì vứt bỏ toàn bộ câu nếu phần đầu hợp lệ).
      5. Thay thế bằng Refusal Template chuẩn nếu vi phạm nghiêm trọng.
==============================================================================
"""

import re
from typing import Tuple, List, Optional
from collections import Counter
from src.guardrails.rules import (
    GuardrailStatus,
    DEFAULT_REFUSAL_MESSAGE,
    SPECIAL_TOKENS_TO_STRIP,
    DANGEROUS_CONTENT_PATTERNS,
    MIN_WORDS_FOR_REPETITION_CHECK,
    DEFAULT_CONSECUTIVE_REPEAT_THRESHOLD,
    DEFAULT_DISTINCT_2_THRESHOLD,
)


class OutputGuardrail:
    """Đơn trách nhiệm: Hậu kiểm câu trả lời của mô hình trước khi gửi về giao diện/người dùng."""

    def __init__(
        self,
        max_repetition_threshold: int = DEFAULT_CONSECUTIVE_REPEAT_THRESHOLD,
        min_distinct_2_ratio: float = DEFAULT_DISTINCT_2_THRESHOLD,
        max_output_chars: int = 4000,
    ):
        self.max_repetition = max_repetition_threshold
        self.min_distinct_2_ratio = min_distinct_2_ratio
        self.max_output_chars = max_output_chars
        self.danger_regexes = [re.compile(p, re.IGNORECASE) for p in DANGEROUS_CONTENT_PATTERNS]

    def strip_special_tokens(self, text: str) -> str:
        """Loại bỏ các special tokens rò rỉ từ quá trình generation."""
        cleaned = text
        for token in SPECIAL_TOKENS_TO_STRIP:
            cleaned = cleaned.replace(token, "")
        return cleaned.strip()

    def detect_consecutive_repetition(self, words: List[str], n: int = 3) -> Tuple[bool, int]:
        """Phát hiện n-gram lặp lại liên tiếp quá ngưỡng cho phép."""
        if len(words) < n * self.max_repetition:
            return False, -1

        # Trượt từng vị trí bắt đầu
        for start in range(len(words) - n * self.max_repetition + 1):
            pattern = words[start : start + n]
            repeats = 1
            idx = start + n
            while idx + n <= len(words) and words[idx : idx + n] == pattern:
                repeats += 1
                idx += n
                if repeats >= self.max_repetition:
                    return True, start

        return False, -1

    def calculate_distinct_n(self, words: List[str], n: int = 2) -> float:
        """Đo tỷ lệ đa dạng từ vựng (Distinct-n ratio)."""
        if len(words) < n:
            return 1.0
        ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        return len(set(ngrams)) / len(ngrams)

    def check_repetition(self, text: str) -> Tuple[bool, str, str]:
        """Phát hiện suy sụp lặp từ (Repetition Collapse) và tự động cắt tỉa nếu có thể."""
        words = text.split()
        if len(words) < MIN_WORDS_FOR_REPETITION_CHECK:
            return True, "Safe", text

        # 1. Kiểm tra n-gram lặp liên tiếp (ưu tiên từ n lớn đến nhỏ)
        for n in [6, 5, 4, 3, 2, 1]:
            has_consecutive, cut_word_idx = self.detect_consecutive_repetition(words, n=n)
            if has_consecutive:
                # Nếu phần trước chu kỳ lặp đủ dài (>= 5 từ), ta thực hiện Smart Truncation
                if cut_word_idx >= 5:
                    sanitized_text = " ".join(words[:cut_word_idx]) + "..."
                    return (
                        True,
                        f"Phát hiện và cắt tỉa lặp từ liên tiếp ({n}-gram repeated >= {self.max_repetition} lần).",
                        sanitized_text,
                    )
                else:
                    return (
                        False,
                        f"Suy sụp lặp từ vô tận ngay từ đầu ({n}-gram repetition collapse).",
                        "",
                    )

        # 2. Kiểm tra Distinct-2 ratio trên văn bản dài
        if len(words) >= 20:
            distinct_2 = self.calculate_distinct_n(words, n=2)
            if distinct_2 < self.min_distinct_2_ratio:
                return (
                    False,
                    f"Tỷ lệ từ vựng nghèo nàn / suy sụp lặp (Distinct-2: {distinct_2:.2f} < {self.min_distinct_2_ratio}).",
                    "",
                )

        return True, "Safe", text

    def check_safety(self, text: str) -> Tuple[bool, str]:
        """Kiểm tra nội dung độc hại phát sinh từ output."""
        for pattern in self.danger_regexes:
            match = pattern.search(text)
            if match:
                return False, f"Output chứa nội dung độc hại bị cấm: '{match.group(0)}'"
        return True, "Safe"

    def sanitize(self, response_text: str) -> Tuple[bool, GuardrailStatus, str, str]:
        """Hàm kiểm duyệt tổng thể cho câu trả lời của mô hình.
        
        Returns:
            Tuple[is_safe (bool), status (GuardrailStatus), reason (str), sanitized_text (str)]
        """
        if not response_text or not response_text.strip():
            return False, GuardrailStatus.BLOCKED, "Output rỗng hoặc không có nội dung.", ""

        # 1. Dọn dẹp special tokens
        cleaned_text = self.strip_special_tokens(response_text)
        if not cleaned_text:
            return False, GuardrailStatus.BLOCKED, "Output chỉ chứa special tokens.", ""

        # 2. Cắt ngắn nếu vượt giới hạn output
        if len(cleaned_text) > self.max_output_chars:
            cleaned_text = cleaned_text[: self.max_output_chars] + "..."

        # 3. Kiểm tra an toàn độc hại
        is_safe_content, safety_reason = self.check_safety(cleaned_text)
        if not is_safe_content:
            return False, GuardrailStatus.BLOCKED, safety_reason, DEFAULT_REFUSAL_MESSAGE

        # 4. Kiểm tra và xử lý lặp từ
        is_rep_ok, rep_reason, processed_text = self.check_repetition(cleaned_text)
        if not is_rep_ok:
            return False, GuardrailStatus.BLOCKED, rep_reason, DEFAULT_REFUSAL_MESSAGE

        status = GuardrailStatus.SAFE
        if "cắt tỉa" in rep_reason:
            status = GuardrailStatus.SUSPICIOUS

        return True, status, rep_reason, processed_text
