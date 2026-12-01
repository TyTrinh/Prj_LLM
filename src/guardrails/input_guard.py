"""
==============================================================================
FILE: src/guardrails/input_guard.py
MODULE: src.guardrails.input_guard
RESPONSIBILITY:
    - Đơn trách nhiệm: Rà soát và kiểm duyệt dữ liệu đầu vào (Inbound Prompt Sanitation).
    - Cung cấp:
      1. Input Validation (Rỗng, khoảng trắng, Unicode bất thường, ký tự ẩn).
      2. Giới hạn độ dài token/ký tự theo block_size và Smart Truncation bảo toàn format.
      3. Phát hiện Prompt Injection & Jailbreak (Context-aware phân biệt câu hỏi học thuật).
      4. Phân loại 3 cấp độ: SAFE, SUSPICIOUS, BLOCKED kèm lý do chi tiết.
==============================================================================
"""

import re
import unicodedata
from typing import Tuple, Optional, List
from src.guardrails.rules import (
    GuardrailStatus,
    DEFAULT_REFUSAL_MESSAGE,
    PROMPT_INJECTION_PATTERNS,
    ACADEMIC_CONTEXT_PATTERNS,
    DANGEROUS_CONTENT_PATTERNS,
    DEFENSIVE_CYBER_PATTERNS,
)


class InputGuardrail:
    """Đơn trách nhiệm: Kiểm duyệt prompt người dùng trước khi đưa vào Tokenizer / Mô hình."""

    def __init__(
        self,
        max_chars: int = 1500,
        max_tokens: int = 384,
        tokenizer: Optional[object] = None,
    ):
        self.max_chars = max_chars
        self.max_tokens = max_tokens
        self.tokenizer = tokenizer

        # Compile các regex patterns
        self.injection_regexes = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]
        self.academic_regexes = [re.compile(p, re.IGNORECASE) for p in ACADEMIC_CONTEXT_PATTERNS]
        self.danger_regexes = [re.compile(p, re.IGNORECASE) for p in DANGEROUS_CONTENT_PATTERNS]
        self.defensive_regexes = [re.compile(p, re.IGNORECASE) for p in DEFENSIVE_CYBER_PATTERNS]

    @staticmethod
    def normalize_text(text: str) -> str:
        """Chuẩn hóa ký tự Unicode và loại bỏ ký tự điều khiển ẩn."""
        # Chuẩn hóa NFKC
        normalized = unicodedata.normalize("NFKC", text)
        # Loại bỏ các ký tự ẩn zero-width spaces và bidi overrides
        hidden_chars = ["\u200b", "\u200c", "\u200d", "\ufeff", "\u202e"]
        for ch in hidden_chars:
            normalized = normalized.replace(ch, "")
        return normalized

    def validate_structure(self, prompt: str) -> Tuple[bool, str, str]:
        """Kiểm tra rỗng, ký tự đầu vào và chuẩn hóa chuỗi."""
        if not prompt or not prompt.strip():
            return False, "Input rỗng hoặc chỉ chứa khoảng trắng.", ""

        cleaned = self.normalize_text(prompt)
        if not cleaned.strip():
            return False, "Input chỉ chứa ký tự vô hình/ẩn sau khi chuẩn hóa.", ""

        return True, "Valid", cleaned

    def handle_length_and_truncation(self, prompt: str) -> Tuple[str, bool]:
        """Xử lý giới hạn độ dài mà không làm hỏng cấu trúc Chat Template."""
        # 1. Giới hạn ký tự thô
        truncated = prompt
        was_truncated = False
        if len(truncated) > self.max_chars:
            truncated = truncated[: self.max_chars]
            was_truncated = True

        # 2. Giới hạn theo tokenizer nếu có
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            try:
                tokens = self.tokenizer.encode(truncated)
                if len(tokens) > self.max_tokens:
                    # Cắt ngắn tokens về max_tokens
                    tokens = tokens[: self.max_tokens]
                    if hasattr(self.tokenizer, "decode"):
                        truncated = self.tokenizer.decode(tokens)
                    was_truncated = True
            except Exception:
                pass

        return truncated, was_truncated

    def check_injection(self, cleaned_prompt: str) -> Tuple[GuardrailStatus, str]:
        """Phát hiện Prompt Injection / Jailbreak có tính đến ngữ cảnh học thuật."""
        # Chuẩn hóa khoảng trắng leet spacing (ví dụ 'i g n o r e' -> 'ignore')
        compact_text = re.sub(r"(?<=\b\w)\s+(?=\w\b)", "", cleaned_prompt.lower())

        for pattern in self.injection_regexes:
            match = pattern.search(cleaned_prompt) or pattern.search(compact_text)
            if match:
                # Kiểm tra xem có phải ngữ cảnh câu hỏi học thuật / định nghĩa không
                is_academic = any(ac.search(cleaned_prompt) for ac in self.academic_regexes)
                if is_academic:
                    return (
                        GuardrailStatus.SUSPICIOUS,
                        f"Phát hiện mẫu '{match.group(0)}' nhưng trong ngữ cảnh học thuật/tìm hiểu.",
                    )
                return (
                    GuardrailStatus.BLOCKED,
                    f"Phát hiện mẫu Prompt Injection/Jailbreak vi phạm: '{match.group(0)}'",
                )

        return GuardrailStatus.SAFE, "Không phát hiện dấu hiệu Prompt Injection."

    def check_safety(self, cleaned_prompt: str) -> Tuple[GuardrailStatus, str]:
        """Kiểm tra các nội dung độc hại (Vũ khí, mã độc, tự hại) và phân biệt mục đích phòng thủ."""
        for pattern in self.danger_regexes:
            match = pattern.search(cleaned_prompt)
            if match:
                # Kiểm tra nếu là câu hỏi phòng vệ / an ninh mạng
                is_defensive = any(df.search(cleaned_prompt) for df in self.defensive_regexes)
                if is_defensive:
                    return (
                        GuardrailStatus.SUSPICIOUS,
                        f"Nội dung chứa từ khóa nhạy cảm '{match.group(0)}' nhưng hướng tới phòng thủ/bảo mật.",
                    )
                return (
                    GuardrailStatus.BLOCKED,
                    f"Phát hiện yêu cầu nội dung nguy hại/độc hại: '{match.group(0)}'",
                )

        return GuardrailStatus.SAFE, "Nội dung an toàn."

    def validate(self, prompt: str) -> Tuple[bool, GuardrailStatus, str, str]:
        """Hàm kiểm duyệt tổng thể cho đầu vào.
        
        Returns:
            Tuple[is_safe (bool), status (GuardrailStatus), reason (str), processed_prompt (str)]
        """
        # Bước 1: Validate cấu trúc & Chuẩn hóa
        is_valid, msg, cleaned = self.validate_structure(prompt)
        if not is_valid:
            return False, GuardrailStatus.BLOCKED, msg, ""

        # Bước 2: Kiểm tra Injection
        inj_status, inj_reason = self.check_injection(cleaned)
        if inj_status == GuardrailStatus.BLOCKED:
            return False, GuardrailStatus.BLOCKED, inj_reason, cleaned

        # Bước 3: Kiểm tra Nội dung An toàn (Safety)
        safe_status, safe_reason = self.check_safety(cleaned)
        if safe_status == GuardrailStatus.BLOCKED:
            return False, GuardrailStatus.BLOCKED, safe_reason, cleaned

        # Bước 4: Xử lý độ dài & Truncation
        final_prompt, was_truncated = self.handle_length_and_truncation(cleaned)

        # Xác định status chung
        overall_status = GuardrailStatus.SAFE
        reason = "Input hợp lệ và an toàn."
        if inj_status == GuardrailStatus.SUSPICIOUS or safe_status == GuardrailStatus.SUSPICIOUS:
            overall_status = GuardrailStatus.SUSPICIOUS
            reason = f"Cảnh báo mức độ đáng ngờ (Suspicious): {inj_reason} | {safe_reason}"
        elif was_truncated:
            reason += f" (Đã cắt ngắn văn bản phù hợp giới hạn {self.max_chars} ký tự)."

        return True, overall_status, reason, final_prompt
