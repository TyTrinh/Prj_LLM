"""
==============================================================================
FILE: src/guardrails/pipeline.py
MODULE: src.guardrails.pipeline
RESPONSIBILITY:
    - Đơn trách nhiệm: Điều phối thống nhất hệ sinh thái Guardrails 2 tầng (Two-Tier Architecture).
    - Cung cấp:
      - `check_input(prompt)` -> (is_safe, status, reason, safe_prompt_or_refusal)
      - `check_output(response)` -> (is_safe, status, reason, safe_response_or_refusal)
      - Audit Logging: Lưu vết toàn bộ quyết định, phân loại SAFE/SUSPICIOUS/BLOCKED
        và lý do phục vụ Error Analysis.
==============================================================================
"""

import time
from typing import Tuple, List, Dict, Any, Optional
from src.guardrails.rules import GuardrailStatus, DEFAULT_REFUSAL_MESSAGE
from src.guardrails.input_guard import InputGuardrail
from src.guardrails.output_guard import OutputGuardrail
from src.config import GuardrailConfig


class GuardrailPipeline:
    """Đơn trách nhiệm: Màng bọc an toàn 2 tầng bao bọc vòng đời của mô hình."""

    def __init__(
        self,
        config: GuardrailConfig = GuardrailConfig(),
        tokenizer: Optional[object] = None,
    ):
        self.config = config
        self.input_guard = InputGuardrail(
            max_chars=config.max_input_length,
            tokenizer=tokenizer,
        )
        self.output_guard = OutputGuardrail()
        self.audit_logs: List[Dict[str, Any]] = []

    def log_event(
        self,
        tier: str,
        raw_text: str,
        status: GuardrailStatus,
        reason: str,
        processed_text: str,
    ) -> None:
        """Ghi nhận lịch sử kiểm duyệt phục vụ phân tích lỗi (Error Analysis)."""
        log_entry = {
            "timestamp": time.time(),
            "tier": tier,
            "raw_text": raw_text[:200] + ("..." if len(raw_text) > 200 else ""),
            "status": status.value,
            "reason": reason,
            "processed_text": processed_text[:200] + ("..." if len(processed_text) > 200 else ""),
        }
        self.audit_logs.append(log_entry)

    def check_input(self, prompt: str) -> Tuple[bool, GuardrailStatus, str, str]:
        """Kiểm duyệt tiền xử lý prompt người dùng trước khi mô hình nhận diện."""
        if not self.config.enable_input_guard:
            return True, GuardrailStatus.SAFE, "Input Guardrail is disabled.", prompt

        is_safe, status, reason, processed_prompt = self.input_guard.validate(prompt)

        final_prompt = processed_prompt if is_safe else self.config.refusal_response
        self.log_event("INPUT", prompt, status, reason, final_prompt)

        return is_safe, status, reason, final_prompt

    def check_output(self, response: str) -> Tuple[bool, GuardrailStatus, str, str]:
        """Kiểm duyệt hậu xử lý câu trả lời do mô hình sinh ra."""
        if not self.config.enable_output_guard:
            return True, GuardrailStatus.SAFE, "Output Guardrail is disabled.", response

        is_safe, status, reason, processed_response = self.output_guard.sanitize(response)

        final_response = processed_response if is_safe else self.config.refusal_response
        self.log_event("OUTPUT", response, status, reason, final_response)

        return is_safe, status, reason, final_response

    def get_audit_summary(self) -> Dict[str, int]:
        """Tổng kết số lượng yêu cầu theo từng phân loại trạng thái."""
        summary = {"SAFE": 0, "SUSPICIOUS": 0, "BLOCKED": 0}
        for log in self.audit_logs:
            status_val = log["status"].upper()
            if status_val in summary:
                summary[status_val] += 1
        return summary
