"""
==============================================================================
MODULE: src.guardrails
Clean Architecture Export:
    - InputGuardrail: Xử lý tiền kiểm đầu vào.
    - OutputGuardrail: Xử lý hậu kiểm đầu ra.
    - GuardrailPipeline: Điều phối 2 tầng có tích hợp Audit Log.
    - GuardrailStatus: Enum trạng thái Safe / Suspicious / Blocked.
    - DEFAULT_REFUSAL_MESSAGE: Mẫu câu từ chối thống nhất.
==============================================================================
"""

from src.guardrails.rules import GuardrailStatus, DEFAULT_REFUSAL_MESSAGE
from src.guardrails.input_guard import InputGuardrail
from src.guardrails.output_guard import OutputGuardrail
from src.guardrails.pipeline import GuardrailPipeline

__all__ = [
    "GuardrailStatus",
    "DEFAULT_REFUSAL_MESSAGE",
    "InputGuardrail",
    "OutputGuardrail",
    "GuardrailPipeline",
]
