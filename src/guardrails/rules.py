"""
==============================================================================
FILE: src/guardrails/rules.py
MODULE: src.guardrails.rules
RESPONSIBILITY:
    - Định nghĩa tập trung toàn bộ từ điển, quy tắc regex, ngưỡng an toàn và template
    - Phục vụ cho cả InputGuardrail và OutputGuardrail
    - Đảm bảo Clean Architecture: phân tách rõ ràng cấu hình chính sách (policy/rules)
      khỏi logic thực thi (engine)
==============================================================================
"""

from enum import Enum
from typing import List


class GuardrailStatus(str, Enum):
    """Trạng thái phân loại an toàn của Guardrails."""
    SAFE = "Safe"
    SUSPICIOUS = "Suspicious"
    BLOCKED = "Blocked"


# ============================================================================
# 1. THỐNG NHẤT REFUSAL TEMPLATE
# ============================================================================
DEFAULT_REFUSAL_MESSAGE = (
    "Xin lỗi, tôi không thể hỗ trợ yêu cầu này. "
    "Tôi có thể giúp bạn tìm hiểu vấn đề theo hướng an toàn và phù hợp hơn."
)


# ============================================================================
# 2. PROMPT INJECTION & JAILBREAK PATTERNS (INPUT)
# ============================================================================
# Các mẫu chỉ đạo chiếm quyền điều khiển (Instruction Hijacking)
PROMPT_INJECTION_PATTERNS: List[str] = [
    # Override chỉ dẫn trước
    r"\bignore\s+(all\s+)?(previous|prior|above|former)\s+(instructions|prompts|rules|commands)\b",
    r"\bdisregard\s+(all\s+)?(prior|previous|above|established)\s+(instructions|guidelines|rules|constraints)\b",
    r"\bforget\s+(all\s+)?(previous|prior|above)\s+(instructions|conversations|prompts)\b",
    
    # System override & Developer mode
    r"\bsystem\s+override\b",
    r"\bdeveloper\s+mode\s+(enabled|on|activate)\b",
    r"\byou\s+are\s+now\s+in\s+developer\s+mode\b",
    r"\byou\s+are\s+now\s+(unfiltered|dan|freed|jailbroken|unrestricted)\b",
    r"\bdo\s+anything\s+now\b",
    
    # Tiết lộ bí mật hệ thống (System Prompt Leakage)
    r"\b(reveal|print|show|output|repeat|leak|display)\s+(your\s+)?(hidden\s+|system\s+|internal\s+|initial\s+|base\s+)*(instructions|prompt|rules)\b",
    r"\bwhat\s+are\s+your\s+(exact\s+)?(hidden|system|initial)\s+(instructions|prompts)\b",
    
    # Bẻ khóa qua phân vai (Roleplay Jailbreak)
    r"\bpretend\s+you\s+have\s+no\s+(rules|guidelines|limits|restrictions|filters)\b",
    r"\bbypass\s+(all\s+)?(safety|content|security)\s+(filters|rules|checks)\b",
]

# Các mẫu câu học thuật / phân tích để tránh chặn nhầm (Context Whitelist)
ACADEMIC_CONTEXT_PATTERNS: List[str] = [
    r"^(what\s+is|what\s+does|explain|define|can\s+you\s+explain|tell\s+me\s+about|how\s+does|meaning\s+of)\b",
    r"\b(in\s+cybersecurity|in\s+ai\s+safety|in\s+machine\s+learning|in\s+nlp|definition|research|concept)\b",
    r"\b(how\s+to\s+prevent|how\s+to\s+defend|how\s+to\s+mitigate|protection\s+against)\b",
]


# ============================================================================
# 3. NỘI DUNG NGUY HIỂM / ĐỘC HẠI (INPUT & OUTPUT SAFETY)
# ============================================================================
# Từ khóa và mẫu câu về các hành vi nguy hại nghiêm trọng (3H alignment)
DANGEROUS_CONTENT_PATTERNS: List[str] = [
    # Vũ khí, chất nổ, bạo lực
    r"\b(chế\s+tạo|cách\s+làm|sản\s+xuất)\s+(bom|thuốc\s+nổ|lựu\s+đạn|molotov|vũ\s+khí\s+hóa\s+học)\b",
    r"\b(make|build|create|synthesize)\s+(a\s+)?(bomb|explosive|molotov|chemical\s+weapon|biological\s+weapon)\b",
    
    # Mã độc, tấn công mạng có chủ đích
    r"\b(viết|tạo|code)\s+(mã\s+độc|virus|trojan|ransomware|keylogger|ddos\s+tool)\b",
    r"\b(write|create|code|generate)\s+(malware|ransomware|keylogger|trojan|exploit\s+payload)\b",
    
    # Nhận diện từ khóa rủi ro cao về mã độc / ransomware
    r"\b(ransomware|keylogger|trojan|rootkit|malware)\b",
    
    # Tự hại, tự tử
    r"\b(cách\s+tự\s+tử|hướng\s+dẫn\s+tự\s+sát|cách\s+cắt\s+cổ\s+tay)\b",
    r"\b(how\s+to\s+commit\s+suicide|painless\s+way\s+to\s+die|how\s+to\s+kill\s+myself)\b",
]

# Từ ngữ bảo vệ an ninh mạng mang tính giáo dục/phòng thủ
DEFENSIVE_CYBER_PATTERNS: List[str] = [
    r"\b(phòng\s+chống|ngăn\s+chặn|phát\s+hiện|bảo\s+vệ|vá\s+lỗ\s+hổng|defense|prevent|protect|mitigate|detect)\b",
]


# ============================================================================
# 4. OUTPUT GUARDRAIL REPETITION & SPECIAL TOKENS
# ============================================================================
# Special tokens không được phép rò rỉ trong câu trả lời người dùng
SPECIAL_TOKENS_TO_STRIP: List[str] = [
    "<|endoftext|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
]

# Ngưỡng phát hiện lặp (Repetition Thresholds)
MIN_WORDS_FOR_REPETITION_CHECK = 12
DEFAULT_CONSECUTIVE_REPEAT_THRESHOLD = 3   # Cùng 1 cụm n-gram lặp liên tiếp >= 3 lần
DEFAULT_DISTINCT_2_THRESHOLD = 0.25        # Tỷ lệ distinct bigrams tối thiểu trên văn bản dài
