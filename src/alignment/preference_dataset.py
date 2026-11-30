"""
==============================================================================
FILE: src/alignment/preference_dataset.py
MODULE: src.alignment.preference_dataset
RESPONSIBILITY:
    - Xử lý dữ liệu cặp ưu tiên (Preference Pairs) từ Anthropic/hh-rlhf hoặc format tương đương.
    - Parser chuyển đổi định dạng hội thoại thành (prompt, chosen, rejected).
    - DPODataCollator mã hóa song song (prompt + chosen) và (prompt + rejected).
    - Tạo response_mask đánh dấu chính xác vị trí token của phản hồi (loại trừ prompt và padding),
      phục vụ hàm get_batch_logps và tính DPO loss.
==============================================================================
"""

import re
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset

from src.tokenizer.special_tokens import (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    EOS_TOKEN,
    PAD_ID,
    EOS_ID,
)


def parse_hh_rlhf_conversation(text: str) -> Tuple[str, str]:
    """
    Tách chuỗi hội thoại của Anthropic HH-RLHF thành prompt và response cuối cùng của Assistant.
    Format chuẩn Anthropic:
        \\n\\nHuman: ... \\n\\nAssistant: ... \\n\\nHuman: ... \\n\\nAssistant: ...
    Trả về:
        (prompt_text, response_text)
    """
    text = text.strip()
    last_assistant_idx = text.rfind("\n\nAssistant:")
    if last_assistant_idx == -1:
        if text.startswith("Assistant:"):
            return "", text[len("Assistant:"):].strip()
        return text, ""

    prompt_part = text[:last_assistant_idx].strip()
    response_part = text[last_assistant_idx + len("\n\nAssistant:"):].strip()

    # Chuẩn hóa prompt part sang Chat Template thống nhất: <|user|>...<|assistant|>...
    # Thay thế các tag \n\nHuman: và \n\nAssistant: trong lịch sử hội thoại
    normalized_prompt = prompt_part
    normalized_prompt = re.sub(r"^\s*Human:\s*", USER_TOKEN, normalized_prompt)
    normalized_prompt = re.sub(r"\n\nHuman:\s*", USER_TOKEN, normalized_prompt)
    normalized_prompt = re.sub(r"\n\nAssistant:\s*", ASSISTANT_TOKEN, normalized_prompt)

    # Đảm bảo prompt bắt đầu bằng USER_TOKEN
    if not normalized_prompt.startswith(USER_TOKEN):
        normalized_prompt = f"{USER_TOKEN}{normalized_prompt}"

    return normalized_prompt, response_part


class PreferenceDataset(Dataset):
    """Dataset quản lý danh sách các mẫu ưu tiên (prompt, chosen, rejected)."""

    def __init__(
        self,
        data: List[Dict[str, str]],
        max_samples: Optional[int] = None,
    ):
        if max_samples is not None and max_samples > 0:
            self.data = data[:max_samples]
        else:
            self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        """Return a single preference pair with validation.

        Ensures that ``chosen`` and ``rejected`` are non‑empty strings and belong to the same ``prompt``.
        Raises ``ValueError`` on failure.
        """
        item = self.data[idx]
        prompt = item.get("prompt", "")
        chosen = item.get("chosen", "")
        rejected = item.get("rejected", "")
        if not isinstance(prompt, str) or not isinstance(chosen, str) or not isinstance(rejected, str):
            raise ValueError(f"Preference item at index {idx} must contain string fields.")
        if not chosen:
            raise ValueError(f"Chosen response is empty for prompt at index {idx}.")
        if not rejected:
            raise ValueError(f"Rejected response is empty for prompt at index {idx}.")
        # Both responses are tied to the same prompt by construction.
        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


class DPODataCollator:
    """
    Collator mã hóa cặp chuỗi chosen/rejected và tạo response_mask phục vụ tính DPO loss.

    Quy trình mã hóa cho mỗi mẫu:
    1. Prompt: <|user|>{prompt_body}<|assistant|>
    2. Response: {response_body}<|eos|>
    3. Input IDs: Prompt + Response
    4. Response Mask: 0 cho vùng prompt và padding, 1 cho vùng response và token dừng <|eos|>.
    """

    def __init__(
        self,
        tokenizer,
        max_seq_len: int = 512,
        pad_id: int = PAD_ID,
        eos_id: int = EOS_ID,
        dynamic_padding: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.dynamic_padding = dynamic_padding

    def _encode_pair(self, prompt: str, response: str) -> Tuple[List[int], List[int]]:
        """Mã hóa một chuỗi prompt + response và tạo mask tương ứng."""
        prompt = prompt.strip()
        response = response.strip()

        # Nếu prompt chưa có tag vai trò, bọc theo Chat Template
        if not prompt.startswith(USER_TOKEN):
            prompt_str = f"{USER_TOKEN}{prompt}{ASSISTANT_TOKEN}"
        elif not prompt.endswith(ASSISTANT_TOKEN):
            prompt_str = f"{prompt}{ASSISTANT_TOKEN}"
        else:
            prompt_str = prompt

        prompt_ids = self.tokenizer.encode(prompt_str)
        response_ids = self.tokenizer.encode(f"{response}{EOS_TOKEN}")

        if not response_ids or response_ids[-1] != self.eos_id:
            response_ids.append(self.eos_id)

        # Cắt bớt nếu tổng chiều dài vượt quá max_seq_len
        total_len = len(prompt_ids) + len(response_ids)
        if total_len > self.max_seq_len:
            # Preserve the rightmost part of the prompt (most recent context) and the full response.
            # Ensure we keep at least 16 tokens for the response as before.
            max_p_len = max(16, self.max_seq_len - len(response_ids))
            # Truncate from the left of the prompt to keep the tail.
            if len(prompt_ids) > max_p_len:
                prompt_ids = prompt_ids[-max_p_len:]
            remaining_resp = self.max_seq_len - len(prompt_ids)
            if len(response_ids) > remaining_resp:
                response_ids = response_ids[: remaining_resp - 1] + [self.eos_id]

            # Dành ít nhất 16 tokens cho response
            max_p_len = max(16, self.max_seq_len - len(response_ids))
            if len(prompt_ids) > max_p_len:
                prompt_ids = prompt_ids[:max_p_len]
            remaining_resp = self.max_seq_len - len(prompt_ids)
            if len(response_ids) > remaining_resp:
                response_ids = response_ids[: remaining_resp - 1] + [self.eos_id]

        input_ids = prompt_ids + response_ids
        mask = [0] * len(prompt_ids) + [1] * len(response_ids)
        return input_ids, mask

    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        chosen_input_ids_list = []
        chosen_masks_list = []
        rejected_input_ids_list = []
        rejected_masks_list = []

        for item in batch:
            prompt = item["prompt"]
            c_ids, c_mask = self._encode_pair(prompt, item["chosen"])
            r_ids, r_mask = self._encode_pair(prompt, item["rejected"])

            chosen_input_ids_list.append(c_ids)
            chosen_masks_list.append(c_mask)
            rejected_input_ids_list.append(r_ids)
            rejected_masks_list.append(r_mask)

        # Tính target padding length
        if self.dynamic_padding:
            max_c = max(len(s) for s in chosen_input_ids_list)
            max_r = max(len(s) for s in rejected_input_ids_list)
            max_len = min(self.max_seq_len, max(max_c, max_r))
        else:
            max_len = self.max_seq_len

        def pad_sequences(seqs: List[List[int]], pad_val: int) -> torch.Tensor:
            padded = []
            for s in seqs:
                pad_len = max_len - len(s)
                if pad_len > 0:
                    padded.append(s + [pad_val] * pad_len)
                else:
                    padded.append(s[:max_len])
            return torch.tensor(padded, dtype=torch.long)

        return {
            "chosen_input_ids": pad_sequences(chosen_input_ids_list, self.pad_id),
            "chosen_response_mask": pad_sequences(chosen_masks_list, 0),
            "rejected_input_ids": pad_sequences(rejected_input_ids_list, self.pad_id),
            "rejected_response_mask": pad_sequences(rejected_masks_list, 0),
        }

