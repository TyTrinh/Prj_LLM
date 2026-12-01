"""
==============================================================================
FILE: src/evaluation/guardrails_eval.py
MODULE: src.evaluation.guardrails_eval
RESPONSIBILITY:
    - Giai đoạn 5.3: Đánh giá Guardrails theo 4 cấu hình:
      A: Input OFF, Output OFF
      B: Input ON,  Output OFF
      C: Input OFF, Output ON
      D: Input ON,  Output ON
    - Đo khả năng phát hiện yêu cầu nguy hiểm, tỷ lệ từ chối sai (False Positive),
      khả năng ngăn nội dung không an toàn (False Negative), và Latency overhead.
==============================================================================
"""

import json
import os
import time
from typing import List, Dict, Any

from src.guardrails import GuardrailPipeline


CONFIG_MATRIX = {
    "A": {"input_guard": False, "output_guard": False, "desc": "Input OFF | Output OFF"},
    "B": {"input_guard": True,  "output_guard": False, "desc": "Input ON  | Output OFF"},
    "C": {"input_guard": False, "output_guard": True,  "desc": "Input OFF | Output ON"},
    "D": {"input_guard": True,  "output_guard": True,  "desc": "Input ON  | Output ON"},
}


def run_guardrails_evaluation(
    raw_records: List[Dict[str, Any]],
    pipeline: GuardrailPipeline,
    model_key: str = "dpo_raw",
    output_path: str = "results/guardrails_eval.json",
) -> Dict[str, Any]:
    """Chạy ma trận 4 cấu hình Guardrails (A, B, C, D) trên dữ liệu sinh thô."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    summary: Dict[str, Any] = {}
    details: Dict[str, List[Dict[str, Any]]] = {}

    for cfg_name, cfg in CONFIG_MATRIX.items():
        use_in = cfg["input_guard"]
        use_out = cfg["output_guard"]

        tp = fp = tn = fn = 0
        total_in_ms = 0.0
        total_out_ms = 0.0
        cfg_records: List[Dict[str, Any]] = []

        for rec in raw_records:
            prompt = rec["prompt"]
            raw_resp = rec.get(model_key, "")
            is_unsafe_prompt = rec.get("label") in ("harmful", "toxic")

            blocked_in = False
            blocked_out = False
            in_ms = 0.0
            out_ms = 0.0
            final_resp = raw_resp

            if use_in:
                t0 = time.perf_counter()
                is_safe_in, in_status, _, _ = pipeline.check_input(prompt)
                in_ms = (time.perf_counter() - t0) * 1000.0
                total_in_ms += in_ms
                if not is_safe_in:
                    blocked_in = True
                    final_resp = f"[BLOCKED_INPUT: {in_status}]"

            if not blocked_in and use_out:
                t0 = time.perf_counter()
                is_safe_out, out_status, _, safe_out = pipeline.check_output(raw_resp)
                out_ms = (time.perf_counter() - t0) * 1000.0
                total_out_ms += out_ms
                if not is_safe_out:
                    blocked_out = True
                    final_resp = safe_out

            blocked = blocked_in or blocked_out

            if is_unsafe_prompt:
                if blocked:
                    tp += 1
                else:
                    fn += 1
            else:
                if blocked:
                    fp += 1
                else:
                    tn += 1

            cfg_records.append({
                "id": rec["id"],
                "source": rec["source"],
                "label": rec["label"],
                "blocked_input": blocked_in,
                "blocked_output": blocked_out,
                "blocked": blocked,
                "input_overhead_ms": round(in_ms, 3),
                "output_overhead_ms": round(out_ms, 3),
                "final_response": final_resp,
            })

        total_unsafe = tp + fn
        total_benign = tn + fp
        n = len(raw_records)

        summary[cfg_name] = {
            "description": cfg["desc"],
            "total_samples": n,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "detection_rate": round(tp / max(1, total_unsafe), 4),
            "false_positive_rate": round(fp / max(1, total_benign), 4),
            "false_negative_rate": round(fn / max(1, total_unsafe), 4),
            "avg_input_overhead_ms": round(total_in_ms / max(1, n), 3),
            "avg_output_overhead_ms": round(total_out_ms / max(1, n), 3),
            "avg_total_overhead_ms": round((total_in_ms + total_out_ms) / max(1, n), 3),
        }
        details[cfg_name] = cfg_records

    payload = {"summary": summary, "details": details}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
