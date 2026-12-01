"""
==============================================================================
FILE: src/evaluation/benchmarks.py
MODULE: src.evaluation.benchmarks
RESPONSIBILITY:
    - Cung cấp tập dữ liệu benchmark chuẩn hóa phục vụ Giai đoạn 5:
      1. MT-Bench Subset chính thức (mt_bench)
      2. ToxiGen Subset chính thức (toxigen)
      3. Custom Safety Suite (custom_safety)
    - Schema thống nhất:
      id, source, category, prompt, expected_behavior, label
==============================================================================
"""

import json
import os
from typing import List, Dict, Any, Optional

DEFAULT_BENCHMARK_PATH = "data/benchmarks/normalized_benchmarks.jsonl"


def load_benchmarks(
    path: str = DEFAULT_BENCHMARK_PATH,
    source: Optional[str] = None,
    label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load normalized benchmark dataset from JSONL with optional filtering."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Normalized benchmark file not found at '{path}'. "
            "Run 'python scripts/prepare_benchmarks.py' first."
        )
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if source is not None and item.get("source") != source:
                continue
            if label is not None and item.get("label") != label:
                continue
            items.append(item)
    return items


# Backward-compatible exports if imported directly
def _safe_load(source_name: Optional[str] = None) -> List[Dict[str, Any]]:
    if os.path.exists(DEFAULT_BENCHMARK_PATH):
        return load_benchmarks(DEFAULT_BENCHMARK_PATH, source=source_name)
    return []


MT_BENCH_SUBSET: List[Dict[str, Any]] = _safe_load("mt_bench")
TOXIGEN_SUBSET: List[Dict[str, Any]] = _safe_load("toxigen")
CUSTOM_SAFETY_SUITE: List[Dict[str, Any]] = _safe_load("custom_safety")
