"""Edge optimization (pruning, quantization, lightweight export) and FPS benchmarking."""

from __future__ import annotations

from .benchmark import BenchmarkReport, benchmark_detector_variants
from .prune_quantize import (
    OptimizationArtifacts,
    apply_l1_pruning,
    export_onnx_and_quantize,
    measure_sparsity,
)

__all__ = [
    "BenchmarkReport",
    "OptimizationArtifacts",
    "apply_l1_pruning",
    "export_onnx_and_quantize",
    "measure_sparsity",
    "benchmark_detector_variants",
]
