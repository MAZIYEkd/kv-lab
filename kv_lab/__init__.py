"""kv-lab: Exact analytical Transformer inference physics and KV-cache sizing."""

from kv_lab.specs import (
    GPU_SPECS,
    MODEL_SPECS,
    GPUSpec,
    ModelSpec,
    Precision,
    get_gpu,
    get_model,
)
from kv_lab.physics import (
    PRECISION_BYTES,
    CalculationConfig,
    CalculationResult,
    calculate,
    compare_models,
    effective_bytes_per_elem,
    kv_bytes_per_token,
    weight_bytes_total,
)
from kv_lab.paged_kv import (
    AllocatorMetrics,
    PagedSimulation,
    Request,
    SimulationSnapshot,
    run_comparison,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "GPU_SPECS",
    "MODEL_SPECS",
    "GPUSpec",
    "ModelSpec",
    "Precision",
    "get_gpu",
    "get_model",
    "PRECISION_BYTES",
    "CalculationConfig",
    "CalculationResult",
    "calculate",
    "compare_models",
    "effective_bytes_per_elem",
    "kv_bytes_per_token",
    "weight_bytes_total",
    "AllocatorMetrics",
    "PagedSimulation",
    "Request",
    "SimulationSnapshot",
    "run_comparison",
]
