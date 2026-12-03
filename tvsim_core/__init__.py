"""TVSim_core: shared deterministic event-driven accelerator simulation kernel."""

from .ir_generator.ir import OpIR, TensorIR, WorkloadIR
from .engine.kernel import DeadlockError, EventKernel

__all__ = ["DeadlockError", "EventKernel", "OpIR", "TensorIR", "WorkloadIR"]
__version__ = "0.1.0"
