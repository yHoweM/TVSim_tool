from __future__ import annotations

from pathlib import Path

import pytest

from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import lower_dit_block
from tvsim_core.memory.dma import DMAEngine
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.interface import MemoryRequest, MemorySpace, TrafficClass
from tvsim_core.memory.ramulator import RamulatorMemory
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.tiny_dit import build_tiny_dit_block, load_tiny_dit


FIXTURE = Path(__file__).parent.parent / "fixtures/tiny_dit.json"


class RecordingPort:
    def __init__(self, name: str) -> None:
        self.name = name
        self.requests: list[MemoryRequest] = []

    def try_accept(self, request, now_ps, kernel):
        self.requests.append(request)
        return self.name

    def snapshot(self):
        return {"requests": len(self.requests)}


class FakeRamulator:
    transaction_bytes = 64
    pending = 0

    def try_send(self, *args):
        return True

    def tick(self, cycles=1):
        return None

    def take_completions(self):
        return []


def test_router_selects_declared_memory_space() -> None:
    hb_wmem = RecordingPort("weights")
    lpddr5 = RecordingPort("dynamic")
    router = MemoryRouter(
        {MemorySpace.HB_WMEM: hb_wmem, MemorySpace.LPDDR5: lpddr5}
    )

    assert router.try_accept(
        MemoryRequest("w", 0, 64, memory_space=MemorySpace.HB_WMEM), 0, None
    ) == "weights"
    assert router.try_accept(MemoryRequest("a", 64, 64), 0, None) == "dynamic"
    assert [request.request_id for request in hb_wmem.requests] == ["w"]
    assert [request.request_id for request in lpddr5.requests] == ["a"]


def test_lowered_transfer_bytes_are_conserved_and_semantic() -> None:
    config = load_tiny_dit(FIXTURE)
    lowered = lower_dit_block(build_tiny_dit_block(config), config)

    assert sum(item.size_bytes for item in lowered.memory_transfers) == lowered.memory_bytes
    for operator in lowered.operators:
        assert sum(item.size_bytes for item in operator.memory_transfers) == operator.memory_bytes

    qk = next(operator for operator in lowered.operators if operator.op_id.endswith(".qk"))
    assert {item.memory_space for item in qk.memory_transfers} == {MemorySpace.LPDDR5}
    vectors = [operator for operator in lowered.operators if operator.kind == "vector"]
    assert all(
        item.memory_space is MemorySpace.LPDDR5
        for operator in vectors
        for item in operator.memory_transfers
    )


def test_static_weight_is_shared_across_head_batch() -> None:
    config = load_tiny_dit(FIXTURE)
    batch, m, n, k = 4, 2, 3, 5
    workload = WorkloadIR(
        "1.0",
        (
            TensorIR("a", (batch, m, k), "bf16", consumers=("projection",)),
            TensorIR("c", (batch, m, n), "bf16", producer="projection"),
        ),
        (
            OpIR(
                "projection",
                "gemm",
                ("a",),
                ("c",),
                attrs={"batch": batch, "m": m, "n": n, "k": k},
            ),
        ),
        {"dtype": "bf16", "block_index": 0},
    )
    operator = lower_dit_block(workload, config).operators[0]
    weights = [
        item
        for item in operator.memory_transfers
        if item.traffic_class is TrafficClass.STATIC_WEIGHT
    ]

    assert len(weights) == 1
    assert weights[0].memory_space is MemorySpace.HB_WMEM
    assert weights[0].size_bytes == k * n * config.element_bytes


def test_factory_hybrid_and_hbm3_proxy_naming_boundary() -> None:
    hybrid = create_memory_backends(
        hb_wmem_backend="fixed",
        lpddr5_backend="ramulator",
        fixed_latency_ps=10,
        lpddr5_simulation=FakeRamulator(),
    )
    assert hybrid[MemorySpace.HB_WMEM].name == "hb_wmem"
    assert hybrid[MemorySpace.LPDDR5].technology == "LPDDR5"

    with pytest.raises(ValueError, match="proxy"):
        create_memory_backends(
            hb_wmem_backend="hbm3_proxy",
            lpddr5_backend="ramulator",
            lpddr5_simulation=FakeRamulator(),
            hb_wmem_simulation=FakeRamulator(),
        )

    ramulator = create_memory_backends(
        hb_wmem_backend="hbm3_proxy",
        lpddr5_backend="ramulator",
        lpddr5_simulation=FakeRamulator(),
        hb_wmem_simulation=FakeRamulator(),
        hb_wmem_hbm3_proxy=True,
    )
    weights = ramulator[MemorySpace.HB_WMEM]
    assert weights.proxy is True
    assert weights.technology == "HB-WMEM/HBM3-proxy"
    assert "proxy" in weights.name


def test_factory_analytical_hb_wmem_is_public_bandwidth_model() -> None:
    from tvsim_core.memory.hb_wmem_analytical import HBWMEMAnalyticalBackend

    backends = create_memory_backends(
        hb_wmem_backend="analytical",
        lpddr5_backend="fixed",
        fixed_latency_ps=2000,
        bandwidth_bytes_per_ps=0.3,  # 300 GB/s
    )
    hb = backends[MemorySpace.HB_WMEM]
    assert isinstance(hb, HBWMEMAnalyticalBackend)
    assert hb.technology == "HB-WMEM/analytical"
    assert hb.proxy is False
    assert hb.bandwidth_bytes_per_ps == pytest.approx(0.3)


def test_hbm3_proxy_backend_labels_itself_as_proxy() -> None:
    from tvsim_core.memory.hb_wmem_hbm3_proxy import HBM3ProxyBackend

    backends = create_memory_backends(
        hb_wmem_backend="hbm3_proxy",
        lpddr5_backend="fixed",
        memory_cycle_ps=1000,
        hb_wmem_hbm3_proxy=True,
    )
    hb = backends[MemorySpace.HB_WMEM]
    assert isinstance(hb, DMAEngine)
    assert isinstance(hb.backend, HBM3ProxyBackend)
    assert hb.proxy is True
    assert hb.technology == "HB-WMEM/HBM3-proxy"
    assert "proxy" in hb.snapshot().get("backend", {}).get("proxy_disclaimer", "")


def test_dma_engine_splits_large_requests_and_produces_original_token() -> None:
    class CapturingRamulator:
        transaction_bytes = 64
        pending = 0

        def __init__(self) -> None:
            self.requests: list[MemoryRequest] = []
            self._pending: list[str] = []

        def try_send(self, request_id, address, is_write, source_id, size_bytes):
            self.requests.append(
                MemoryRequest(
                    request_id,
                    address,
                    size_bytes,
                    is_write=is_write,
                    memory_space=MemorySpace.LPDDR5,
                )
            )
            self._pending.append(request_id)
            return True

        def tick(self, cycles=1):
            return None

        def take_completions(self):
            completed = [
                {
                    "request_id": rid,
                    "arrive": 0,
                    "depart": 1,
                    "type_id": 0,
                    "source_id": 0,
                    "size_bytes": 64,
                }
                for rid in self._pending
            ]
            self._pending.clear()
            return completed

    backend = CapturingRamulator()
    ram = RamulatorMemory("ram", backend, memory_cycle_ps=1000)
    dma = DMAEngine("dma", ram, transaction_bytes=64)
    kernel = EventKernel(trace_enabled=False)
    kernel.register(dma)
    dma.register_backends(kernel)

    request = MemoryRequest(
        "big_read",
        address=0x1000,
        size_bytes=200,
        memory_space=MemorySpace.LPDDR5,
    )
    result = dma.try_accept(request, 0, kernel)
    kernel.run()

    assert len(backend.requests) == 4  # 200 bytes padded to 4 × 64 B
    assert [sub.size_bytes for sub in backend.requests] == [64, 64, 64, 64]
    assert [sub.address for sub in backend.requests] == [0x1000, 0x1040, 0x1080, 0x10C0]
    assert kernel.token(result.completion_token).ready
