"""Per-job bank allocation and local SRAM traffic for the GDN recurrence DAG."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

JobKey = tuple[int, int]

JOB_BANK_COUNT = 6
JOB_BANK_KIB = 64


@dataclass(frozen=True, slots=True)
class Allocation:
    key: str
    bank: int
    offset_kib: int
    size_kib: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "object": self.key,
            "bank": self.bank,
            "offset_kib": self.offset_kib,
            "size_kib": self.size_kib,
        }


@dataclass(slots=True)
class JobPlan:
    allocations: list[Allocation]
    ports: list[tuple[tuple[Any, ...], int, int, str]]


class GDNJobBankAllocator:
    """First-fit dynamic addresses inside six private 64-KiB banks per job.

    Allocation lifetimes are driven by the event scheduler.  The allocator only
    plans addresses and local reads/writes; it does not advance simulation time.
    """

    def __init__(
        self,
        ops: list[dict[str, Any]],
        output_kib: dict[str, int],
        bank_count: int = JOB_BANK_COUNT,
    ) -> None:
        if bank_count < 1:
            raise ValueError("job bank count must be positive")
        self.ops = ops
        self.output_kib = output_kib
        self.bank_count = bank_count
        self.active: dict[JobKey, list[Allocation]] = {}
        self.locations: dict[tuple[JobKey, str], Allocation] = {}
        self.peak_live_kib = 0
        self.peak_operation = ""
        self.peak_job: JobKey | None = None
        self.peak_map: list[dict[str, Any]] = []
        self.max_bank_end_kib = 0

    @staticmethod
    def _input_objects() -> tuple[tuple[str, int], ...]:
        return (
            ("input:Q", 32),
            ("input:K", 32),
            ("input:V", 32),
            ("input:control", 1),
            ("pairwise_decay", 16),
        )

    def _find_allocation(
        self,
        job: JobKey,
        key: str,
        size_kib: int,
        planned: list[Allocation],
    ) -> Allocation | None:
        allocations = self.active.get(job, []) + planned
        for bank in range(self.bank_count):
            bank_allocations = sorted(
                (item for item in allocations if item.bank == bank),
                key=lambda item: item.offset_kib,
            )
            offset = 0
            for item in bank_allocations:
                if offset + size_kib <= item.offset_kib:
                    break
                offset = max(offset, item.offset_kib + item.size_kib)
            if offset + size_kib <= JOB_BANK_KIB:
                return Allocation(key, bank, offset, size_kib)
        return None

    def plan(self, job: JobKey, op: dict[str, Any], new_job: bool) -> JobPlan | None:
        planned: list[Allocation] = []
        objects: list[tuple[str, int]] = []
        if new_job:
            objects.extend(self._input_objects())
        kind = op["kind"]
        if kind in self.output_kib:
            objects.append((f"output:{kind}", self.output_kib[kind]))
        if kind == "solve":
            objects.append(("solve_staging", 32))

        for key, size in objects:
            allocation = self._find_allocation(job, key, size, planned)
            if allocation is None:
                return None
            planned.append(allocation)

        available = {
            (job, item.key): item
            for item in self.active.get(job, []) + planned
        }
        ports: dict[tuple[Any, ...], list[int]] = {}

        def locate(key: str) -> Allocation:
            try:
                return available[(job, key)]
            except KeyError as error:
                raise RuntimeError(f"{op['name']} has no live allocation for {key}") from error

        def transfer(key: str, size_kib: int, *, write: bool = False) -> None:
            allocation = locate(key)
            if size_kib > allocation.size_kib:
                raise RuntimeError(
                    f"{op['name']} transfers {size_kib} KiB from {key} "
                    f"of size {allocation.size_kib} KiB"
                )
            bank = ("job", job[0], job[1], allocation.bank)
            port = ports.setdefault(bank, [0, 0])
            port[1 if write else 0] += size_kib

        if kind in self.output_kib:
            transfer(f"output:{kind}", self.output_kib[kind], write=True)
        if kind == "solve":
            transfer("solve_staging", 32)
            transfer("solve_staging", 32, write=True)

        if kind == "kv_scale":
            transfer("input:K", 32)
            transfer("input:V", 32)
            transfer("input:control", 1)
        elif kind == "t_gemm":
            transfer("output:kv_scale", 32)  # K-beta
        elif kind == "t_decay":
            transfer("output:t_gemm", 16)
            transfer("pairwise_decay", 16)
        elif kind == "decayed_kbeta":
            transfer("output:kv_scale", 32)
            transfer("input:control", 1)
        elif kind == "solve":
            transfer("output:t_decay", 16)
            transfer("output:decayed_kbeta", 32)
            transfer("output:kv_scale", 32)  # V-beta
            transfer("input:control", 1)
        elif kind == "a_decay":
            transfer("pairwise_decay", 16)
        elif kind == "qd_kd_scale":
            transfer("input:Q", 32)
            transfer("input:K", 32)
            transfer("input:control", 1)
        elif kind == "kc_state":
            transfer("output:solve", 32)
        elif kind == "qd_state":
            transfer("output:qd_kd_scale", 32)  # Qd
        elif kind == "vnew":
            transfer("output:solve", 32)
            transfer("output:kc_state", 32)
        elif kind == "intra":
            transfer("output:a_decay", 16)
            transfer("output:vnew", 32)
        elif kind == "state_gemm":
            transfer("output:qd_kd_scale", 32)  # Kd
            transfer("output:vnew", 32)
        elif kind == "state_epilogue":
            transfer("output:state_gemm", 64)
            # State decay is already prepared before the P31 last-use release
            # of the control vectors; only the job-local GEMM result is read here.
        elif kind == "output_add":
            transfer("output:qd_state", 32)
            transfer("output:intra", 32)
        else:
            raise RuntimeError(f"no local-bank traffic contract for {op['name']}")

        return JobPlan(
            planned,
            [(bank, read, write, "job_port") for bank, (read, write) in ports.items()],
        )

    def commit(self, job: JobKey, plan: JobPlan, operation: str) -> None:
        active = self.active.setdefault(job, [])
        for allocation in plan.allocations:
            active.append(allocation)
            self.locations[(job, allocation.key)] = allocation
            self.max_bank_end_kib = max(
                self.max_bank_end_kib,
                allocation.offset_kib + allocation.size_kib,
            )
        live = sum(item.size_kib for item in active)
        if live > self.peak_live_kib:
            self.peak_live_kib = live
            self.peak_operation = operation
            self.peak_job = job
            self.peak_map = [
                item.as_dict()
                for item in sorted(
                    active,
                    key=lambda item: (item.bank, item.offset_kib, item.key),
                )
            ]

    def release(self, job: JobKey, key: str) -> None:
        self.locations.pop((job, key), None)
        self.active[job] = [item for item in self.active[job] if item.key != key]

    def release_output(self, job: JobKey, kind: str) -> None:
        self.release(job, f"output:{kind}")

    def release_input(self, job: JobKey, name: str) -> None:
        self.release(job, f"input:{name}")

    def release_job(self, job: JobKey) -> None:
        for item in self.active.get(job, []):
            self.locations.pop((job, item.key), None)
        self.active.pop(job, None)

    def summary(self) -> dict[str, Any]:
        return {
            "job_bank_count": self.bank_count,
            "job_bank_kib": JOB_BANK_KIB,
            "job_address_live_peak_kib": self.peak_live_kib,
            "job_address_peak_operation": self.peak_operation,
            "job_address_peak_job": self.peak_job,
            "job_address_peak_map": self.peak_map,
            "job_address_max_bank_end_kib": self.max_bank_end_kib,
        }
