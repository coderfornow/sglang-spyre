"""SpyreSRTPlatform — SGLang SRT backend for IBM Spyre AIU."""

import contextlib
import os

from sglang.srt.platforms.interface import SRTPlatform

from sglang_spyre_backend.device import SpyreDeviceMixin


class SpyreSRTPlatform(SRTPlatform, SpyreDeviceMixin):
    """SGLang SRT platform for IBM Spyre AIU accelerator.

    Execution model:
    - No CUDA graph capture/replay
    - FP16 compute, matching the current spyre-inference compatibility contract
    - KV cache lives on Spyre in a dense slot-major layout and uses indirect access
    - TP>1: one scheduler process per card, spyreccl collectives (distributed.py)
    - Static shapes only (Spyre Inductor cannot handle SymInt)
    """

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply Spyre-specific defaults after ServerArgs parsing."""
        # Disable CUDA graph — Spyre uses eager execution
        if not server_args.disable_cuda_graph:
            server_args.disable_cuda_graph = True

        # Match spyre-inference: float16 is the supported model/cache dtype.
        if getattr(server_args, "dtype", "auto") == "auto":
            server_args.dtype = "float16"

        # The attention builder counts decodes as the batch's leading one-token
        # sequences (vLLM orders decodes first); a mixed chunk puts them last.
        if getattr(server_args, "enable_mixed_chunk", False):
            server_args.enable_mixed_chunk = False

        # The synchronized paged backend is the production-comparable path.
        if getattr(server_args, "attention_backend", None) is None:
            server_args.attention_backend = "spyre_paged"

        # spyre-inference's default KV block size (platform._DEFAULT_BLOCK_SIZE, #746):
        # a power of two and a multiple of the 64-element stick.
        if getattr(server_args, "page_size", None) is None:
            server_args.page_size = 128

        # spyre-inference keeps every layer's KV in one paged cache and applies a
        # layer's sliding window in its attention mask (#1317, #752); this backend
        # owns the pages the same way, so SGLang's separate SWA pool is not used.
        if hasattr(server_args, "disable_hybrid_swa_memory"):
            server_args.disable_hybrid_swa_memory = True

        # Spyre runs each step synchronously, so SGLang's overlap scheduler has no
        # device time to hide host work behind; it only launches one speculative
        # decode step past a request's last token. vLLM's spyre-inference engine
        # steps synchronously too.
        if hasattr(server_args, "disable_overlap_schedule"):
            server_args.disable_overlap_schedule = True

        # The first request traces and compiles every decoder block; raise the
        # watchdog so that warmup does not count as a hung forward.
        if getattr(server_args, "watchdog_timeout", 300) < 3600:
            server_args.watchdog_timeout = 3600

        # Tensor parallelism only, as in spyre-inference (platform.py rejects
        # PP>1 and DP>1, and bfloat16 at TP>1).
        if getattr(server_args, "pp_size", 1) > 1 or getattr(server_args, "dp_size", 1) > 1:
            raise ValueError("SpyreSRTPlatform: only tensor parallelism is supported.")
        tp_size = getattr(server_args, "tp_size", 1)
        self._spyre_tp_size = tp_size
        if tp_size > 1:
            if str(getattr(server_args, "dtype", "")) in ("bfloat16", "torch.bfloat16"):
                raise ValueError(
                    "SpyreSRTPlatform: bfloat16 is not supported with tensor "
                    "parallelism; use --dtype float16."
                )
            # One scheduler process per card. spyreccl reads the rank variables
            # when libspyre_comms is loaded, at the first import in the
            # scheduler process, before its tp_rank is known. So the parent sets
            # them around each scheduler's start in reindex_device_id(), which
            # SGLang calls only with this flag set.
            os.environ["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "1"

            from sglang_spyre_backend.threading_config import configure_threading

            configure_threading(worker_count=tp_size)
            _default_thread_bind(tp_size)

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def reindex_device_id(self, device_id: int):
        """Give the scheduler process about to start its spyreccl rank.

        The child inherits os.environ at start(); the parent's values are
        restored afterwards. The card index stays device_id: every rank sees
        all attached cards, as under torchrun in spyre-inference.
        """
        world = str(getattr(self, "_spyre_tp_size", 1))
        keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        saved = {k: os.environ.get(k) for k in keys}
        os.environ.update(
            RANK=str(device_id), LOCAL_RANK=str(device_id),
            WORLD_SIZE=world, LOCAL_WORLD_SIZE=world,
        )
        try:
            yield device_id
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def get_default_attention_backend(self) -> str:
        return "spyre_paged"

    def get_graph_runner_cls(self) -> type:
        # Spyre runs eager: support_cuda_graph() returns False, so SGLang core
        # sets model_runner.graph_runner = None itself (model_runner.py, the
        # is_out_of_tree() branch) and never calls this. We therefore need no
        # bespoke graph runner — the previous SpyreEagerGraphRunner just
        # re-implemented the eager forward path the core already runs.
        raise NotImplementedError(
            "SpyreSRTPlatform runs eager (support_cuda_graph() is False); "
            "core uses graph_runner=None and never requests a graph runner class."
        )

    def get_kv_pool_cls(self, *, kind) -> type | None:
        # Only MHA has a Spyre pool. MLA (DeepSeek) and DSA (DeepSeek V3.2) are
        # not supported; None keeps SGLang's in-tree class for them.
        if kind == "mha":
            from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool

            return SpyreMHATokenToKVPool
        return None

    def get_paged_allocator_cls(self) -> type:
        # SGLang's PagedTokenToKVPoolAllocator.alloc_extend/alloc_decode dispatch
        # Triton kernels, which crash on Spyre ("0 active drivers" — no Triton
        # backend). SpyrePagedAllocator overrides just those two with torch-native
        # equivalents that keep the exact page-aligned slot layout. Only used at
        # page_size>1 (the "spyre_paged" path); page_size=1 uses the non-paged
        # torch allocator, so the dense "spyre" backend is unaffected.
        from sglang_spyre_backend.paged_allocator import SpyrePagedAllocator

        return SpyrePagedAllocator

    def get_piecewise_backend_cls(self) -> type:
        # Piecewise torch.compile not used on Spyre
        raise NotImplementedError("SpyreSRTPlatform does not support piecewise backend")

    # ------------------------------------------------------------------
    # Capability flags
    # ------------------------------------------------------------------

    def support_cuda_graph(self) -> bool:
        return False

    def support_piecewise_cuda_graph(self) -> bool:
        return False

    def supports_fp8(self) -> bool:
        # Spyre 1.5 supports FP8 at the hardware level, but the current
        # spyre-inference stack does not yet expose FP8 quantization.
        return False

    def is_pin_memory_available(self, device=None) -> bool:
        # Spyre uses its own allocator; pin_memory is a no-op.
        return False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """Initialize the Spyre device backend in this worker.

        Mirrors spyre-inference's TorchSpyreWorker.init_device() sequence:

          1. Set RANK/WORLD_SIZE/LOCAL_RANK/LOCAL_WORLD_SIZE env vars BEFORE
             importing torch_spyre — libspyre_comms.so reads them at dlopen
             time. Skipping this step makes torch.bmm / F.linear crash with
             a meta_tensor no_dispatch AssertionError on the first call.

          2. Call torch_spyre._autoload() which registers the "spyre"
             PrivateUse1 device, exposes torch.spyre.* APIs, registers
             eager kernels for aten.bmm / aten.mm / etc. (each wrapped
             with torch.compile internally), and registers the spyreccl
             distributed backend.

          3. Pin this worker's device.

          4. Register the attention backends + on-device ops (safe here;
             sglang.srt is fully imported by now).

          5. Install the max-on-Spyre custom ops + weight-placement hook
             (no-op unless device="spyre").

          6. Patch torch._inductor.decomposition with the Spyre addmm
             decomposition. Workaround for torch-spyre issue #1420 —
             without it, the first FX graph trace crashes. Runs last: the
             table only needs to exist before the first forward.

        SINGLE-TENANT GUARD: the Spyre AIU is a single-tenant VFIO device — only
        one OS process may open it. SGLang calls init_backend() at *module import*
        of model_executor.model_runner (model_runner.py:244), which runs in BOTH
        the parent Engine process and the spawned scheduler subprocess. If both
        open the card, the second dies with "Device or resource busy". So we open
        the device ONLY in the worker (scheduler) process and make this a no-op in
        the main/parent process — exactly the discipline spyre-inference uses
        (platform.py: `if multiprocessing.current_process().name != "MainProcess"`).
        """
        import multiprocessing
        import os

        # SINGLE-TENANT GUARD: do not open the card in the parent ("MainProcess").
        # The scheduler runs as an mp.Process named "Process-N"; only it should
        # hold the device. (Idempotent across re-imports within the worker.)
        if multiprocessing.current_process().name == "MainProcess":
            return
        if getattr(self, "_spyre_backend_inited", False):
            return

        # 1. spyreccl env vars (must be set before torch_spyre import)
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")

        # 2. torch_spyre autoload
        import torch
        import torch_spyre

        torch_spyre._autoload()

        # 3. pin device + ensure the device-module stubs are present
        if hasattr(torch, "spyre"):
            torch.spyre.set_device(int(os.environ.get("LOCAL_RANK", "0")))
            from sglang_spyre_backend import _install_device_module_stubs

            _install_device_module_stubs(torch.spyre)
            # Eagerly CLAIM the single-tenant card in THIS worker process. set_device
            # only records the index; the VFIO open is lazy (first tensor op). Pinning
            # it here makes the worker the deterministic owner before any forward runs.
            # NOTE: the real cure for the parent-vs-worker "Device or resource busy"
            # race is keeping torch_spyre's autoload OFF in the parent — set
            # TORCH_DEVICE_BACKEND_AUTOLOAD=0 in the environment before the parent
            # imports anything (activate() sets it, but only if it runs before any
            # other import of torch_spyre / torch.spyre).
            try:
                _ = torch.zeros(1, device="spyre")
            except Exception:
                pass

        # 3b. TP>1: activate() hooked the collectives onto parallel_state's
        #     import, before the scheduler built its groups. Fail here rather
        #     than at the first forward if that hook did not fire.
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            from sglang_spyre_backend import distributed

            if not distributed._INSTALLED:
                raise RuntimeError(
                    "Spyre TP collectives were not installed before the process "
                    "groups were built; see sglang_spyre_backend/distributed.py"
                )

        # 4. Register the attention backends + on-device ops NOW (safe here:
        #    init_backend runs after sglang.srt is fully imported, unlike
        #    activate() which runs mid-import). Side-effect imports.
        try:
            import sglang_spyre_backend.register  # noqa: F401
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Spyre op/backend registration failed"
            )

        # 5. Max-on-Spyre wiring: register MultiPlatformOp Spyre forwards
        #    (RMSNorm/SiluAndMul/RoPE) and install a post-load hook that moves
        #    Linear weights onto Spyre and modifies the model body
        #    (see bodify_model_for_spyre). The hook is a no-op unless the user
        #    selected device="spyre" — modes 2/3 are unaffected. Idempotent.
        try:
            from sglang_spyre_backend.custom_ops import install as _install_max_on_spyre

            _install_max_on_spyre()
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Spyre custom-op installation failed (max-on-Spyre disabled)"
            )

        self._spyre_backend_inited = True

        # 6. addmm decomposition workaround (torch-spyre issue #1420).
        #    Runs last, after registration — the decomposition table only
        #    needs to be in place before the first FX graph trace, which
        #    happens on the first forward, not during init.
        try:
            import torch._inductor.decomposition
            from torch_spyre._inductor.decompositions import spyre_decompositions

            for op, impl in spyre_decompositions.items():
                if "addm" in op.name():
                    torch._inductor.decomposition.decompositions[op] = impl
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # MultiPlatformOp dispatch
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        return "spyre"


def _default_thread_bind(tp_size: int) -> None:
    """Split this process's CPUs evenly across the TP ranks.

    SGLang's ``--device cpu`` path needs a NUMA node per rank unless
    SGLANG_CPU_OMP_THREADS_BIND is set (s390x LPARs expose a single node). An
    explicit setting wins. With it set SGLang cannot size host memory per rank,
    so pass --max-total-tokens.
    """
    if os.environ.get("SGLANG_CPU_OMP_THREADS_BIND"):
        return
    from sglang.srt.utils.common import get_cpu_ids_by_node

    if tp_size <= len(get_cpu_ids_by_node()):
        return  # SGLang binds one NUMA node per rank
    cpus = sorted(os.sched_getaffinity(0))
    per = len(cpus) // tp_size
    if per == 0:
        return
    groups = []
    for r in range(tp_size):
        chunk = cpus[r * per : (r + 1) * per]
        runs, start = [], chunk[0]
        for a, b in zip(chunk, chunk[1:] + [None]):
            if b != a + 1:
                runs.append(f"{start}-{a}" if a != start else str(a))
                start = b
        groups.append(",".join(runs))
    os.environ["SGLANG_CPU_OMP_THREADS_BIND"] = "|".join(groups)
