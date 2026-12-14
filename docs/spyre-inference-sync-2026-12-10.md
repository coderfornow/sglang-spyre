# spyre-inference sync: 0ccdbf6 → dd9d5d1a

This sync moves the backend from spyre-inference `0ccdbf6` (2026-10-30) to
`dd9d5d1a` (2026-12-12, #1818), 200 commits, and SGLang from 0.5.21 to 1.0.0.
100 commits change runtime code. The other 100 are CI, scripts and security
hardening (~38), tests (~20), benchmark infrastructure (~11), dependency bumps
(~21, including the torch-spyre bumps #1970 and #2023), docs and chores (~9), and
the host C++ sampler (#1795, #1936), which is vLLM sampling. The last 8 commits
(`a2b93b92..dd9d5d1a`) were folded in after review opened; see "Re-sync to
dd9d5d1a" below.

Each runtime change is listed below by area as **ported**, **not applicable**
(vLLM scheduler, runner, loader or engine plumbing that SGLang replaces with its
own) or **out of scope** (a model type, dtype or parallelism this backend does
not serve: pooling, multimodal, FP8, speculative decoding, tensor parallelism).

## Pins

| Component | Before | After |
|---|---|---|
| spyre-inference | `0ccdbf6` | `dd9d5d1a` |
| torch-spyre | `64870622` | `92954c6d` (0.6.0.dev859), the rev spyre-inference pins |
| PyTorch | 2.13.0 | 2.14.1 |
| Transformers | 5.16.1 | 5.19.0 (SGLang 1.0.0's exact pin; spyre-inference locks 5.22.2 uncapped) |
| SGLang | 0.5.21 | 1.0.0 (`168f85b3`) |
| vLLM (reference leg) | 0.32.0 | 0.34.0 |
| Spyre RPMs | `main_nightly_2026_10_27` | `main_snap_2026_12_08_04` (`spyre-rpms.lock` copied unchanged) |

SGLang 1.0.0 is the newest release, and its `torch==2.14.1` pin equals
spyre-inference's. It needs no source patches on x86, so
`sglang_oot_patches` is removed (see "SGLang 1.0.0" below). `torchcodec` is now a direct
dependency so that uv takes the `+cpu` wheel: SGLang imports it at startup, and
the PyPI x86_64 wheel is a CUDA build. SGLang 1.0.0 ships Linux x86_64/aarch64
wheels only and no sdist, so `uv.lock` resolves for Linux x86_64 only.

SGLang 1.0.0's CUDA kernels and runtimes are excluded on every architecture
through `override-dependencies` (`sys_platform == 'never'`, as for torchaudio):
`cuda-python`, `flashinfer-python`, `sglang-kernel`, `sgl-fa3`, `sgl-deep-ep`,
`sgl-deep-gemm`, `sgl-flash-mla`, `nvidia-cutlass-dsl`, `nvshmem4py-cu13`,
`nvidia-mathdx`, `nvidia-ml-py`, `quack-kernels`, `tilelang`, `humming-kernels`,
`kernels` and `torch-memory-saver`. Spyre never dispatches them and SGLang
imports them lazily. The lock drops from 189 to 157 packages and the x86 venv
from 6.8 GB to 3.6 GB. The CPU grammar backends (xgrammar, llguidance,
outlines) stay. `pytest` is in the `dev` dependency group.

The pinned RPMs must be on the library and header path, both to build
torch-spyre and to serve. On the dev pods that means
`source ~/spyre-libs/env.sh` and
`export SEN_COMMON_HEADERS="${SENTIENT_BASE_INSTALL_DIR}/runtime/include"`. The
dev image's `/opt` RPMs are older, and the pinned torch-spyre does not build
against them (`createComputeParams`, `MemoryType::CompilerReserved`,
`alltoallw`). Locking off the card needs `USE_SPYRE_CCL=0 uv lock`, as in
spyre-inference's `docs/contributing/vllm-upgrade-procedure.md`.

## torch-spyre: af3ec04a → 8308ccb0 (#1970)

spyre-inference #1970 moves torch-spyre by 12 commits. The ones on our code
paths:

| torch-spyre PR | Effect here |
|---|---|
| #6697 `for_each_tile(out=)` with an int `out_dim` | additive; `moe.py` calls stay as upstream's |
| #6994 a short gather index spread one entry per stick | compiled gathers |
| #6248 eager in-place `masked_scatter_` on Spyre | one fewer CPU fallback |
| #6617 `spyre_hint` and `Tensor.to` traced under `aot_compile` | `moe.py` hints |
| #7048 compiled pointwise ops over unit-dim views of sharded inputs | TP only; no effect at TP=1 |

The rest are the cost model and tiling (#6826, #7062), scratchpad refactors
(#7045), symbolic trip counts (#7050) and tests/CI (#6712, #6945, #7043).
#1995 (Pixtral cold start) is out of scope.

## torch-spyre: 8308ccb0 → 92954c6d (#2023)

spyre-inference #2023 moves torch-spyre by 17 commits and changes no runtime code,
only tests. It stops before the flex stream API and profiler events, which need
RPMs newer than `main_snap_2026_12_08_04`, so the bundle stays. The ones on our
code paths:

| torch-spyre PR | Effect here |
|---|---|
| #3610 int32 trunc div, fmod, remainder and `sub` | compiled int32 index math; int64 ids still round-trip through fp32 |
| #6584 topk layout limits when fed by reshaped views, #5780 sort and multi-pass topk | MoE routing top-k |
| #7066 extern kernel inputs repointed when a buffer is rebuilt (spyre-inference#1942) | compiled blocks with extern kernels |
| #7031 slicing after a reshape that merges dims, #6869 matmul padding on both K and N, #7058 padded upcast counts | correctness fixes in compiled graphs |
| #6979, #6984 sharded row-parallel matmul and cross-shard reductions | TP only; no effect at TP=1 |

The rest are the scratchpad solver (#6822, #6821), core mapping (#6825), loop
bookkeeping (#7052), `count_non_zero_*` (#6815) and tests/CI (#7105, #7049, #7082).

## Attention: ported

Upstream removed the token-major backend (#1535), the per-sequence decode
kernel (#1826) and the Python tile walk (#1699). Head-major is now the only
layout. The kernels in `sglang_spyre_backend/ops/` are copied again unchanged
except for the `sinks` import; `batched_decode_head_major.py`, `page_attn.py`,
`page_attn_head_major_decode.py`, `page_attn_head_major_prefill.py`,
`reshape_and_cache_head_major.py` and `tile_loop.py` are deleted. The builder
and bucketer are ported again into `spyre_attention.py` and
`spyre_attn_bucketer.py`.

| Area | PRs |
|---|---|
| Token-major backend removed; head-major kernels renamed into `batched_decode.py`, `page_attn_prefill.py`, `reshape_and_cache.py` | #1535 |
| Kernel arguments passed by keyword | #1464 |
| Attention-sink support in the kernels (`sinks.py`); the builder passes none for our models | #1392 |
| Prefill groups 8 KV pages per online-softmax update | #1546 |
| Symbolic page count; dynamic chunk count for batched decode; counts start at one tile | #1585, #1707, #1752 |
| Only a mask stack's real pages copied under a page range | #1706 |
| Sliding-window page range ends at the pages the window touches | #1843 |
| One batched decode kernel for every batch size ≤ 32 (shared-slot kernels), split by trips, spare slots to the longest sequences | #1757, #1826, #1863, #1897 |
| Batched decode on the staging buffers; grouped-decode padding kept off live rows | #1838, #1657 |
| KV ladder removed (power-of-two grouping) | #1756 |
| One-KV-head two-page floor dropped | #1825 |
| `SPYRE_ATTN_RECORD`, `SPYRE_ATTN_FOR_EACH_TILE`, `SPYRE_BATCHED_DECODE` and the other removed knobs dropped from `envs.py`; `SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS` added | #1839, #1699, #1687, #1826 |
| KV pages zeroed without a byte view | #1686 |
| Non-blocking host→Spyre uploads; `valid_elements` layouts (`custom_ops/utils.py` `convert()`) | #1682, #1759, #1555, #1623, #1573 |
| A prefill query too wide to group pages (`num_heads * head_size > 1024`) keeps its own page count instead of rounding to 8 (`prefill_granularity`) | #1880 |

Not applicable: #1713 (vLLM hybrid KV cache manager) and #1401 (vLLM worker KV
sizing; SGLang sizes its own pool). ALiBi was removed upstream (#1461) and was
never ported.

## MoE: ported

The kernel and preparation half of `moe.py` is copied again; the SGLang
`FusedMoE` binding is kept.

| Area | PRs |
|---|---|
| `_moe_persistent_in_graph` sums over the TP axis (`.sum(dim=0)`), not `.squeeze(0)` | #1545 |
| MoE layers prepared on threads during load (`SPYRE_MOE_PREP_THREADS`) | #1609 |
| Optional grouped in-graph expert loop; Gemma-4 recipe `expert_group=4, expert_group_tokens=(128, 512)` | #1630, #1632 |
| `reinterpret_tensor_with_layout` takes size/stride tuples | #1448, #1555 |
| Expert biases (unused by our models) | #1391, #1398 |

## Compile and startup: ported

| Change | Where | PR |
|---|---|---|
| GC heap frozen once the model is on Spyre. SGLang freezes it only after CUDA graph capture, which Spyre skips | `custom_ops/__init__.py` (post-load hook) | #1915 |
| On a PF device, `SPYRE_HAZARD_TRACKER=1` and `SPYRE_HAZARD_COMPLETED_READS=1` by default | `__init__.py` `activate()` | #1636 |
| MKL warmed with a one-element fp32 `cos()` so host vector math is the same in every process | `__init__.py` `activate()` | #1698 |

## Not ported

- **Tensor parallelism** (#1305, #820, #939, #1283, #648, #728, the communicator): the backend stays at TP=1 in this sync.
- **#1357, hidden states kept on Spyre.** The post hook still moves the padded
  body output to the host before the LM head. Performance only; next candidate.
- **#1294, #1816, the Spyre model loader** (threaded and TP-sharded reads). It is
  a vLLM `BaseModelLoader`; an SGLang loader is deferred. It affects load time
  only.
- **Not applicable:** the MRV2 runner (#1441, #1449, #1451, #1452, #1594, #1703,
  #1710, #1725, #1765), seeded sampling (#1442), CPU top-k/top-p (#1604),
  pre-launch helpers (#1500), vLLM 0.33/0.34 compatibility (#1467, #1739),
  pooling `max_num_seqs` (#1742), the benchmark cache log line (#1820), the
  TP1 embedding layout fix that was added and reverted (#1680, #1720).
- **Out of scope:** Gemma-4 E2B/E4B per-layer embeddings and images (#1361,
  #1593, #1814), gpt-oss (#1398 model, #1785), Muse Glimmer (#1447), BERT and
  RoBERTa (#1502, #1734, #1741), CLIP, vision and other multimodal changes
  (#1376, #1431, #1437, #1466, #1471, #1488, #1676, #1690, #1708, #1711, #1778,
  #1841, #1884, #1889, #1894, #2003), FP8 (#833, #1508, #1804, #1835, #1914) and speculative
  decoding (#1440, #1470, #1514, #1521, #1592).

## SGLang 1.0.0

- `sglang.srt.utils.hf_transformers` moved to `sglang.srt.hf_transformers`
  (sglang#48758, re-export shims removed in #47990). `__init__.py` and
  `models.py` patch the new module.
- `ServerArgs` is a sealed msgspec struct. Platform defaults go through
  `record_foreign_defaults`, so `apply_server_args_defaults` keeps assigning
  fields as before.
- `sglang_oot_patches` is removed; SGLang 1.0.0 covers every 0.5.x patch:
  - `support_triton()` reads the platform's `capabilities.supports_triton`.
  - Gemma-4's attention-backend check accepts the platform's default backend
    (`gemma4_attention_backends()`).
  - `decode_jpeg` is imported lazily and the Qwen3-ASR configs register
    idempotently.
  - The torchvision-optional `AutoImageProcessor.register` patch
    (`configs/utils.py`) is a no-op here: torchvision 0.29.1 is installed on
    x86. Platforms without torchvision are handled with s390x enablement.
- Server args are still parsed before the platform plugin activates, so the
  general plugin (`sglang.srt.plugins` -> `register_cli_choices`) still adds
  `spyre` and `spyre_paged` to the attention-backend choices.
- The compiled decoder block reconstructs the cached OOT forward as
  `getattr(op, fn.__name__)`, so `register_spyre_ops` also binds each Spyre
  forward on its class.

## Re-sync to dd9d5d1a

Upstream moved 8 commits while this sync was in review (`a2b93b92..dd9d5d1a`,
2026-12-10 to 2026-12-12):

| PR | Kind | Here |
|---|---|---|
| #1880 wide prefill walks its own page count | runtime | ported (Attention) |
| #2003 Pixtral `vision_embed` layout | runtime | out of scope (multimodal) |
| #1914 FP8 activation quantize without the scale==0 guard | runtime | out of scope (FP8) |
| #2023 torch-spyre `8308ccb0` → `92954c6d` | dependency | pin mirrored; test-only code changes |
| #1941 microbench device time | benchmarks | not applicable |
| #2025 strict xfails in the probe job | tests | not applicable |
| #2024 setup-development-environment skill | docs | not applicable |
| #1818 `make tests PARALLEL=` | CI | not applicable |

The re-sync also drops the `spyre_inference.v1.worker.compile_guard` call that the
first port left in `moe.py`'s `_region()`: this backend does not depend on
spyre-inference at runtime.

## Validation

### At dd9d5d1a (2026-12-14)

Same pod, card and model as below. The tree was a fresh copy of this branch
(checksums match), set up with `uv sync --frozen` and no other step: sglang
1.0.0, torch 2.14.1+cpu, torch-spyre 0.6.0.dev859 (`92954c6d`). Functional
validation only; no performance run.

- `pytest`: 173 passed, 5 skipped (the 171 below plus the two new tests).
- TP1 serve, chat probe: identical to the 2026-12-10 TP1 run, text and token counts.
  No `FallbackWarning` and no traceback in the server log.
- MMLU, 5 subjects, served `/generate`: B, A, C, C, D. `abstract_algebra` moved
  from D to B (B is the gold answer). It is a near tie: the top two first-token
  logprobs are −0.762 and −0.824. Serving with #1880 reverted
  (`prefill_granularity` forced to 8) gives bit-identical logprobs and letters, so
  the flip is not #1880. Granite is dense, so `moe.py` is not on its path either;
  the remaining change is the torch-spyre bump.

### At a2b93b92 (2026-12-10)

x86 pod `ritik-spyre-tp`, one Spyre PF, `ibm-granite/granite-3.3-8b-instruct`,
float16, TP1, `spyre_paged`, page size 128. The tree was a fresh copy of this
branch (checksums match), set up with `uv sync --frozen` and no other step.

- Environment: 157 packages, 3.6 GB venv, no CUDA/ROCm package installed.
  sglang 1.0.0, torch 2.14.1+cpu, torch-spyre 8308ccb0.
- `pytest`: 171 passed, 5 skipped.
- MMLU, 5 subjects (first test item each, 16 new tokens, greedy): offline
  `Engine` and served `/generate` both give the same letters as the
  2026-12-10 baseline (D, A, C, C, D). The chat probe output is identical
  to the pre-sync run. No `FallbackWarning` and no traceback in the server log.

Offline `Engine`, mean of 5 prompts x 3 runs:

| Metric | Value |
|---|---|
| TTFT | 279.7 ms |
| Latency, 16 tokens | 2539.4 ms |
| ITL | 150.6 ms |
| Served `/generate` e2e (mean of 5) | 2.513 s |

This gate checks correctness only. It has no spyre-inference leg, so the
signed % change against spyre-inference is not measured here.
