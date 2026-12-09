# spyre-inference sync: 0ccdbf6 → a0ef6c76

This sync moves the backend from spyre-inference `0ccdbf6` (2026-10-30) to
`a0ef6c76` (2026-12-09, #1873), 190 commits, and SGLang from 0.5.21 to 0.5.23.
97 commits change runtime code. The other 93 are CI, scripts and security
hardening (~37), tests (~19), benchmark infrastructure (~10), dependency bumps
(~18), docs and chores (~8), and the host C++ sampler (#1795, #1936), which is
vLLM sampling.

Each runtime change is listed below by area as **ported**, **not applicable**
(vLLM scheduler, runner, loader or engine plumbing that SGLang replaces with its
own) or **out of scope** (a model type or dtype this backend does not serve:
pooling, multimodal, FP8, speculative decoding). Tensor parallelism is no longer
out of scope: this sync adds TP>1 (see the TP section).

## Pins

| Component | Before | After |
|---|---|---|
| spyre-inference | `0ccdbf6` | `a0ef6c76` |
| torch-spyre | `64870622` | `af3ec04a` (0.6.0.dev830) |
| PyTorch | 2.13.0 | 2.14.1 |
| Transformers | 5.16.1 | 5.19.0 (SGLang 0.5.23's exact pin; spyre-inference locks 5.22.2 uncapped) |
| SGLang | 0.5.21 | 0.5.23 |
| vLLM (reference leg) | 0.32.0 | 0.34.0 |
| Spyre RPMs | `main_nightly_2026_10_27` | `main_snap_2026_12_08_04` |

SGLang 0.5.23 is the newest 0.5.x release and the smallest step that takes torch
2.14.1. It reads `support_triton()` from the platform, so the `sglang_oot_patches`
patch for it is gone. `torchcodec` is now a direct dependency so that uv takes
the `+cpu` wheel: SGLang imports it at startup, and the PyPI x86_64 wheel is a
CUDA build.

The pinned RPMs must be on the library and header path, both to build
torch-spyre and to serve. On the dev pods that means
`source ~/spyre-libs/env.sh` and
`export SEN_COMMON_HEADERS="${SENTIENT_BASE_INSTALL_DIR}/runtime/include"`. The
dev image's `/opt` RPMs are older, and torch-spyre af3ec04a does not build
against them (`createComputeParams`, `MemoryType::CompilerReserved`,
`alltoallw`).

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
| GC heap frozen once the model is on Spyre. SGLang freezes it only after CUDA graph capture, which Spyre skips; at TP>1 a gen-2 collection on one rank stalls the others at the next all-reduce | `custom_ops/__init__.py` (post-load hook) | #1915 |
| On a PF device, `SPYRE_HAZARD_TRACKER=1` and `SPYRE_HAZARD_COMPLETED_READS=1` by default | `__init__.py` `activate()` | #1636 |
| MKL warmed with a one-element fp32 `cos()` so host vector math is the same in every process | `__init__.py` `activate()` | #1698 |

## Tensor parallelism: ported

TP2 and TP4 used to fail on the first forward with `sglang::outplace_all_reduce`
(docs/issues/tp-gt1-spyre-all-reduce.md). The Spyre collectives existed as an
uncommitted prototype, but were installed from `init_backend()`, after the
scheduler had already built gloo-only process groups. This sync follows
spyre-inference's design (`distributed/spyre_communicator.py`):

- `sglang_spyre_backend/distributed.py` is installed when SGLang imports
  `parallel_state`, before any group exists. Groups use
  `cpu:gloo,spyre:spyreccl`. For a Spyre tensor, `all_reduce` is an
  out-of-place `_c10d_functional.all_reduce` + `wait_tensor` in the tensor's
  own shape (#1448), so it traces into the compiled block. `all_gather` uses
  `all_gather_into_tensor` when the shard is 64-element aligned and the list
  form with host-side padding otherwise. `reduce_scatter` raises. CPU tensors
  (embedding, logits) keep SGLang's gloo path.
- Each scheduler process gets RANK/LOCAL_RANK/WORLD_SIZE/LOCAL_WORLD_SIZE
  before libspyre_comms loads (`SpyreSRTPlatform.reindex_device_id`, enabled by
  `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS`) and opens card `LOCAL_RANK`.
- TP>1 rejects bfloat16, pipeline parallelism and data parallelism.
- Thread pools are split per rank. When there are more ranks than NUMA nodes
  (one node on the dev pods and on the Z LPAR), `SGLANG_CPU_OMP_THREADS_BIND`
  defaults to an even split of the process's CPUs; SGLang then cannot size the
  KV pool from host memory, so pass `--max-total-tokens`.

Not ported yet:
- Gemma-4 MoE and dense-MLP outputs reduced with one stacked all-reduce (#1305).
  Granite, the TP acceptance model, does not need it.
- Padding the dense MLP intermediate to a multiple of `64 * tp`
  (spyre-inference `platform.py`). granite-3.3-8b's 12800 already splits into
  64-aligned shards at TP2 and TP4.
- Expert TP sharding (#820), the TP logits gather (#939, #1283) and vocab
  reindex tables (#648, #728): the embedding and logits run on the host here.

## Not ported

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
  #1841, #1884, #1889, #1894), FP8 (#833, #1508, #1804, #1835) and speculative
  decoding (#1440, #1470, #1514, #1521, #1592).

## Validation

x86 z-power pod, 4 Spyre cards (PF), granite-3.3-8b-instruct, float16.

| Check | Result |
|---|---|
| Pod test suite (`tests/`) | 177 passed, 6 skipped (5 upstream bucketer cases, 1 opt-in probe) |
| spyreccl collectives probe (`tests/tp_collectives_probe.py`, torchrun) | PASS at 2 and 4 ranks: eager and compiled all_reduce, all_gather at 64-aligned and padded widths, CPU all_reduce |
| TP1 offline MMLU, 5 items | letters match the 2026-11-01 x86 SGLang baseline |
| TP1 serve, MMLU via `/generate` | letters match the x86 baseline |
| TP2 serve | 5 MMLU letters match TP1 |
| TP4 serve | 5 MMLU letters match TP1; the 5 chat probes give text identical to TP1 |

At TP4 the per-request chat latencies were lower than at TP1 on every probe.
Throughput and the 32k x 32 limits are still to be measured.

Two SGLang 0.5.23 changes surfaced only when running the model:

- The compiled decoder block reconstructs the cached OOT forward as
  `getattr(op, fn.__name__)`, so `register_spyre_ops` now also binds each Spyre
  forward on its class.
- Server args are parsed before the platform plugin activates, so a general
  plugin (`sglang.srt.plugins` -> `register_cli_choices`) adds `spyre` and
  `spyre_paged` to the attention-backend choices.
