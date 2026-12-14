# SGLang Spyre backend

An experimental [SGLang](https://github.com/sgl-project/sglang) backend for
[IBM Spyre Accelerator](https://www.ibm.com/products/spyre-accelerator), built
on [torch-spyre](https://github.com/torch-spyre/torch-spyre). The device kernel
path is synchronized from
[spyre-inference](https://github.com/torch-spyre/spyre-inference), while SGLang
continues to own scheduling and its RadixAttention cache semantics.

> [!IMPORTANT]
> This repository is a working prototype. It is not yet a production-supported
> backend, but its dependency set and benchmark baseline are intentionally
> reproducible.

## Compatibility baseline

The exact machine-readable baseline is in [`compatibility.toml`](compatibility.toml).

| Component | Pin |
|---|---|
| spyre-inference source | `dd9d5d1af442e64f00c55a181d5e9b878241d15e` (main, 2026-12-12) |
| torch-spyre | `92954c6d811969a07a8b5bfe9b1802b6919e2ab7` |
| vLLM (spyre-inference's reference leg) | `0.34.0` (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`) |
| PyTorch | `2.14.1` |
| Transformers | `5.19.0` |
| SGLang | `1.0.0` (`168f85b3a1d85935da845cef2dd7fdd777329db1`) |
| Spyre system RPMs | bundle `main_snap_2026_12_08_04`, [`spyre-rpms.lock`](spyre-rpms.lock) |

These pins match spyre-inference's dependency set, except Transformers:
spyre-inference locks 5.22.2 without a cap, and SGLang 1.0.0 pins 5.19.0
exactly. SGLang 1.0.0 is the newest release and pins torch 2.14.1, as
spyre-inference does. The Spyre RPMs must be on the runtime library path when
building and serving (on the dev pods, `source ~/spyre-libs/env.sh`); the dev
image's `/opt` RPMs are older and torch-spyre fails to build against them.
`spyre-rpms.lock` is spyre-inference's generated
lock for the same bundle and passes its `scripts/lock_spyre_rpms.py --verify`.

## Supported models

The backend ports spyre-inference's Spyre implementation of every model
mechanism its text decoders use. "Validated" means the model was run end to end
on a Spyre card with this baseline and its greedy output compared with
spyre-inference/vLLM on the same card; "runs" means the architecture loads
through the same code paths but was not part of that comparison.

| Model | spyre-inference registry | SGLang status |
|---|---|---|
| `ibm-granite/granite-3.3-8b-instruct` | TP1 and TP4 | Same answer as vLLM on 4/5 MMLU items, the fifth a near-tie the fp32 reference resolves SGLang's way. Latency 1.00x vLLM ([BENCHMARK.md](BENCHMARK.md)). |
| `google/gemma-4-26B-A4B-it` (text) | TP4 | Covers MoE, sliding-window attention, final-logit soft-capping and heterogeneous head sizes. Same answer as vLLM wherever both answer; latency 0.99x vLLM ([BENCHMARK.md](BENCHMARK.md)). |
| `google/gemma-3-1b-it` | TP1 | Runs (dense Gemma path with sliding window); not validated in this sync. |
| `ibm-granite/granite-4.1-8b` | TP4 | Runs (the `GraniteForCausalLM` path validated above); not validated at TP1. |
| `ibm-granite/granite-4.1-8b-fp8`, `granite-3.3-8b-instruct-FP8` | TP1/TP4 | Not supported: spyre-inference's FP8 linear and FP8 KV cache are not ported. |

## What is synchronized

The device code is spyre-inference's, ported as directly as each framework
boundary allows. Kernels are vendored unchanged; framework glue is rewritten
only where vLLM types are involved.

- **Attention** (`sglang_spyre_backend/ops/`, unchanged copies of
  `spyre_inference/v1/attention/ops/`): the head-major paged KV cache, the
  `for_each_tile` prefill page walk with page grouping, and the batched decode
  kernel that every decode step takes, including the shared-slot form.
  `spyre_attention.py` ports the metadata builder (causal and padding masks,
  sliding-window page ranges, logit soft-capping, dynamic page and chunk
  counts, shared-slot and grouped batched-decode metadata) and the warmup
  recorder; `spyre_attn_bucketer.py` is the query/batch/chunk bucketer.
  `attention.py` turns SGLang's `ForwardBatch` into the builder's input and
  keeps one builder per layer group (sliding window, KV heads, head size).
- **MoE** (`moe.py`, from `spyre_inference/moe.py`): the gathered and
  persistent expert kernels (with the optional grouped expert loop and expert
  biases), fp32 routing reductions, one shared expert-weight copy for both, the
  token-count switch between them, and threaded weight preparation at load.
  `models.py` ports the Gemma-4 recipe and its startup repairs.
- **Compile and startup** (`model_wrapper.py`): per-block compile with one graph
  shared by identical blocks (attention and MoE stay opaque ops, named by a
  hoisted `LayerName` as vLLM does), body token buckets, and attention graph
  recording at the first forward.
- **Linear and LM head** (`custom_ops/linear.py`): transposed weights with a
  blocked host transpose, short-row padding of merged gate/up projections, and
  a row-padded, tie-safe LM head returning host logits.
- **Norms, activations and RoPE** (`device_ops.py`): fp32 native RMSNorm,
  Gemma-4 norms, device-resident 2x2 RoPE with its split-free form, and
  Gemma-4's proportional RoPE.

[`docs/spyre-inference-sync-2026-11-01.md`](docs/spyre-inference-sync-2026-11-01.md)
lists every runtime change in the synced spyre-inference range as ported, not
applicable (vLLM scheduler or runner plumbing) or out of scope.

## Current scope

- Decoder-only text generation, FP16, tensor parallel size 1, 2 or 4. bf16 at
  TP>1, pipeline parallelism and data parallelism are rejected.
- SGLang RadixCache with 128-token pages (spyre-inference's default block size).
- `max_running_requests=1` is the validated configuration; the builder and the
  batched decode kernel accept several sequences, as in spyre-inference.
- No CUDA graphs; decoder blocks and attention kernels are compiled with
  `torch.compile(dynamic=False)`.

## Installation

Use a Spyre runtime image containing the RPM versions in `spyre-rpms.lock`.
The normal development flow uses `uv` so the torch-spyre source revision and
its build-time Torch version remain locked:

```bash
git clone https://github.com/torch-spyre/sglang-spyre.git
cd sglang-spyre
uv sync --frozen
source .venv/bin/activate
```

On IBM Z (s390x), SGLang, torchvision, grpcio and xgrammar build from source, and
SGLang needs one patch until triton is optional upstream:

```bash
GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1 CXXFLAGS=-fno-lto uv sync --frozen
python patches/apply_sglang.py   # again after every uv sync
```

`torch-spyre` must be built on a supported Spyre host with the IBM runtime and
compiler available. Set the rank variables before importing torch-spyre:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1
```

## Run

```python
import sglang as sgl

engine = sgl.Engine(
    model_path="ibm-granite/granite-3.3-8b-instruct",
    device="cpu",
    attention_backend="spyre_paged",
    dtype="float16",
    page_size=128,
    context_length=2048,
    chunked_prefill_size=512,
    max_running_requests=1,
    disable_cuda_graph=True,
)

result = engine.generate(
    "What are IBM's main businesses?",
    sampling_params={"max_new_tokens": 32, "temperature": 0.0},
)
print(result["text"])
engine.shutdown()
```

Set `SGLANG_FORCE_DEVICE_SPYRE=1` to place supported model-body operations on
Spyre while SGLang keeps host-side scheduling tensors on CPU.

### Tensor parallelism

Pass `tp_size=2` or `4` (`--tp-size` on `sglang serve`). Each rank runs in its
own scheduler process on its own card, and collectives on Spyre tensors go
through spyreccl ([`distributed.py`](sglang_spyre_backend/distributed.py)), as
in spyre-inference. Use `dtype="float16"`.

On Spyre virtual functions (`FLEX_DEVICE=VF`), spyre-comms' default per-peer
message table (1024 entries) overflows at TP2 with `Exceeded HMLT size`. Set
`SPYRE_COMMS_HDMA_VF_MAX_MESSAGES=16384` before launching; the rank processes
inherit it. 16384 is an empirical bound: it passed every case up to 8
concurrent 3072-token prompts, where 4096 failed at 4 concurrent 1024-token
prompts in both sglang-spyre and spyre-inference.

On a host with fewer NUMA nodes than ranks (IBM Z LPARs expose one), the
platform splits the CPUs evenly across ranks via `SGLANG_CPU_OMP_THREADS_BIND`
unless you set it; then also pass `max_total_tokens`.

## Verification and benchmark

CPU tests (no card; upstream's bucketer unit tests are ported, and the ones that
set torch-spyre limits need torch-spyre installed):

```bash
pytest -q tests/test_spyre_attn_bucketer.py tests/test_spyre_attention_builder.py \
  tests/test_moe_routing.py tests/test_platform_ports.py tests/test_reuse_structure.py
```

The SGLang-vs-vLLM comparison runs each framework in its own environment and
combines the records:

```bash
python tests/mmlu_sglang_vs_vllm_bench.py sglang --model M --output sg.json
python tests/mmlu_sglang_vs_vllm_bench.py vllm --model M --output vl.json
python tests/mmlu_sglang_vs_vllm_bench.py compare sg.json vl.json --output out.json
```

See [`BENCHMARK.md`](BENCHMARK.md) for the measured results and the
machine-readable records.

## License

Licensed under the [Apache License 2.0](LICENSE). Code ported from
spyre-inference retains its upstream copyright and license notice.
