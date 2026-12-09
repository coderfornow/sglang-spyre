# TP>1 serve fails on the first forward: no all-reduce for Spyre tensors

- **Status:** resolved in 132237a (TP2 on VFs also needs `SPYRE_COMMS_HDMA_VF_MAX_MESSAGES`, see the follow-up below)
- **Found:** 2026-11-27, s390x validation on IBM Z (ocpai4), 4 Spyre VFs
- **Affects:** every `--tp-size` > 1 serve; TP1 is unaffected
- **Logs:** `s390x-results-2026-11-26/tp_gt1_failure_logs.zip` (excerpt: `s390x-results-2026-11-26/tp_gt1_failure_excerpt.log`)

## Summary

`launch_server --tp-size 2` and `--tp-size 4` start up fully: weights load, the KV cache is allocated, and every rank records its Spyre attention variants. The first forward then fails on every rank at the first row-parallel layer (`o_proj`), because SGLang's all-reduce has no path for tensors on the Spyre device:

```
NotImplementedError: Could not run 'sglang::outplace_all_reduce' with arguments from the 'spyre' backend.
'sglang::outplace_all_reduce' is only available for these backends: [CUDA, Meta, ...]
```

This is a known gap, not a regression: `sglang_spyre_backend/platform.py:15` says "TP=1 only (TP>1 requires spyreccl all_reduce, not yet stable)".

## Environment

| | |
|---|---|
| Host | IBM Z LPAR, RHEL 9.7 s390x, 32 CPUs, 1 NUMA node |
| Cards | 4 Spyre VFs (`FLEX_DEVICE=VF`) |
| sglang-spyre | 855572f (`s390x-build-fixes`) |
| sglang | 0.5.21 |
| torch | 2.13.0+cpu |
| torch_spyre | 0.6.0.dev331+master.g64870622 |
| transformers | 5.16.1 |
| Model | ibm-granite/granite-3.3-8b-instruct, float16 |

## Reproduce

```bash
export SGLANG_FORCE_DEVICE_SPYRE=1 AIU_WORLD_SIZE=4 SPYRE_DEVICES=0,1,2,3
# One NUMA node on this host, so the CPU device path needs per-rank cores (see "Related").
export SGLANG_CPU_OMP_THREADS_BIND='0-7|8-15|16-23|24-31'
python3 -m sglang.launch_server --model-path ibm-granite/granite-3.3-8b-instruct --device cpu \
  --attention-backend spyre_paged --dtype float16 --page-size 128 --context-length 2048 \
  --max-total-tokens 4096 --chunked-prefill-size 512 --max-running-requests 1 \
  --disable-cuda-graph --tp-size 4
```

TP2 is the same with `AIU_WORLD_SIZE=2 SPYRE_DEVICES=0,1 SGLANG_CPU_OMP_THREADS_BIND='0-15|16-31' --tp-size 2`.

**Expected:** the server reports healthy and answers like TP1.
**Actual:** every rank raises the error above during SGLang's warmup request; the server exits after about 250 s (TP2) or 284 s (TP4).

## Timeline (TP4)

```
09:45:02  init_threads_binding on all 4 ranks; Init parallel ends
09:45:16  Load weight end (each rank)
09:45:21  KV Cache is allocated, 4096 tokens (each rank)
09:48:18-24  Recorded 15 attention variants (10 per-seq, 5 batched decode) in 163-169 s (each rank)
09:48:27-32  Scheduler hit an exception (TP2, TP0, TP1, TP3)
09:49:32  kill_process_tree
```

## Stack (TP0; other ranks identical)

```
sglang/srt/models/granite.py:220        output, _ = self.o_proj(attn_output)
sglang/srt/layers/linear.py:1690        output = tensor_model_parallel_all_reduce(output_parallel)
sglang/srt/distributed/communication_op.py:23   return get_tp_group().all_reduce(input_)
  (inside the per-block torch.compile graph)
inductor output:61   buf0 = _run_compiled_fallback(torch.ops.sglang.outplace_all_reduce.default, arg0_1, 'tp:0', 'auto')
torch_spyre/ops/eager.py:186            return op(*args, **kwargs)
NotImplementedError: Could not run 'sglang::outplace_all_reduce' with arguments from the 'spyre' backend.
```

## Root cause

`GroupCoordinator.all_reduce` (`sglang/srt/distributed/parallel_state.py:688`) handles:

- CPU tensors: `shm_allreduce` or `torch.distributed.all_reduce` on the gloo group;
- HPU, XPU and NPU tensors: their device communicators;
- everything else: under `torch.compile`, the custom op `sglang::outplace_all_reduce` / `inplace_all_reduce`, whose kernels are registered only for CUDA (and Meta).

With `SGLANG_FORCE_DEVICE_SPYRE=1` the model body runs on Spyre, so `o_proj`'s output is a Spyre tensor. It skips the CPU branch, there's no Spyre communicator, and the compiled graph emits the CUDA-only op. torch-spyre's compiled fallback runs it eagerly on Spyre tensors and the dispatcher has no kernel. sglang-spyre also never creates a process group with a Spyre backend: the TP group is gloo only.

## How spyre-inference does it

`spyre_inference/distributed/spyre_communicator.py` (`SpyreCommunicator`, selected by `platform.py:620`):

- Process groups use `dist_backend = "cpu:gloo,spyre:spyreccl"` (`platform.py:282`), so Spyre tensors go to spyreccl.
- `all_reduce` on a Spyre tensor calls `torch.ops._c10d_functional.all_reduce(input_, "sum", group_name)` followed by `wait_tensor`. torch-spyre lowers that to `spyre::all_reduce_async` inside the compiled graph, and it falls back to eager spyreccl outside it. It is out-of-place on purpose: an in-place op that declares no mutation is miscompiled under functionalization.
- `all_gather` pads the gathered dim to a multiple of 64 elements (libspyre_comms transfers 64-element chunks; an unaligned shard shifts later ranks' data and, on comms build 121, faults the card).
- `reduce_scatter` has no Spyre implementation.
- TP>1 is float16 only (`platform.py:1074`): torch-spyre's all-reduce doesn't support bfloat16.

## Proposed fix

1. Create the TP process groups with a `spyre:spyreccl` backend next to gloo, in `init_backend` or by patching SGLang's distributed init.
2. Route Spyre tensors in `GroupCoordinator.all_reduce` (and `all_gather`) to the functional collectives, as `SpyreCommunicator` does, before SGLang falls through to its CUDA custom op. This is a `sglang_oot_patches` patch or a communicator hook.
3. Reject TP>1 with bfloat16, as spyre-inference does.
4. Remove the "TP=1 only" line in `platform.py` once TP2 and TP4 pass.

Check the other collective call sites too: `down_proj` (row-parallel, all-reduce), `VocabParallelEmbedding` (stays on CPU, so the gloo path should hold), and the logits all-gather if `lm_head` runs on Spyre.

## Acceptance

- Before serving, run torch-spyre's `tests/distributed/test_all_reduce_compiled.py` and `test_allreduce.py` at `--nproc-per-node 2` and `4` on the target cards. An older spyre-comms (217.435e481) segfaulted in all-reduce on Z VFs, while 221.8e6c6b0 passed.
- TP2 and TP4 serves of granite-3.3-8b-instruct at the baseline flags above reach healthy, and the 5 chat probes and 5 MMLU items match TP1.
- TP4 at 32768 context × 32 sequences (pool 131072) passes the L/B/P limits checks (`s390x-results-2026-11-26/scripts/10_limits.sh 4 32768 32 131072 LBP`).

## Follow-up: HMLT overflow at TP2 on VFs (2026-12-09)

With the all-reduce in place (commit 132237a, spyre-comms 2.1.0 build 286 on ocpai4 VFs), TP1 and TP4 passed, but TP2 died on the second chat probe (77-token prefill) on every rank:

```
RuntimeError: HDMA (VF): Exceeded HMLT size 1024 for signal/wait messages (data)
```

- **Cause:** spyre-comms gives each peer pair a fixed table of signal/wait message slots on VFs, sized once at init as max(`SPYRE_COMMS_HDMA_VF_MAX_MESSAGES`, 4 × the first compiled graph's p2p count), default 1024. At TP2 all of a graph's messages go to the one peer; at TP4 they spread over three peers, so TP4 stays under the limit. PFs don't use this table, which is why x86 pods and spyre-inference CI (`FLEX_DEVICE: PF`) never hit it. spyre-inference has no handling of its own for it.
- **Workaround:** set `SPYRE_COMMS_HDMA_VF_MAX_MESSAGES=4096` before launch (TP workers inherit it). With it, TP2 passed serve and all 5 chat probes. The Z scripts' `common.sh` now sets it by default when `FLEX_DEVICE=VF`.
- **Result:** the 5 chat probe outputs are identical across TP1, TP2 and TP4. TP4 passed `10_limits.sh 4 32768 32 131072 LBP` (L/B/P all pass, 32 concurrent requests reached).
- **MMLU (2026-12-09 rerun):** on the five MMLU items, TP1 and TP4 match x86 SGLang; TP2 flips one near-tie item (`abstract_algebra`, to the gold answer). Decode is about 1.6x faster at TP2 and 2x at TP4 than TP1. Details in `BENCHMARK.md`.
- **Open:** 4096 is enough for these probes, not a proven bound for longer prefills. A larger table or a per-graph sizing in spyre-comms would remove the guesswork.

## Related

- On a host with fewer NUMA nodes than TP ranks, SGLang's CPU device path asserts in `numa_utils.init_threads_binding` unless `SGLANG_CPU_OMP_THREADS_BIND` gives each rank its cores. The s390x scripts set it with `cpu_bind` in `common.sh`. sglang-spyre could set it by default for Spyre: split the CPUs evenly per rank when the variable is unset and there are more ranks than NUMA nodes.
- `--device spyre` would skip that thread binding but doesn't work yet: it crashes while building the model (`custom_ops/__init__.py:146-149`).
