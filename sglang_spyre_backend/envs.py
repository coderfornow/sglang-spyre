# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre ``SPYRE_*`` knobs read by the code ported from spyre-inference.

Ported from ``spyre_inference/envs.py`` at
``a0ef6c76`` with the same names, defaults and
caching, so a knob documented there means the same thing here. Knobs that only
steer vLLM's runner or scheduler (device mapping, model-runner selection,
partial prefills, the TP logits gather, the compile guard) are left out.
"""

import os
from typing import Any, Callable

_cache: dict[str, Any] = {}


environment_variables: dict[str, Callable[[], Any]] = {
    # Granularity of the decoder's torch.compile graph:
    #  - "block": compile one transformer block at a time (default)
    #  - "model": compile the whole model as a single graph
    "SPYRE_COMPILE_GRANULARITY": lambda: os.getenv("SPYRE_COMPILE_GRANULARITY") or "block",
    # When "1", wrap attention forward/softmax in torch.profiler.record_function
    # spans for kineto trace capture. Off by default: profiled runs are not
    # wall-clock comparable.
    "SPYRE_ATTN_PROFILING": lambda: bool(int(os.getenv("SPYRE_ATTN_PROFILING", "0"))),
    # Comma-separated query_len buckets to record, unset uses the default buckets
    # [1] + multiples of min(512, max_num_batched_tokens) up to max_num_batched_tokens.
    "SPYRE_ATTN_QUERY_BUCKETS": lambda: os.getenv("SPYRE_ATTN_QUERY_BUCKETS"),
    # Comma-separated num_seqs buckets for the batched decode kernel, unset uses the
    # default buckets of powers of two from 1 up to max_num_seqs.
    "SPYRE_ATTN_NUM_SEQS_BUCKETS": lambda: os.getenv("SPYRE_ATTN_NUM_SEQS_BUCKETS"),
    # Core cap for the attention compile only, leaving the rest of the model on all 32.
    # "0" (default) lets the LX path pick its own cap and leaves the others uncapped.
    "SPYRE_ATTN_MAX_CORES": lambda: int(os.getenv("SPYRE_ATTN_MAX_CORES", "0")),
    # When "1" (default), a decode batch spanning several KV buckets runs one batched
    # dispatch per bucket group instead of padding every sequence to the longest.
    "SPYRE_JAGGED_DECODE": lambda: bool(int(os.getenv("SPYRE_JAGGED_DECODE", "1"))),
    # The most chunks, the for_each_tile loop count, one shared-slot batched decode call runs:
    # "32" by default. A shorter range costs every launch less host time; a batch needing more
    # chunks runs as several calls. Raised to what one max_model_len sequence needs if it is
    # below. "0" or below: no cap, the range reaches what max_num_seqs sequences at
    # max_model_len need, so a batch never splits.
    "SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS": lambda: int(
        os.getenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "32")
    ),
    # When "1" (default), build each linear layer's transposed weight on the host in
    # blocks of source rows. A plain `w.t().contiguous()` copies on one thread; the
    # blocked copy runs on torch's CPU threads and cuts model load time. Bit-identical.
    # Set to "0" when torch runs far more threads than the CPUs it gets (e.g. with
    # SPYRE_UPDATE_THREAD_CONFIG=0 in a CPU-limited pod): there it is slower.
    "SPYRE_BLOCKED_TRANSPOSE": lambda: bool(int(os.getenv("SPYRE_BLOCKED_TRANSPOSE", "1"))),
    # When "1", reuse compiled Spyre kernels across processes by caching them on
    # disk. Off by default. TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 disables the cache
    # even when this flag is enabled.
    "SPYRE_KERNEL_CACHE": lambda: os.getenv("SPYRE_KERNEL_CACHE", "0") == "1",
    # Largest packed-token count handled by a compiled loop of single-token gathered kernels.
    # Larger batches use one all-expert kernel because its fixed weight-read cost is amortized.
    # "8" (default) is measured on gemma-4-26B-A4B: gathered wins up to 8 at TP1 and TP4.
    "SPYRE_MOE_GATHERED_MAX_TOKENS": lambda: int(os.getenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "8")),
    # Override the automatically selected hidden-axis chunk count for gathered MoE. Unset
    # derives it from top_k, stick alignment and the core count.
    "SPYRE_MOE_CHUNKS": lambda: (
        int(value) if (value := os.getenv("SPYRE_MOE_CHUNKS")) is not None else None
    ),
    # Threads that relayout and copy the routed-expert stacks of different MoE layers to the
    # device at the same time during load. "0" (default) uses min(8, torch threads), this
    # worker's share of the CPU budget, at most 16; "1" prepares one layer after another.
    "SPYRE_MOE_PREP_THREADS": lambda: int(os.getenv("SPYRE_MOE_PREP_THREADS", "0")),
    # CPU budget used to size thread pools. "0" (default) auto-detects the budget
    # (cgroup CPU quota, then physical core count).
    "SPYRE_NUM_CPUS": lambda: int(os.getenv("SPYRE_NUM_CPUS", "0")),
    # When "1" (default), clamp the CPU threading env vars (OMP_NUM_THREADS and
    # friends) to the detected budget to avoid thread oversubscription in
    # CPU-limited containers. Set to "0" to leave them untouched and only warn.
    "SPYRE_UPDATE_THREAD_CONFIG": lambda: bool(int(os.getenv("SPYRE_UPDATE_THREAD_CONFIG", "1"))),
}


def __getattr__(name: str) -> Any:
    if name in _cache:
        return _cache[name]
    if name in environment_variables:
        value = environment_variables[name]()
        _cache[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def clear_env_cache() -> None:
    """Drop cached values so the next access re-reads the environment."""
    _cache.clear()
