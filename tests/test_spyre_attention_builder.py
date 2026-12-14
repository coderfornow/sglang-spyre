"""Card-free checks on the ported attention metadata builder, write index and kernels.

The kernels walk pages with torch-spyre's ``for_each_tile`` and the builder declares
page ranges through torch-spyre, so a comparison against dense attention needs a card.
What stays here needs neither.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from sglang_spyre_backend import spyre_attention as sa
from sglang_spyre_backend.ops.batched_decode import _merge_entry_local, batched_decode_kernel
from sglang_spyre_backend.ops.page_attn_prefill import page_attn_prefill_kernel
from sglang_spyre_backend.ops.reshape_and_cache import reshape_and_cache_kernel

BLOCK = 64


@dataclass(frozen=True)
class _Cfg:
    block_size: int = BLOCK
    max_model_len: int = 1024
    max_num_batched_tokens: int = 512
    max_num_seqs: int = 1


@pytest.fixture(autouse=True)
def _host_convert(monkeypatch):
    # Host stand-in for the device transfer.
    monkeypatch.setattr(
        sa,
        "convert",
        lambda t, device=None, dtype=None, device_layout=None, dynamic=None: t,
    )


def test_head_major_write_index_layout():
    impl = sa.SpyreHeadMajorAttention(
        num_heads=4, num_kv_heads=2, head_size=64, scale=1.0, block_size=BLOCK, staging_rows=8
    )
    idx = impl.kv_write_index(torch.tensor([0, 1, 64, 130]), torch.device("cpu"))
    # Row (block * KV + h) * block_size + offset.
    assert idx[0].tolist() == [0, 1, 128, 258]
    assert idx[1].tolist() == [64, 65, 192, 322]


def test_builder_rejects_unaligned_block_size():
    with pytest.raises(ValueError, match="multiple of 64"):
        sa.SpyreAttentionMetadataBuilder(
            sa.GroupSpec(4, 2, 64, None), _Cfg(block_size=96), torch.float32
        )


# Upstream tests/attention/test_attn_kernel_keyword_only.py.
@pytest.mark.parametrize(
    "kernel",
    [
        page_attn_prefill_kernel,
        batched_decode_kernel,
        _merge_entry_local,
    ],
)
def test_kernel_rejects_positional_arguments(kernel):
    with pytest.raises(TypeError, match="positional argument"):
        kernel(None)


def test_store_takes_kv_scales_by_keyword_only():
    with pytest.raises(TypeError, match="positional argument"):
        reshape_and_cache_kernel(None, None, None, None, None, 0.25, 0.5)
