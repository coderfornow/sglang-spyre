"""Tensor-parallel collectives on Spyre, after spyre-inference's SpyreCommunicator.

SGLang runs with ``device="cpu"`` here (the model body is moved to Spyre after
load), so it would build its process groups with plain gloo and send Spyre
tensors down its CUDA paths (``sglang::outplace_all_reduce``, pynccl). Changes:

- the ``cpu`` device's process-group backend becomes ``cpu:gloo,spyre:spyreccl``,
  so each group routes Spyre tensors to spyreccl and CPU tensors to gloo;
- ``GroupCoordinator.all_reduce`` sends a Spyre tensor through
  ``torch.ops._c10d_functional.all_reduce`` in its native shape (#1448). That
  runs eagerly on spyreccl, and torch-spyre lowers it to ``spyre::all_reduce_async``
  inside the per-block compiled graphs. It is out of place: SGLang's in-place
  custom op hides the mutation from functionalization under torch.compile;
- ``GroupCoordinator.all_gather`` gets upstream's Spyre path (64-element
  alignment); ``reduce_scatter`` on a Spyre tensor raises.

CPU tensors (embedding, host logits) keep SGLang's path.

Must be installed before ``bootstrap.init_parallel_runtime`` builds the groups:
``activate()`` hooks it onto the import of ``parallel_state`` in every process.
``init_backend()`` runs after the groups exist, too late for the backend string
and the group-name lookup.
"""

import logging
import os
import sys

logger = logging.getLogger(__name__)

SPYRE_DIST_BACKEND = "cpu:gloo,spyre:spyreccl"

# libspyre_comms allgather moves each rank's buffer in 64-element chunks along
# the gathered dim; an unaligned shard comes back shifted (and faulted the card
# on comms build 121). See spyre-inference spyre_communicator.py.
_GATHER_ALIGN = 64

_INSTALLED = False


def _all_gather_spyre(group, input_, dim):
    import torch
    import torch.distributed as dist

    from sglang_spyre_backend.custom_ops.utils import convert

    world = group.world_size
    dim = dim % input_.dim()

    if torch.compiler.is_compiling():
        # Lowers to spyre::all_gather_async, which needs a 64-aligned shard.
        if input_.numel() % _GATHER_ALIGN:
            raise ValueError(
                f"compiled all_gather needs a shard numel divisible by {_GATHER_ALIGN} "
                f"(got {input_.numel()})"
            )
        size = input_.shape
        out = torch.ops._c10d_functional.all_gather_into_tensor(
            input_, world, group._spyre_group_name
        )
        out = torch.ops._c10d_functional.wait_tensor(out)
        out = out.reshape((world, *size)).movedim(0, dim)
        return out.reshape((*size[:dim], world * size[dim], *size[dim + 1 :]))

    # Eager: the functional form hits allgather_into_tensor_coalesced, which
    # spyreccl rejects, so use the list form.
    orig = input_.shape[dim]
    pad = (-orig) % _GATHER_ALIGN
    if not pad:
        if not input_.is_contiguous():
            input_ = input_.contiguous()
        outs = [torch.empty_like(input_) for _ in range(world)]
        dist.all_gather(outs, input_, group=group.device_group)
        return torch.cat(outs, dim=dim)

    # Pad, strip and concatenate on CPU: torch-spyre cannot express an
    # unaligned tail offset, and Spyre narrow corrupts memory.
    pad_spec = [0, 0] * (input_.dim() - dim - 1) + [0, pad]
    padded = convert(
        torch.nn.functional.pad(convert(input_, device="cpu"), pad_spec),
        device=input_.device,
    )
    outs = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(outs, padded, group=group.device_group)
    stripped = [convert(o, device="cpu").narrow(dim, 0, orig) for o in outs]
    return convert(torch.cat(stripped, dim=dim), device=input_.device)


def install_tp_collectives() -> None:
    """Patch SGLang's GroupCoordinator for Spyre tensors. No-op at TP=1."""
    global _INSTALLED
    if _INSTALLED or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return

    import torch

    # Read from sys.modules: this can run while sglang.srt.distributed is
    # still mid-import (activate() is triggered from inside SGLang's imports).
    parallel_state = sys.modules["sglang.srt.distributed.parallel_state"]
    from sglang.srt.platforms import device_mixin

    device_mixin._DEVICE_TO_DISTRIBUTED_BACKEND["cpu"] = SPYRE_DIST_BACKEND

    GroupCoordinator = parallel_state.GroupCoordinator
    orig_init = GroupCoordinator.__init__
    orig_all_reduce = GroupCoordinator.all_reduce
    orig_all_gather = GroupCoordinator.all_gather
    orig_reduce_scatter = GroupCoordinator.reduce_scatter

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        # Resolved once: a ProcessGroup object in dynamo's path breaks the trace.
        self._spyre_group_name = None
        if self.device_group is not None and self.world_size > 1:
            from torch.distributed._functional_collectives import _resolve_group_name

            self._spyre_group_name = _resolve_group_name(self.device_group)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        name = getattr(self, "_spyre_group_name", None)
        if name is None or input_.device.type != "spyre":
            return orig_all_reduce(self, input_)
        out = torch.ops._c10d_functional.all_reduce(input_, "sum", name)
        return torch.ops._c10d_functional.wait_tensor(out)

    def all_gather(self, input_, dim=-1, output_tensor_list=None):
        if (
            getattr(self, "_spyre_group_name", None) is None
            or input_.device.type != "spyre"
            or output_tensor_list is not None
        ):
            return orig_all_gather(self, input_, dim, output_tensor_list)
        return _all_gather_spyre(self, input_, dim)

    def reduce_scatter(self, output, input_list):
        if getattr(self, "_spyre_group_name", None) is not None and output.device.type == "spyre":
            raise NotImplementedError("reduce_scatter has no Spyre implementation")
        return orig_reduce_scatter(self, output, input_list)

    GroupCoordinator.__init__ = __init__
    GroupCoordinator.all_reduce = all_reduce
    GroupCoordinator.all_gather = all_gather
    GroupCoordinator.reduce_scatter = reduce_scatter
    _INSTALLED = True
    logger.info("Spyre TP collectives installed (backend %s)", SPYRE_DIST_BACKEND)
