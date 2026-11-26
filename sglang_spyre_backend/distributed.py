"""Tensor-parallel collectives on Spyre, after spyre-inference's SpyreCommunicator.

SGLang runs with ``device="cpu"`` here (the model body is moved to Spyre after
load), so it would build its process groups with plain gloo and send Spyre
tensors to ``dist.all_reduce`` on them. Two changes:

- the ``cpu`` device's process-group backend becomes ``cpu:gloo,spyre:spyreccl``,
  so each group routes Spyre tensors to spyreccl and CPU tensors to gloo;
- ``GroupCoordinator.all_reduce`` sends a Spyre tensor through
  ``torch.ops._c10d_functional.all_reduce``, which runs eagerly on spyreccl and
  which torch-spyre lowers to ``spyre::all_reduce_async`` inside the per-block
  compiled graphs. It is out of place: SGLang's in-place custom op hides the
  mutation from functionalization under torch.compile.

CPU tensors (embedding, host logits) keep SGLang's path.
"""

import logging

logger = logging.getLogger(__name__)

SPYRE_DIST_BACKEND = "cpu:gloo,spyre:spyreccl"
_INSTALLED = False


def install_tp_collectives() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    import torch
    from sglang.srt.distributed import parallel_state
    from sglang.srt.platforms import device_mixin

    device_mixin._DEVICE_TO_DISTRIBUTED_BACKEND["cpu"] = SPYRE_DIST_BACKEND

    GroupCoordinator = parallel_state.GroupCoordinator
    orig_init = GroupCoordinator.__init__
    orig_all_reduce = GroupCoordinator.all_reduce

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

    GroupCoordinator.__init__ = __init__
    GroupCoordinator.all_reduce = all_reduce
    _INSTALLED = True
    logger.info("Spyre TP collectives installed (backend %s)", SPYRE_DIST_BACKEND)
