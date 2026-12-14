"""TP collectives probe: SGLang's GroupCoordinator, patched by distributed.py.

Run under torchrun, one rank per card (tests/test_tp_collectives.py does this):

    source ~/spyre-libs/env.sh
    torchrun --nproc-per-node 2 tests/tp_collectives_probe.py

Checks, on a real spyreccl group, that a Spyre tensor's all_reduce (eager and
compiled) and all_gather (aligned and padded) match the CPU reference, and that
a CPU tensor still reduces over gloo. Modeled on spyre-inference
tests/probes/tp_probe.py.
"""

import os

import torch
import torch_spyre

torch_spyre._autoload()

from sglang.srt.distributed import parallel_state  # noqa: E402

from sglang_spyre_backend import distributed  # noqa: E402


def main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.spyre.set_device(local_rank)

    distributed.install_tp_collectives()
    assert distributed._INSTALLED
    parallel_state.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method="env://",
        local_rank=local_rank,
        backend=distributed.SPYRE_DIST_BACKEND,
    )
    group = parallel_state.get_parallel().world_group
    assert group._spyre_group_name is not None
    dev = torch.device("spyre")
    total = float(sum(range(1, world_size + 1)))

    def check(name, got, want):
        torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1e-3)
        if rank == 0:
            print(f"ok {name}", flush=True)

    # all_reduce, eager, native rank-2 shape (#1448: no flatten).
    x = torch.full((8, 4096), float(rank + 1), dtype=torch.float16)
    check("all_reduce eager", group.all_reduce(x.to(dev)), torch.full_like(x, total))

    # all_reduce inside a compiled graph, as in a decoder block.
    @torch.compile(dynamic=False)
    def block(t):
        return group.all_reduce(t * 2.0) + 1.0

    check("all_reduce compiled", block(x.to(dev)), torch.full_like(x, 2 * total + 1.0))

    # all_gather, eager: 64-aligned along dim, then a padded (unaligned) shard.
    for cols in (128, 100):
        y = torch.full((4, cols), float(rank + 1), dtype=torch.float16)
        want = torch.cat(
            [torch.full((4, cols), float(r + 1), dtype=torch.float16) for r in range(world_size)],
            dim=-1,
        )
        check(f"all_gather eager cols={cols}", group.all_gather(y.to(dev), dim=-1), want)

    # CPU tensors keep SGLang's gloo path.
    c = torch.full((16,), float(rank + 1))
    check("all_reduce cpu", group.all_reduce(c), torch.full_like(c, total))

    torch.distributed.barrier(group=group.cpu_group)
    if rank == 0:
        print("TP PROBE PASS", flush=True)


if __name__ == "__main__":
    main()
