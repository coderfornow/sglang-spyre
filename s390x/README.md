# IBM Z (s390x) validation scripts

These scripts produced the TP1/TP2/TP4 results in
[`../BENCHMARK.md`](../BENCHMARK.md) (raw files in
[`../benchmarks/2026-12-09-s390x-tp/`](../benchmarks/2026-12-09-s390x-tp/)).
They ran inside the `spyre-inference-devel:snap-latest-patched` container on
4 Spyre VFs, with a host directory mounted at `/work`.

## Layout they expect

`common.sh` sets the paths; edit it for another machine.

| Path | Contents |
|---|---|
| `/work/src/sglang-spyre-tp` | this repository |
| `/work/src/spyre-inference-a0ef`, `/work/src/torch-spyre-af3e` | spyre-inference `a0ef6c76`, torch-spyre `af3ec04a` |
| `/work/cache/spyre-libs-1208` | pinned RPMs (`spyre-rpms.lock`), unpacked by `01_build.sh` |
| `/work/cache/venv-ss-1210`, `/work/cache/venv-si-1210` | SGLang and vLLM venvs |
| `/work/pd/scripts` | these scripts |
| `/work/pd/res` | results; every step appends to `res/STATUS` |

`01_build.sh` needs an env file (default `/root/.artifactory_env`, or set
`ARTIFACTORY_ENV`) that defines `ARTIFACTORY_TOKEN`, `ARTIFACTORY_URL` and
`ARTIFACTORY_RPM_REPO`.

## Steps

| Script | Does |
|---|---|
| `00_orch.sh` | Runs everything in order; `SKIP="build allreduce ..."` skips steps |
| `01_build.sh` | Pinned RPMs, both venvs (seeded from `/wheelhouse`), import and card checks |
| `06_allreduce.sh` | torch-spyre eager and compiled all-reduce tests at 2 and 4 ranks |
| `05_serve.sh <tp>` | Serve granite-3.3-8b-instruct at that TP; chat probes (`08_chat_probe.py`), MMLU (`09_mmlu_serve.py`, `mmlu_cases.json`) and `TIMINGS` |
| `10_limits.sh <tp> <ctx> <seqs> <pool> LBP` | Long-context, batch and parity checks (`10_limits_client.py`) |
| `00_rerun.sh` | Reruns `05_serve.sh` at TP1/2/4 and writes `compare_tp.txt` |

Run them detached, e.g.
`podman exec -d <container> bash -c "setsid nohup bash /work/pd/scripts/00_orch.sh > /work/pd/orch.log 2>&1 < /dev/null"`,
and follow `res/STATUS`.

On VFs `common.sh` sets `SPYRE_COMMS_HDMA_VF_MAX_MESSAGES=4096`; TP2 fails
without it (see
[`../docs/issues/tp-gt1-spyre-all-reduce.md`](../docs/issues/tp-gt1-spyre-all-reduce.md)).
