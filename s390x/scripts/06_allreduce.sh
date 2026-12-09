#!/bin/bash
# torch-spyre af3ec04a distributed all-reduce tests at N=2 and 4 (ocpai4 skill: check TP>1 in ~20s before a long serve).
# Runs a copy of tests/ outside the checkout: the checkout's root conftest.py would put its source torch_spyre (no _C) first on sys.path.
source /work/pd/scripts/common.sh
spyre_env
rm -f /tmp/etc/ibm/spyre/topo.json
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
C=$TS
rm -rf /work/cache/ts-tests; mkdir -p /work/cache/ts-tests; cp -r $C/tests /work/cache/ts-tests/
T=/work/cache/ts-tests/tests/distributed
export PYTHONPATH=/work/cache/ts-tests/tests; mkdir -p $RES/allreduce; cd $T
for N in 2 4; do
  for t in test_allreduce.py test_all_reduce_compiled.py; do
    st "allreduce N=$N $t START"
    AIU_WORLD_SIZE=$N SPYRE_DEVICES=$(seq -s, 0 $((N-1))) timeout 900 torchrun --nproc-per-node $N -m pytest -q -x -p no:cacheprovider $t > $RES/allreduce/${t%.py}.N$N.log 2>&1
    st "allreduce N=$N $t rc=$? $(grep -hE '[0-9]+ (passed|failed)' $RES/allreduce/${t%.py}.N$N.log | sort | uniq -c | tr '\n' ' ')"
  done
done
st "allreduce DONE"
