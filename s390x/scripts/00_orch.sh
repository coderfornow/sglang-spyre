#!/bin/bash
# Phase D orchestrator: build, then the x86 Phase C checks on Z. Steps can be skipped with SKIP="build allreduce ...".
source /work/pd/scripts/common.sh
st "ORCH START $(hostname)"
has() { [[ " $SKIP " != *" $1 "* ]]; }
has build && { bash $PDS/01_build.sh || { st "ORCH STOP build failed"; exit 1; }; }
has allreduce && bash $PDS/06_allreduce.sh
has serve && for tp in 1 2 4; do bash $PDS/05_serve.sh $tp; done
has limits && bash $PDS/10_limits.sh 4 32768 32 131072 LBP
st "ORCH DONE"
