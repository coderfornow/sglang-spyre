#!/bin/bash
# Phase D build: pinned RPMs (main_snap_2026_12_08_04) -> spyre-libs-1208; sglang venv (132237a); vLLM venv (spyre-inference a0ef6c76).
# The image's /app/.venv and RPMs are left untouched.
source /work/pd/scripts/common.sh
deactivate 2>/dev/null; unset VIRTUAL_ENV
O=$RES/build; mkdir -p $O
if [ ! -f $SPYRE_LIBS/env.sh ]; then
  st "rpms START"
  # ARTIFACTORY_ENV must define ARTIFACTORY_TOKEN, ARTIFACTORY_URL and ARTIFACTORY_RPM_REPO.
  ( set -a; source ${ARTIFACTORY_ENV:-/root/.artifactory_env}; set +a
    : "${ARTIFACTORY_URL:?}" "${ARTIFACTORY_RPM_REPO:?}"
    bash $SI/scripts/install-pinned-rpms.sh --lock $SRC/spyre-rpms.lock --prefix $SPYRE_LIBS --cache $RPM_CACHE_DIR ) > $O/01_rpms.log 2>&1
  rc=$?; st "rpms DONE rc=$rc"; [ $rc = 0 ] || exit 1
fi
set +u; source $SPYRE_LIBS/env.sh >/dev/null 2>&1
export SEN_COMMON_HEADERS=$SENTIENT_BASE_INSTALL_DIR/runtime/include MAX_JOBS=24 CMAKE_BUILD_PARALLEL_LEVEL=24 GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1
# Seed with the image's prebuilt s390x wheels (many deps have no s390x wheel on PyPI); keep them through uv sync.
# newest wheel per package only (the wheelhouse holds duplicates, e.g. apache_tvm_ffi)
SEED=$(ls /wheelhouse/*s390x*.whl | grep -vE '/(torch|torch_spyre|torchvision|spyre_inference|vllm|protobuf|pydantic_core)-' | sort -V | awk -F/ '{split($NF,a,"-"); last[a[1]]=$0} END {for (k in last) print last[k]}')
KEEP=$(for w in $SEED; do basename $w | cut -d- -f1; done | sort -u | sed 's/^/--no-install-package /' | tr '\n' ' ')
# soundfile (imported by SGLang at startup) needs libsndfile, absent from the image.
rpm -q libsndfile >/dev/null || dnf install -y -q libsndfile > $O/dnf.log 2>&1
build_venv() {  # name project venv
  local N=$1 P=$2 V=$3
  [ -x $V/bin/python ] || uv venv --python /usr/bin/python3.12 $V > $O/$N.venv.log 2>&1
  uv pip install --python $V/bin/python --no-deps $SEED >> $O/$N.venv.log 2>&1
  cd $P; st "$N uv_sync START"; t0=$(date +%s)
  UV_PROJECT_ENVIRONMENT=$V uv sync --frozen $KEEP > $O/$N.uv_sync.log 2>&1; rc=$?
  st "$N uv_sync DONE rc=$rc secs=$(( $(date +%s)-t0 ))"; [ $rc = 0 ] || return 1
  ( cd / && uv pip install --no-config --python $V/bin/python --no-deps $SEED /wheelhouse/ortools-*.whl ) > $O/$N.extras.log 2>&1
  ( cd / && uv pip install --no-config --python $V/bin/python pytest expecttest ) >> $O/$N.extras.log 2>&1
}
verify() {  # name venv imports
  local N=$1 V=$2
  { echo "== versions"; uv pip list --python $V/bin/python 2>/dev/null | grep -iE "^(torch|torch-spyre|torchvision|sglang|sglang-spyre-backend|vllm|spyre-inference|transformers|tokenizers|protobuf|ortools) "
    SP=$($V/bin/python -c "import sysconfig;print(sysconfig.get_paths()['platlib'])")
    echo "== ldd torch_spyre"; ldd $SP/torch_spyre/_C*.so | grep -E "not found|aiupti|flex|senlib|deeptools|comms"
    echo "== imports"; TORCH_DEVICE_BACKEND_AUTOLOAD=0 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 $V/bin/python -c "$3" 2>&1 | tail -4
    echo "== card round trip"; aiu_topo
    $V/bin/python - <<'PY' 2>&1 | tail -4
import torch, torch_spyre
x = torch.arange(128, dtype=torch.float16).reshape(2, 64)
assert bool(((x.to("spyre") + x.to("spyre")).cpu() == x + x).all())
print("roundtrip_ok")
PY
  } > $O/$N.verify.log 2>&1
  st "$N verify: $(grep -c roundtrip_ok $O/$N.verify.log) roundtrip_ok; $(grep -A1 '== imports' $O/$N.verify.log | tail -1 | cut -c1-160)"
}
build_venv ss $SRC $VSS && verify ss $VSS "import torch, torch_spyre, sglang, sglang_spyre_backend; print('IMPORT_OK sglang', sglang.__version__)"
( cd $SRC && TORCH_DEVICE_BACKEND_AUTOLOAD=0 $VSS/bin/python -m sglang_oot_patches.apply > $O/ss.patches.log 2>&1; st "ss oot patches rc=$?" )
build_venv si $SI $VSI && verify si $VSI "import torch, torch_spyre, vllm, spyre_inference; print('IMPORT_OK vllm', vllm.__version__)"
st "build DONE"
