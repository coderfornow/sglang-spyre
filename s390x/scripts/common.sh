# Phase D (2026-12-10): sourced by every step script. Venv chosen by $VENV (default: sglang venv).
unset PYTHONPATH
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export HF_HOME=/work/hf UV_CACHE_DIR=/work/cache/uv PIP_CACHE_DIR=/work/cache/pip RPM_CACHE_DIR=/work/cache/rpm-cache
export SRC=/work/src/sglang-spyre-tp SI=/work/src/spyre-inference-a0ef TS=/work/src/torch-spyre-af3e
export SPYRE_LIBS=/work/cache/spyre-libs-1208 VSS=/work/cache/venv-ss-1210 VSI=/work/cache/venv-si-1210
export RES=/work/pd/res PDS=/work/pd/scripts
mkdir -p $RES
[ -x ${VENV:-$VSS}/bin/python ] && source ${VENV:-$VSS}/bin/activate
git config --global --add safe.directory '*' 2>/dev/null
spyre_env() { [ -f $SPYRE_LIBS/env.sh ] && { set +u; source $SPYRE_LIBS/env.sh >/dev/null 2>&1; }; }
st() { echo "$(date '+%F %T') $*" | tee -a $RES/STATUS; }
aiu_topo() { rm -f /tmp/etc/ibm/spyre/topo.json; set +u; source /etc/profile.d/ibm-aiu-setup.sh >/dev/null 2>&1; }
export SGLANG_WARMUP_TIMEOUT=5400
# spyre-comms HDMA VF message table: default 1024 overflows at TP2 on VFs (HMLT error)
if [ "${FLEX_DEVICE:-}" = VF ]; then export SPYRE_COMMS_HDMA_VF_MAX_MESSAGES=${SPYRE_COMMS_HDMA_VF_MAX_MESSAGES:-4096}; fi
