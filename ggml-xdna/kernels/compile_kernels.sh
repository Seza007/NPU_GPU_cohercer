#!/usr/bin/env bash
# ============================================================================
# ggml-xdna AIE2P kernel build: Peano C++ microkernels + IRON (mlir-aie >= 1.4) -> .xclbin
# ============================================================================
#   1. kernels/aie2p/*.cc  --Peano clang++ (aie2p)-->  $OUT_DIR/build/*.o
#   2. kernels/iron/*.py   --IRON jit compile------->  $OUT_DIR/<name>.xclbin + <name>.insts.bin
#
# Usage:
#   ./kernels/compile_kernels.sh --check | --strict-check
#   ./kernels/compile_kernels.sh [--dtype all|probe|bf16|q4_k|q5_k|q6_k|fa|objs]
#                                [--M n] [--N n] [--K n] [--cols 4|8] [--m-core 32|64] [--n-core 16|32]
#                                [--probe-bytes n] [--probe-mode loopback|passthrough|empty]
#                                [--out-dir DIR] [--hw-test]
#
# `--dtype all` builds: xdma_probe (K0, empty/32 KiB, xdna-probe-safe) + xdma_probe_bw<N>m (loopback bandwidth), xgemm_bf16 (K1), xgemm_q4k + xgemm_q6k (K3a), xgemm_q5k,
# xfa_prefill (K4, if its generator compiles). `--hw-test` loads/runs each artifact on /dev/accel/accel0
# through kernels/iron/xrt_harness.py (pyxrt) and prints G-ENV / G-LAT / G-BW / NMSE.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AIE2P_DIR="${SCRIPT_DIR}/aie2p"
IRON_DIR="${SCRIPT_DIR}/iron"

IRONENV="${GGML_XDNA_IRONENV:-${HOME}/.local/share/ggml-xdna/ironenv}"
OUT_DIR="${GGML_XDNA_KERNEL_CACHE:-${HOME}/.cache/ggml-xdna/kernels}"

CHECK_ONLY=0
STRICT_CHECK=0
HW_TEST=0
DTYPE="all"
SHAPE_M=""
SHAPE_N=""
SHAPE_K=""
NUM_COLS=8
M_CORE=64
N_CORE=""
PROBE_BYTES=16777216
PROBE_MODE="loopback"

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)        CHECK_ONLY=1; shift ;;
        --strict-check) CHECK_ONLY=1; STRICT_CHECK=1; shift ;;
        --hw-test)      HW_TEST=1; shift ;;
        --dtype)        DTYPE="$2"; shift 2 ;;
        --M)            SHAPE_M="$2"; shift 2 ;;
        --N)            SHAPE_N="$2"; shift 2 ;;
        --K)            SHAPE_K="$2"; shift 2 ;;
        --cols)         NUM_COLS="$2"; shift 2 ;;
        --m-core)       M_CORE="$2"; shift 2 ;;
        --n-core)       N_CORE="$2"; shift 2 ;;
        --probe-bytes)  PROBE_BYTES="$2"; shift 2 ;;
        --probe-mode)   PROBE_MODE="$2"; shift 2 ;;
        --out-dir)      OUT_DIR="$2"; shift 2 ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "[compile_kernels] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
BUILD_DIR="${OUT_DIR}/build"

# ----------------------------------------------------------------------------
# Toolchain discovery (mlir-aie 1.4.x wheels: `aiecc`, llvm-aie under site-packages)
# ----------------------------------------------------------------------------
PYTHON_BIN=""
AIECC_BIN=""
PEANO_ROOT="${GGML_XDNA_PEANO_DIR:-}"
PEANO_CLANG=""
MLIR_AIE_ROOT=""

if [[ -x "${IRONENV}/bin/python3" ]]; then
    PYTHON_BIN="${IRONENV}/bin/python3"
fi
for cand in "${IRONENV}/bin/aiecc" "${IRONENV}/bin/aiecc.py"; do
    [[ -x "${cand}" ]] && { AIECC_BIN="${cand}"; break; }
done
if [[ -z "${AIECC_BIN}" ]] && command -v aiecc >/dev/null 2>&1; then AIECC_BIN="$(command -v aiecc)"; fi

if [[ -n "${PYTHON_BIN}" ]]; then
    if [[ -z "${PEANO_ROOT}" ]]; then
        # llvm-aie wheel installs a plain directory (no python package) under site-packages
        SP="$("${PYTHON_BIN}" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
        if [[ -n "${SP}" && -x "${SP}/llvm-aie/bin/clang++" ]]; then PEANO_ROOT="${SP}/llvm-aie"; fi
    fi
    MLIR_AIE_ROOT="$("${PYTHON_BIN}" -I -c 'from aie.utils.config import root_path; print(root_path())' 2>/dev/null || true)"
fi
[[ -n "${PEANO_ROOT}" && -x "${PEANO_ROOT}/bin/clang++" ]] && PEANO_CLANG="${PEANO_ROOT}/bin/clang++"

HAS_AIE_PY=0
if [[ -n "${PYTHON_BIN}" ]] && "${PYTHON_BIN}" -I -c "import aie.iron, ml_dtypes" >/dev/null 2>&1; then HAS_AIE_PY=1; fi
HAS_XRT=0
if compgen -G "/usr/lib/libxrt_coreutil.so*" >/dev/null || [[ -f /opt/xilinx/xrt/lib/libxrt_coreutil.so ]]; then HAS_XRT=1; fi
PEANO_HAS_AIE2P=0
if [[ -n "${PEANO_CLANG}" ]] && "${PEANO_CLANG}" --print-targets 2>/dev/null | grep -q "aie2p"; then PEANO_HAS_AIE2P=1; fi

print_status() {
    echo "=== ggml-xdna AIE2P Kernel Toolchain Status ==="
    echo "  IRONENV       : ${IRONENV} ($([[ -d "${IRONENV}" ]] && echo FOUND || echo "NOT INSTALLED"))"
    echo "  python        : ${PYTHON_BIN:-MISSING}"
    echo "  aie.iron      : $([[ ${HAS_AIE_PY} -eq 1 ]] && echo OK || echo MISSING)"
    echo "  aiecc         : ${AIECC_BIN:-MISSING}"
    echo "  Peano clang++ : ${PEANO_CLANG:-MISSING} (aie2p target: $([[ ${PEANO_HAS_AIE2P} -eq 1 ]] && echo yes || echo no))"
    echo "  mlir-aie root : ${MLIR_AIE_ROOT:-MISSING}"
    echo "  XRT runtime   : $([[ ${HAS_XRT} -eq 1 ]] && echo OK || echo MISSING)"
    echo "  Output cache  : ${OUT_DIR}"
}

TOOLCHAIN_OK=0
if [[ ${HAS_AIE_PY} -eq 1 && -n "${AIECC_BIN}" && -n "${PEANO_CLANG}" && ${PEANO_HAS_AIE2P} -eq 1 && -n "${MLIR_AIE_ROOT}" ]]; then
    TOOLCHAIN_OK=1
fi

if [[ ${CHECK_ONLY} -eq 1 ]]; then
    print_status
    if [[ ${TOOLCHAIN_OK} -eq 1 ]]; then
        echo "STATUS: READY (aiecc + Peano aie2p + aie.iron detected)"
        exit 0
    fi
    echo "STATUS: INCOMPLETE (run scripts/setup_ironenv.sh --install --yes)"
    [[ ${STRICT_CHECK} -eq 1 ]] && exit 1
    exit 0
fi

if [[ ${TOOLCHAIN_OK} -ne 1 ]]; then
    print_status >&2
    echo "[compile_kernels] ERROR: missing MLIR-AIE / Peano toolchain. Run scripts/setup_ironenv.sh --install --yes" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" "${BUILD_DIR}"
export PATH="${IRONENV}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
# IRON's JIT cache is keyed on kernel *paths*, not object contents: a stale hit would silently
# return an xclbin built against an older .o (observed). Always build against a private empty cache.
export NPU_CACHE_HOME="${BUILD_DIR}/npu_cache"
rm -rf "${NPU_CACHE_HOME}"
export GGML_XDNA_KOBJ_DIR="${BUILD_DIR}"
export GGML_XDNA_KERNEL_CACHE="${OUT_DIR}"

# ----------------------------------------------------------------------------
# Step 1: Peano C++ -> .o  (flags follow mlir-aie's makefile-common PEANOWRAP2P_FLAGS)
# ----------------------------------------------------------------------------
PEANO_FLAGS=(
    --target=aie2p-none-unknown-elf -O2 -std=c++20 -DNDEBUG
    -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body
    "-I${MLIR_AIE_ROOT}/include" -D__AIE_API_AIE_ADF_HPP__ --system-header-prefix=aie_api/
    -ffunction-sections -fdata-sections -fstack-size-section
    "-I${AIE2P_DIR}"
)

compile_obj() {
    local src="$1" obj="$2"
    echo "[peano] $(basename "${src}") -> ${obj##*/}"
    "${PEANO_CLANG}" "${PEANO_FLAGS[@]}" -c "${src}" -o "${BUILD_DIR}/${obj}"
    # Guard against the silent host-shim false pass: the AIE2P target macro must be defined.
    if ! "${PEANO_CLANG}" --target=aie2p-none-unknown-elf -dM -E -x c++ /dev/null | grep -q "__AIEARCH__"; then
        echo "[compile_kernels] ERROR: Peano does not define __AIEARCH__; kernels would compile the HOST shim" >&2
        exit 1
    fi
}

KERNEL_SRCS=(mm_bf16:mm_bf16.o deq_q4k:deq_q4k.o deq_q5k:deq_q5k.o deq_q6k:deq_q6k.o deq_q80_q40:deq_q80_q40.o fa_prefill:fa_prefill.o)
for ent in "${KERNEL_SRCS[@]}"; do
    src="${ent%%:*}"; obj="${ent##*:}"
    if [[ -f "${AIE2P_DIR}/${src}.cc" ]]; then compile_obj "${AIE2P_DIR}/${src}.cc" "${obj}"; fi
done
[[ "${DTYPE}" == "objs" ]] && { echo "[compile_kernels] kernel objects in ${BUILD_DIR}"; exit 0; }

# ----------------------------------------------------------------------------
# Step 2: IRON generators -> xclbin + insts
# ----------------------------------------------------------------------------
FAILED=()
BUILT=()

run_iron() {
    local name="$1" script="$2"; shift 2
    local xclbin="${OUT_DIR}/${name}.xclbin" insts="${OUT_DIR}/${name}.insts.bin"
    echo "[iron] ${name}: $(basename "${script}") $*"
    rm -f "${xclbin}" "${insts}"
    local log="${BUILD_DIR}/${name}.log"
    if "${PYTHON_BIN}" "${IRON_DIR}/${script}" "$@" --xclbin-path "${xclbin}" --insts-path "${insts}" >"${log}" 2>&1 \
        && [[ -s "${xclbin}" && -s "${insts}" ]]; then
        [[ -z "${GGML_XDNA_KEEP_PRJ:-}" ]] && rm -rf "${OUT_DIR}/${name}.prj"   # aiecc workdir (set GGML_XDNA_KEEP_PRJ=1 to keep)
        echo "[ok]   ${name}: $(stat -c %s "${xclbin}") B xclbin, $(stat -c %s "${insts}") B insts"
        BUILT+=("${name}")
        return 0
    fi
    echo "[FAIL] ${name} (log: ${log})" >&2
    grep -E "error|Error" "${log}" | grep -v "called from" | head -5 >&2 || true
    FAILED+=("${name}")
    return 1
}

build_target() {
    local t="$1"
    case "${t}" in
        probe)
            # xdma_probe.xclbin = `empty` mode (4 KiB x cols = 32 KiB): safe for `xdna-probe --xclbin`, whose
            # G-LAT/G-BW stages use 64 KiB BOs - a larger transfer would overrun them on the NPU (core dump seen).
            run_iron xdma_probe xdma_probe.py --cols "${NUM_COLS}" --mode empty || true
            # Bandwidth variant: the transfer size is baked into the instruction stream, so the name carries it.
            # Use it ONLY with kernels/iron/xrt_harness.py dma (sizes its BOs correctly), never with xdna-probe.
            run_iron "xdma_probe_bw$((PROBE_BYTES >> 20))m" xdma_probe.py --cols "${NUM_COLS}" --bytes "${PROBE_BYTES}" \
                --mode "${PROBE_MODE}" || true
            ;;
        bf16)
            run_iron xgemm_bf16 xgemm_bf16.py --M "${SHAPE_M:-256}" --N "${SHAPE_N:-256}" --K "${SHAPE_K:-256}" \
                --cols "${NUM_COLS}" --m-core "${M_CORE}" || true
            ;;
        q4_k|q5_k)
            local nc="${N_CORE:-32}" n="${SHAPE_N:-$((NUM_COLS * 32))}"
            run_iron "xgemm_${t//_/}" xgemm_q4k_q6k.py --dtype "${t}" --M "${SHAPE_M:-256}" --N "${n}" --K "${SHAPE_K:-256}" \
                --cols "${NUM_COLS}" --m-core "${M_CORE}" --n-core "${nc}" || true
            ;;
        q6_k)
            # Q6_K default is n_core=16 (N_macro=128): n_core=32 + m_core=64 overflows the 52 KB L1 budget.
            local nc="${N_CORE:-16}" n
            n="${SHAPE_N:-$((NUM_COLS * nc))}"
            run_iron xgemm_q6k xgemm_q4k_q6k.py --dtype q6_k --M "${SHAPE_M:-256}" --N "${n}" --K "${SHAPE_K:-256}" \
                --cols "${NUM_COLS}" --m-core "${M_CORE}" --n-core "${nc}" || true
            ;;
        fa)
            if [[ -f "${IRON_DIR}/xfa_prefill.py" ]]; then
                run_iron xfa_prefill xfa_prefill.py --cols "${NUM_COLS}" || true
            fi
            ;;
        *)
            echo "[compile_kernels] Unknown target: ${t}" >&2; exit 2 ;;
    esac
}

if [[ "${DTYPE}" == "all" ]]; then
    for t in probe bf16 q4_k q6_k q5_k fa; do build_target "${t}"; done
else
    build_target "${DTYPE}"
fi

# ----------------------------------------------------------------------------
# Step 3 (optional): real-silicon smoke test through pyxrt
# ----------------------------------------------------------------------------
if [[ ${HW_TEST} -eq 1 ]]; then
    if [[ ${HAS_XRT} -ne 1 || ! -e /dev/accel/accel0 ]]; then
        echo "[hw-test] skipped: no XRT / /dev/accel/accel0" >&2
    else
        export PYTHONPATH="/usr/lib/python3.14/site-packages${PYTHONPATH:+:${PYTHONPATH}}"
        H="${IRON_DIR}/xrt_harness.py"
        for name in "${BUILT[@]}"; do
            x="${OUT_DIR}/${name}.xclbin"; i="${OUT_DIR}/${name}.insts.bin"
            case "${name}" in
                xdma_probe)
                    "${PYTHON_BIN}" "${H}" load --xclbin "${x}" --insts "${i}" || true ;;
                xdma_probe_bw*)
                    "${PYTHON_BIN}" "${H}" dma --xclbin "${x}" --insts "${i}" --bytes "${PROBE_BYTES}" || true ;;
                xgemm_bf16)
                    "${PYTHON_BIN}" "${H}" gemm --xclbin "${x}" --insts "${i}" --M "${SHAPE_M:-256}" --N "${SHAPE_N:-256}" --K "${SHAPE_K:-256}" || true ;;
                xgemm_q4k|xgemm_q5k|xgemm_q6k)
                    nc="${N_CORE:-32}"; [[ "${name}" == "xgemm_q6k" ]] && nc="${N_CORE:-16}"
                    "${PYTHON_BIN}" "${H}" qgemm --dtype "$(sed 's/q\([0-9]\)k/q\1_k/' <<<"${name#xgemm_}")" \
                        --xclbin "${x}" --insts "${i}" --M "${SHAPE_M:-256}" --N "${SHAPE_N:-$((NUM_COLS * nc))}" --K "${SHAPE_K:-256}" || true ;;
            esac
        done
    fi
fi

echo "[compile_kernels] built: ${BUILT[*]:-none}; failed: ${FAILED[*]:-none}; artifacts in ${OUT_DIR}"
[[ ${#FAILED[@]} -eq 0 ]]
