#!/usr/bin/env bash
#
# ggml-xdna M0 IRON environment bootstrap.
#
#   plan: plan_ggml_xdna.md  (R-10, gate G-ENV)
#   review: drafts/opus_reviews_carbon.md  (3.3 #18: consent-aware install)
#
# Default mode ("--check") is a READ-ONLY preflight. It inspects the host and
# prints the exact commands that an install would run. It creates nothing under
# $HOME: no venv, no cache, no __pycache__ (all python probes run with
# PYTHONDONTWRITEBYTECODE=1).
#
# "--install --yes" writes the IRON venv into $HOME (or $GGML_XDNA_IRONENV).
# "--install" without "--yes" refuses and exits non-zero, because these wheels
# are Xilinx/AMD artifact-index releases and the install touches the user home.
#
# Disk headroom: an install (mlir-aie + llvm-aie + numpy + ml_dtypes wheels plus
# a venv) is gated on >= 6 GiB free on both / and $HOME so the ~16 GiB project
# headroom is never eaten by a pip run.
set -euo pipefail

PROG=$(basename -- "${BASH_SOURCE[0]}")
MODE="check"
ASSUME_YES=0

MIN_FREE_GIB="${GGML_XDNA_MIN_FREE_GIB:-6}"
IRONENV_DIR="${GGML_XDNA_IRONENV:-${HOME}/.local/share/ggml-xdna/ironenv}"
# Pinned tagged release: v1.4.5 ships cp311..cp314 manylinux_2_35 wheels (the old
# rolling "latest-wheels" release only holds <= cp313 builds from mid-2025).
MLIR_AIE_VERSION="${MLIR_AIE_VERSION:-1.4.5}"
MLIR_AIE_WHEEL_URL="${MLIR_AIE_WHEEL_URL:-https://github.com/Xilinx/mlir-aie/releases/expanded_assets/v${MLIR_AIE_VERSION}}"
LLVM_AIE_WHEEL_URL="${LLVM_AIE_WHEEL_URL:-https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly}"
# Pinned Peano build verified on Krackan 1 (kernels/iron + kernels/aie2p results depend on toolchain facts:
# aie_api unaligned-load behaviour, default rounding mode, 128-bit u8 AND legalization). The index only
# carries rolling nightlies, so an unpinned install silently changes the compiler. Override to move on.
LLVM_AIE_VERSION="${LLVM_AIE_VERSION:-22.0.0.2026112601+e3c578e8}"
# CPython minors for which the pinned mlir_aie release publishes wheels.
MLIR_AIE_PY_MINORS="${MLIR_AIE_PY_MINORS:-3.14 3.13 3.12 3.11}"

MISSING_ITEMS=0
PY_BIN=""
UV_PY_MINOR=""

usage() {
    cat <<EOF
usage: ${PROG} [--check | --install [--yes]] [-h]

  --check            read-only preflight (default); never writes to \$HOME
  --install          create/refresh the IRON venv (requires --yes)
  --yes              explicit consent for writes into \$HOME
  -h, --help         show this help

environment:
  GGML_XDNA_IRONENV      venv path (default: \$HOME/.local/share/ggml-xdna/ironenv)
  GGML_XDNA_MIN_FREE_GIB free-space floor, GiB (default: 6)
  MLIR_AIE_WHEEL_URL     mlir-aie wheel index (default: latest-wheels release assets)
  LLVM_AIE_WHEEL_URL     llvm-aie wheel index (default: nightly release assets)
  LLVM_AIE_VERSION       pinned Peano build (default: 22.0.0.2026112601+e3c578e8)
  MLIR_AIE_VERSION       pinned mlir-aie release (default: 1.4.5)
EOF
}

ok()   { printf '  [ OK ] %s\n' "$*"; }
info() { printf '  [INFO] %s\n' "$*"; }
warn() { printf '  [WARN] %s\n' "$*"; }
bad()  { printf '  [MISS] %s\n' "$*"; MISSING_ITEMS=$((MISSING_ITEMS + 1)); }

free_kib() {
    df -Pk "$1" 2>/dev/null | awk 'NR==2 {print $4}'
}

human_gib() {
    awk -v k="$1" 'BEGIN { printf "%.1f", k / 1048576 }'
}

require_file() {
    local path="$1" label="$2"
    if [[ -e "$path" ]]; then
        ok "$label: $path"
    else
        bad "$label not found: $path"
    fi
}

require_cmd() {
    local cmd="$1" label="$2"
    if command -v "$cmd" >/dev/null 2>&1; then
        ok "$label: $(command -v "$cmd")"
    else
        bad "$label not found on PATH: $cmd"
    fi
}

# Pick an interpreter whose minor version has an mlir_aie wheel (MLIR_AIE_PY_MINORS,
# newest first). Falls back to a user-local `uv python install` interpreter if uv
# exists and no system interpreter matches. Never uses sudo.
detect_python() {
    local minor cand
    for minor in $MLIR_AIE_PY_MINORS; do
        cand="python${minor}"
        if command -v "$cand" >/dev/null 2>&1; then
            PY_BIN="$cand"
            return 0
        fi
    done
    # bare python3: accept only if its minor is in the supported list
    if command -v python3 >/dev/null 2>&1; then
        local have
        have=$(PYTHONDONTWRITEBYTECODE=1 python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) || have=""
        for minor in $MLIR_AIE_PY_MINORS; do
            if [[ "$have" == "$minor" ]]; then
                PY_BIN="python3"
                return 0
            fi
        done
    fi
    if command -v uv >/dev/null 2>&1; then
        for minor in $MLIR_AIE_PY_MINORS; do
            local found
            found=$(uv python find "$minor" 2>/dev/null) || found=""
            if [[ -n "$found" ]]; then
                PY_BIN="$found"
                return 0
            fi
        done
        UV_PY_MINOR="${MLIR_AIE_PY_MINORS%% *}"
        PY_BIN="uv:${UV_PY_MINOR}"   # resolved at install time via `uv python install`
        return 0
    fi
    return 1
}

check_disk() {
    local need_kib=$((MIN_FREE_GIB * 1024 * 1024))
    local path kib
    for path in / "$HOME"; do
        kib=$(free_kib "$path") || kib=""
        if [[ -z "$kib" ]]; then
            bad "free space unknown for $path (df -Pk failed)"
            continue
        fi
        if (( kib >= need_kib )); then
            ok "free space $path: $(human_gib "$kib") GiB (need >= ${MIN_FREE_GIB} GiB)"
        else
            bad "free space $path: $(human_gib "$kib") GiB < ${MIN_FREE_GIB} GiB required for install"
        fi
    done
}

check_ironenv() {
    printf '\n-- IRON venv (mlir-aie / llvm-aie Peano) --\n'
    printf '  target: %s\n' "$IRONENV_DIR"

    if [[ ! -d "$IRONENV_DIR" ]]; then
        info "venv not present yet (expected before --install --yes)"
        info "aiecc.py : absent"
        info "clang++  : absent"
        return 0
    fi

    ok "venv directory present"

    local vpy="$IRONENV_DIR/bin/python"
    if [[ -x "$vpy" ]]; then
        ok "venv interpreter: $vpy"
    else
        bad "venv interpreter missing or not executable: $vpy"
        vpy=""
    fi

    if [[ -x "$IRONENV_DIR/bin/aiecc" ]]; then
        ok "aiecc: $IRONENV_DIR/bin/aiecc"
    elif [[ -x "$IRONENV_DIR/bin/aiecc.py" ]]; then
        ok "aiecc.py: $IRONENV_DIR/bin/aiecc.py"
    elif [[ -n "$vpy" ]] && PYTHONDONTWRITEBYTECODE=1 "$vpy" -c 'import aie' >/dev/null 2>&1; then
        ok "aiecc.py: importable as the 'aie' package"
    else
        bad "aiecc.py not found in $IRONENV_DIR/bin and 'import aie' failed"
    fi

    # llvm-aie (Peano) installs a plain directory under site-packages, not into bin/
    local clang="$IRONENV_DIR/bin/clang++"
    if [[ ! -x "$clang" && -n "$vpy" ]]; then
        local sp
        sp=$(PYTHONDONTWRITEBYTECODE=1 "$vpy" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null) || sp=""
        [[ -n "$sp" && -x "$sp/llvm-aie/bin/clang++" ]] && clang="$sp/llvm-aie/bin/clang++"
    fi
    if [[ -x "$clang" ]]; then
        local ver=""
        ver=$("$clang" --version 2>/dev/null | head -n 1) || ver=""
        if [[ -n "$ver" ]]; then
            ok "clang++ (llvm-aie Peano): $ver"
        else
            warn "clang++ present but '--version' produced no output: $clang"
        fi
    else
        bad "clang++ (llvm-aie Peano) not found under $IRONENV_DIR (site-packages/llvm-aie/bin)"
    fi
}

print_install_plan() {
    local py="${PY_BIN:-python3}"
    cat <<EOF

-- install plan (runs only with: ${PROG} --install --yes) --
  venv        : ${IRONENV_DIR}
  pip cache   : disabled (--no-cache-dir, zero cache bloat)
  mlir-aie    : ${MLIR_AIE_WHEEL_URL}
  llvm-aie    : ${LLVM_AIE_WHEEL_URL}

  ${py} -m venv "${IRONENV_DIR}"
  "${IRONENV_DIR}/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel
  "${IRONENV_DIR}/bin/python" -m pip install --no-cache-dir \\
      --find-links "${MLIR_AIE_WHEEL_URL}" \\
      --find-links "${LLVM_AIE_WHEEL_URL}" \\
      "mlir_aie==${MLIR_AIE_VERSION}" "llvm-aie==${LLVM_AIE_VERSION}" numpy ml_dtypes

  verify afterwards:
    "${IRONENV_DIR}/bin/python" -c 'import aie; print("aie ok")'
    "${IRONENV_DIR}"/lib/python*/site-packages/llvm-aie/bin/clang++ --version
EOF
}

do_install() {
    local need_kib=$((MIN_FREE_GIB * 1024 * 1024))
    local path kib

    if [[ -z "$PY_BIN" ]]; then
        printf '%s: no python in {%s} and no uv; cannot create the venv\n' "$PROG" "$MLIR_AIE_PY_MINORS" >&2
        return 5
    fi
    if [[ "$PY_BIN" == uv:* ]]; then
        printf '  no system python in {%s}; fetching user-local CPython %s via uv\n' "$MLIR_AIE_PY_MINORS" "$UV_PY_MINOR"
        uv python install "$UV_PY_MINOR"
        PY_BIN=$(uv python find "$UV_PY_MINOR")
    fi

    for path in / "$HOME"; do
        kib=$(free_kib "$path") || kib=""
        if [[ -z "$kib" ]]; then
            printf '%s: cannot determine free space for %s; refusing to install\n' "$PROG" "$path" >&2
            return 4
        fi
        if (( kib < need_kib )); then
            printf '%s: refusing to install: %s has %s GiB free, need >= %s GiB (protects the ~16 GiB disk headroom)\n' \
                "$PROG" "$path" "$(human_gib "$kib")" "$MIN_FREE_GIB" >&2
            return 4
        fi
    done
    printf '  free space OK (>= %s GiB on / and $HOME)\n' "$MIN_FREE_GIB"

    if [[ ! -d "$IRONENV_DIR" ]]; then
        printf '  creating venv: %s\n' "$IRONENV_DIR"
        "$PY_BIN" -m venv "$IRONENV_DIR"
    else
        printf '  reusing venv: %s\n' "$IRONENV_DIR"
    fi

    local vpy="$IRONENV_DIR/bin/python"
    "$vpy" -m pip install --no-cache-dir --upgrade pip setuptools wheel
    "$vpy" -m pip install --no-cache-dir \
        --find-links "$MLIR_AIE_WHEEL_URL" \
        --find-links "$LLVM_AIE_WHEEL_URL" \
        "mlir_aie==${MLIR_AIE_VERSION}" "llvm-aie==${LLVM_AIE_VERSION}" numpy ml_dtypes

    printf '\n  install complete. verify:\n'
    printf '    %q -c %q\n' "$vpy" 'import aie; print("aie ok")'
    printf '    %s --version\n' "$IRONENV_DIR/lib/python*/site-packages/llvm-aie/bin/clang++"
    printf '\n'
}

main() {
    if [[ "$MODE" == "install" && "$ASSUME_YES" -ne 1 ]]; then
        printf '%s: --install writes into $HOME and requires explicit consent.\n' "$PROG" >&2
        printf '  re-run with: %s --install --yes\n' "$PROG" >&2
        printf '  inspect first with: %s --check\n' "$PROG" >&2
        return 3
    fi

    printf '== ggml-xdna IRON environment preflight (read-only) ==\n'
    printf '  mode          : %s\n' "$MODE"
    printf '  HOME          : %s\n' "$HOME"
    printf '  ironenv target: %s\n' "$IRONENV_DIR"
    printf '  consent       : %s\n\n' "$([[ "$ASSUME_YES" -eq 1 ]] && echo yes || echo no)"

    printf -- '-- disk headroom --\n'
    check_disk

    printf '\n-- NPU / XRT / toolchain --\n'
    require_file /dev/accel/accel0 "NPU device node"
    if [[ -e /usr/lib/libxrt_coreutil.so ]] || compgen -G '/usr/lib/libxrt_coreutil.so*' >/dev/null; then
        ok "XRT coreutils: $(compgen -G '/usr/lib/libxrt_coreutil.so*' | head -n 1)"
    else
        bad "XRT coreutils not found: /usr/lib/libxrt_coreutil.so*"
    fi
    require_cmd xrt-smi "XRT xrt-smi"
    require_cmd cmake "cmake"
    if command -v ninja >/dev/null 2>&1; then
        ok "build tool: $(command -v ninja) (ninja)"
    elif command -v make >/dev/null 2>&1; then
        warn "ninja not found; falling back to make: $(command -v make)"
    else
        bad "neither ninja nor make found on PATH"
    fi
    require_cmd g++ "g++"
    if detect_python; then
        if [[ "$PY_BIN" == uv:* ]]; then
            ok "python: will fetch CPython ${UV_PY_MINOR} via uv (no system match)"
        else
            ok "python: $PY_BIN ($(PYTHONDONTWRITEBYTECODE=1 "$PY_BIN" -c 'import platform; print(platform.python_version())'))"
        fi
    else
        bad "no python in {${MLIR_AIE_PY_MINORS}} (mlir_aie ${MLIR_AIE_VERSION} wheels) and no uv to fetch one"
    fi

    check_ironenv
    print_install_plan

    if [[ "$MODE" == "install" ]]; then
        printf '\n-- install --\n'
        do_install
        return 0
    fi

    printf '\n-- summary --\n'
    if [[ "$MISSING_ITEMS" -eq 0 ]]; then
        ok "all prerequisites present; ${PROG} --install --yes is ready to run"
    else
        warn "${MISSING_ITEMS} prerequisite(s) missing or short (see [MISS] above)"
    fi
    printf '  nothing was written to $HOME (read-only check)\n'
    return 0
}

while (($#)); do
    case "$1" in
        --check)      MODE="check" ;;
        --install)    MODE="install" ;;
        --yes|-y)     ASSUME_YES=1 ;;
        -h|--help)    usage; exit 0 ;;
        *)
            printf '%s: unknown option: %s\n' "$PROG" "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

rc=0
main "$@" || rc=$?
exit "$rc"
