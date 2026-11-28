# `ggml-xdna` — Dynamic AMD XDNA 2 (`AIE2P`) Backend for `llama.cpp`

Zero-fork ABI v2 dynamic backend (`libggml-xdna.so`) targeting AMD Ryzen AI 300 ("Krackan 1" / Strix) XDNA 2 NPUs via `amdxdna` (`/dev/accel/accel0`) and XRT `2.21+`.

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests/py -t .
```

## Hardware Truth Probe (`M0` / `K0`)

```bash
./build/xdna-probe --quick
./build/xdna-probe --quick --json
```

## Usage with Unmodified `llama.cpp`

Export `GGML_BACKEND_PATH` pointing to `libggml-xdna.so`:

```bash
export GGML_BACKEND_PATH="$PWD/build/libggml-xdna.so"

# 1. List devices (default IGPU registration — inert unless selected)
~/llama.cpp/build/bin/llama-cli --list-devices

# 2. Mode 2a (Primary): Overflow host layers placed in XDNA_Host (0 GTT cost),
#    prefill (M >= 32) dispatched to XDNA0, decode (M = 1) in-place on Zen 5 CPU
GGML_XDNA_MODE=accel ~/llama.cpp/build/bin/llama-cli -m model.gguf -ngl 20 -p "Hello"

# 3. Mode 3 / Mode 1: Explicit device selection with Host-Assisted Execution (HAX)
~/llama.cpp/build/bin/llama-cli -m draft.gguf --device XDNA0 -p "Hello"
~/llama.cpp/build/bin/llama-speculative -m main.gguf -md draft.gguf -devd XDNA0

# 4. Run stock llama.cpp backend operator conformance tests
~/llama.cpp/build/bin/test-backend-ops test -b XDNA0 -o MUL_MAT
~/llama.cpp/build/bin/test-backend-ops test -b XDNA0 -o MUL_MAT_ID
```

## Compiling AIE2P `.xclbin` Artifacts (MLIR-AIE / IRON + Peano)

```bash
# 1. Read-only preflight check (writes nothing to $HOME)
./scripts/setup_ironenv.sh --check

# 2. Install isolated IRON + Peano toolchain into ~/.local/share/ggml-xdna/ironenv (requires explicit consent)
./scripts/setup_ironenv.sh --install --yes

# 3. Compile Peano microkernels + IRON npu2 dataflow graphs into ~/.cache/ggml-xdna/kernels/
./kernels/compile_kernels.sh
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GGML_XDNA_DISABLE` | `0` | Return backend score `0` (completely disable plugin) |
| `GGML_XDNA_MODE` | `igpu` | `igpu` (default, inert unless `--device XDNA0`) or `accel` (Mode 2a host-layer prefill) |
| `GGML_XDNA_MIN_BATCH` | `32` | Minimum token batch `M` routed to NPU (`M < 32` runs on CPU via HAX) |
| `GGML_XDNA_NPU_DECODE` | `0` | Opt-in `M < 32` NPU dispatch (`1` = power-saving background/draft decode) |
| `GGML_XDNA_MAX_MEM_MB` | `50% RAM` | Soft memory budget reported for `XDNA_Host` (`AMDXDNA_BO_SHARE`) |
| `GGML_XDNA_XCLBIN_DIR` | `~/.cache/ggml-xdna/kernels` | Directory searched for compiled `xgemm_<dtype>.xclbin` artifacts |
| `GGML_XDNA_CACHE_DIR` | `~/.cache/ggml-xdna` | Disk cache directory for compiled/parameterized BD instruction sequences |
| `GGML_XDNA_LOG_LEVEL` | `2` | `0=none`, `1=error`, `2=warn`, `3=info`, `4=debug` |
