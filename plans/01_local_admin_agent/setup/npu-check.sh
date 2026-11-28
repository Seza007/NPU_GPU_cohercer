#!/usr/bin/env bash
# Phase 0: read-only NPU readiness check (amdxdna, /dev/accel, IOMMU,
# memlock, flm validate). Changes nothing and needs no root.
set -euo pipefail

status=0
pass() { printf 'PASS %s: %s\n' "$1" "$2"; }
fail() { printf 'FAIL %s: %s\n' "$1" "$2"; status=1; }

printf 'Kernel: %s\n' "$(uname -r)"
printf 'Driver check uses amdxdna (kernel 7.0+ or amdxdna-dkms).\n\n'

# 1. amdxdna module.
if grep -q '^amdxdna[[:space:]]' <<< "$(lsmod 2>/dev/null)"; then
  pass amdxdna "module loaded"
elif modinfo amdxdna >/dev/null 2>&1; then
  fail amdxdna "module installed but not loaded (try: modprobe amdxdna)"
else
  fail amdxdna "not found (install amdxdna-dkms or use kernel 7.0+)"
fi

# 2. DRM accel device node.
accel=""
for candidate in /dev/accel0 /dev/accel/accel*; do
  if [[ -e "$candidate" ]]; then
    accel="$candidate"
    break
  fi
done
if [[ -n "$accel" ]]; then
  pass dev_accel "$accel"
else
  fail dev_accel "no /dev/accel0 or /dev/accel/accel*"
fi

# 3. IOMMU groups.
groups="$(
  find /sys/kernel/iommu_groups -mindepth 1 -maxdepth 1 -type d 2>/dev/null \
    | wc -l | tr -d ' '
)" || groups=0
if [[ "${groups:-0}" -gt 0 ]]; then
  pass iommu "$groups IOMMU group(s)"
else
  fail iommu "no IOMMU groups (enable IOMMU in BIOS / check kernel cmdline)"
fi

# 4. memlock limit for this shell (limits.d applies at login).
memlock="$(ulimit -l 2>/dev/null || printf '0')"
if [[ "$memlock" == unlimited ]]; then
  pass memlock "unlimited"
elif [[ "$memlock" =~ ^[0-9]+$ ]] && (( memlock * 1024 >= 1073741824 )); then
  pass memlock "${memlock} KiB"
else
  fail memlock "${memlock} KiB (need unlimited; install limits.d and re-login)"
fi

# 5. FLM validation.
if command -v flm >/dev/null 2>&1; then
  if flm validate; then
    pass flm_validate "flm validate passed"
  else
    fail flm_validate "flm validate failed"
  fi
else
  fail flm_validate "flm not found (install Lemonade / FastFlowLM)"
fi

printf '\n'
if (( status == 0 )); then
  printf 'NPU: PASS\n'
else
  printf 'NPU: FAIL\n'
fi
exit "$status"
