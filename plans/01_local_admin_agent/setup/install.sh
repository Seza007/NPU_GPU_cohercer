#!/usr/bin/env bash
# Phase 0 installer. Dry-run by default: it prints every command and changes
# nothing. With --apply it prints each command and asks before running it.
# BIOS and bootloader work is never automated; see BIOS.md and kernel-cmdline.md.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE=dry-run

usage() {
  cat <<'EOF'
Usage: bash setup/install.sh [--apply]

Without --apply, print the commands and change nothing.
With --apply, print each command and ask [y/N] before running it.

Not automated (do these by hand):
  - BIOS: UMA frame buffer to minimum; enable IOMMU. See BIOS.md.
  - Bootloader: add the ttm parameters only if Vulkan does not already expose
    a ~20 GiB heap. See kernel-cmdline.md.
  - Reboot, then run bash setup/verify.sh.
EOF
}

while (($#)); do
  case "$1" in
    --apply) MODE=apply ;;
    --dry-run) MODE=dry-run ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$MODE" == apply && ! -t 0 ]]; then
  printf 'install.sh --apply needs an interactive terminal to confirm each step\n' >&2
  exit 1
fi

SUDO=()
if [[ "${EUID}" -ne 0 ]]; then
  SUDO=(sudo)
  if [[ "$MODE" == apply ]] && ! command -v sudo >/dev/null 2>&1; then
    printf 'sudo not found; run this script as root instead\n' >&2
    exit 1
  fi
fi

SOURCES=(
  "$SCRIPT_DIR/zram-generator.conf"
  "$SCRIPT_DIR/99-admin-agent.conf"
  "$SCRIPT_DIR/limits.d/99-admin-agent.conf"
  "$SCRIPT_DIR/ryzenadj-cap.service"
  "$SCRIPT_DIR/ryzenadj-cap.timer"
  "$SCRIPT_DIR/make-swapfile.sh"
  "$SCRIPT_DIR/slice-cap.sh"
)
for source in "${SOURCES[@]}"; do
  if [[ ! -f "$source" ]]; then
    printf 'missing source file: %s\n' "$source" >&2
    exit 1
  fi
done

run_step() {
  local description="$1"
  shift
  printf '\n==> %s\n' "$description"
  printf '    '
  if ((${#SUDO[@]})); then printf 'sudo '; fi
  printf '%q ' "$@"
  printf '\n'
  if [[ "$MODE" != apply ]]; then
    return 0
  fi
  local reply=""
  read -r -p "    run this step? [y/N] " reply || reply=""
  case "$reply" in
    y|Y|yes|YES) ;;
    *)
      printf '    skipped\n'
      return 0
      ;;
  esac
  if ((${#SUDO[@]})); then
    "${SUDO[@]}" "$@"
  else
    "$@"
  fi
}

install_file() {
  local source="$1" destination="$2" description="$3"
  run_step "$description" install -D -m 0644 "$source" "$destination"
}

printf 'admin-agent Phase 0 installer (%s)\n' "$MODE"
if [[ "$MODE" == dry-run ]]; then
  printf 'Dry run: nothing will be changed. Use --apply to execute.\n'
fi

if [[ ! -e /usr/lib/systemd/system-generators/zram-generator ]]; then
  printf 'note: zram-generator was not found; install the package before the zram step\n'
fi

install_file "$SCRIPT_DIR/zram-generator.conf" /etc/systemd/zram-generator.conf \
  "zram-generator config: zstd, ram/4, priority 100"
run_step "reload systemd so the zram generator re-reads its config" \
  systemctl daemon-reload
run_step "restart the zram device" \
  systemctl restart systemd-zram-setup@zram0.service

install_file "$SCRIPT_DIR/99-admin-agent.conf" /etc/sysctl.d/99-admin-agent.conf \
  "sysctl drop-in: vm.swappiness=180"
run_step "apply the sysctl drop-in" sysctl -p /etc/sysctl.d/99-admin-agent.conf

run_step "create and enable the 8 GiB swapfile at priority 10" \
  bash "$SCRIPT_DIR/make-swapfile.sh" --apply

run_step "cap user-<uid>.slice at MemoryHigh=4.5G MemoryMax=5G" \
  bash "$SCRIPT_DIR/slice-cap.sh" --apply

install_file "$SCRIPT_DIR/limits.d/99-admin-agent.conf" /etc/security/limits.d/99-admin-agent.conf \
  "memlock unlimited for NPU buffers (re-login required)"
install_file "$SCRIPT_DIR/ryzenadj-cap.service" /etc/systemd/system/ryzenadj-cap.service \
  "ryzenadj 25 W oneshot unit"
install_file "$SCRIPT_DIR/ryzenadj-cap.timer" /etc/systemd/system/ryzenadj-cap.timer \
  "ryzenadj re-apply timer"
run_step "reload systemd units" systemctl daemon-reload
run_step "enable the 25 W cap timer" systemctl enable --now ryzenadj-cap.timer

cat <<'EOF'

Manual steps that install.sh does not perform:
  1. BIOS: UMA frame buffer to the minimum; enable IOMMU; disable Secure Boot
     while using amdxdna-dkms. See setup/BIOS.md.
  2. Check `vulkaninfo`; add the ttm parameters only if the largest heap is
     below ~20 GiB. See setup/kernel-cmdline.md for systemd-boot and GRUB.
  3. Reboot (or at least log out and back in) so limits.d and the kernel
     command line take effect.
  4. Run bash setup/verify.sh and confirm PHASE 0: PASS.
EOF
