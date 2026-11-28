# setup: Phase 0 system setup

Assets and read-only checks for Phase 0 of the build plan. Nothing here is
applied by the coding agent: every script is dry-run by default and the units
and config files are copied by the user.

Covers the Phase 0 checklist:

- BIOS: UMA frame buffer to minimum — [`BIOS.md`](BIOS.md)
- Kernel cmdline: optional `ttm.pages_limit=5242880 ttm.page_pool_size=5242880` if Vulkan does not already expose a ~20 GiB heap — [`kernel-cmdline.md`](kernel-cmdline.md)
- zram (zstd, ram/4, priority 100), 8 GB swapfile at priority 10, `vm.swappiness=180` — [`zram-generator.conf`](zram-generator.conf), [`make-swapfile.sh`](make-swapfile.sh), [`99-admin-agent.conf`](99-admin-agent.conf)
- Cap the desktop: `MemoryHigh=4.5G`, `MemoryMax=5G` on the user slice — [`slice-cap.sh`](slice-cap.sh)
- NPU stack: memlock, IOMMU, `flm validate` — [`limits.d/99-admin-agent.conf`](limits.d/99-admin-agent.conf), [`npu-check.sh`](npu-check.sh)
- Power cap ~25 W — [`ryzenadj-cap.service`](ryzenadj-cap.service), [`ryzenadj-cap.timer`](ryzenadj-cap.timer)
- Exit test — [`verify.sh`](verify.sh), parsing in [`checks.py`](checks.py)

## Files

| File | Destination / use |
|---|---|
| `BIOS.md` | Manual BIOS checklist and read-only confirmation commands |
| `kernel-cmdline.md` | ttm parameters for systemd-boot and GRUB, plus `vulkaninfo` check |
| `zram-generator.conf` | `/etc/systemd/zram-generator.conf` |
| `99-admin-agent.conf` | `/etc/sysctl.d/99-admin-agent.conf` (`vm.swappiness=180`) |
| `limits.d/99-admin-agent.conf` | `/etc/security/limits.d/99-admin-agent.conf` (memlock unlimited) |
| `make-swapfile.sh` | Creates/enables the 8 GiB `/swapfile` at priority 10; adds an fstab entry |
| `slice-cap.sh` | Prints or applies the `systemctl set-property user-<uid>.slice` cap |
| `npu-check.sh` | Read-only NPU readiness check |
| `ryzenadj-cap.service` | Oneshot: `--stapm-limit=25000 --fast-limit=25000 --slow-limit=25000` |
| `ryzenadj-cap.timer` | Re-applies the cap at boot and every 10 minutes |
| `install.sh` | Dry-run by default; `--apply` asks before each privileged step |
| `verify.sh` | Read-only Phase 0 exit test (PASS/FAIL per item) |
| `checks.py` | Stdlib parsers called by `verify.sh` |

## Install

Run from the project root.

```bash
# 1. Read what would change (no commands executed).
bash setup/install.sh

# 2. Apply, confirming each step. Uses sudo unless already root.
bash setup/install.sh --apply

# 3. BIOS and bootloader are manual.
#    BIOS.md and kernel-cmdline.md.

# 4. Reboot (limits.d and the kernel cmdline need a fresh boot), then:
bash setup/verify.sh
```

`install.sh` installs zram-generator config, the sysctl drop-in, the swapfile,
the slice cap, the memlock limits, and the ryzenadj units. It never edits the
bootloader or BIOS and never runs `pacman`/`yay`.

Individual pieces:

```bash
sudo bash setup/make-swapfile.sh --apply   # swapfile; dry-run otherwise
sudo bash setup/slice-cap.sh --apply       # user slice; dry-run otherwise
bash setup/npu-check.sh                    # read-only NPU checks
bash setup/verify.sh                       # read-only Phase 0 exit test
```

The scripts are plain files (not marked executable); invoke them with `bash`,
or run `chmod +x setup/*.sh` once if you prefer `./setup/...`.

## Package prerequisites (install these yourself)

- `zram-generator` for the zram config.
- `vulkan-tools` for `vulkaninfo`.
- `ryzenadj` (AUR) for the 25 W cap; the unit is skipped if the binary is absent.
- Lemonade / FastFlowLM for `flm validate`.
- `amdxdna-dkms` on kernels below 7.0, or an in-tree `amdxdna` on 7.0+.

## What must be run on the hardware

The coding agent cannot touch this machine. The user must:

1. Change the BIOS settings and reboot.
  2. Check `vulkaninfo`; add the ttm parameters to the bootloader and reboot only if its largest heap is below ~20 GiB.
3. Run `bash setup/install.sh --apply` (confirming steps) and reboot again.
4. Run `bash setup/verify.sh`; it must print `PHASE 0: PASS`.
5. Open a browser and confirm the desktop stays under the 5 GB slice while the
   brain is loaded (the plan's exit test).

## Verify details

`verify.sh` is read-only. It captures command output in a temp directory and
delegates parsing to `checks.py`:

- `/proc/cmdline` — missing/wrong ttm parameters warn when Vulkan passes and fail only when the Vulkan heap also fails.
- full `vulkaninfo` output — the largest `memoryHeaps[].size` must be at least
  19 GiB (expected ~20 GiB). `vulkaninfo --summary` does not include heap sizes.
- `swapon --show --bytes` — zram at priority 100 and a disk swap of at least
  7 GiB at priority 10.
- `systemctl show user-<uid>.slice -p MemoryMax -p MemoryHigh` — MemoryMax set
  and at or below 5 GiB; MemoryHigh, if present, at or below 4.5 GiB.
- `flm validate` — must exit 0.

Set `VULKAN_MIN_GIB=18` to relax the heap threshold temporarily while testing.

## Notes

- **Btrfs:** `make-swapfile.sh` detects the filesystem. It prefers
  `btrfs filesystem mkswapfile`; if unavailable it sets NOCOW with `chattr +C`
  on an empty file before allocating it. Existing btrfs files must have a swap
  signature and pass `btrfs inspect-internal map-swapfile`; otherwise the script
  stops rather than trying to repair/overwrite them.
- **Idempotency:** the swapfile script never overwrites an existing file. It
  refuses a file smaller than 8 GiB, reports when the swap is already active
  at the right priority, backs up `/etc/fstab` before edits, and deduplicates
  `/swapfile` swap entries to one canonical line.
- **Power values:** 25 000 mW for stapm (sustained), fast (short burst) and slow
  (long sustained) limits. Raise only `--fast-limit` to 30000 if the chassis
  tolerates a brief 30 W burst; keep the sustained limits at 25 W.
- **Limits:** `limits.d` applies at PAM login; re-login or reboot. A systemd
  service driving the NPU also needs `LimitMEMLOCK=infinity` in its unit.
- **Slice cap persistence:** `systemctl set-property` without `--runtime` writes
  a drop-in under `/etc/systemd/system.control/`, so the cap survives reboots.

## Tests

From the project root:

```bash
python3 -m unittest discover -s setup/tests -t .
```

The tests use synthetic fixture text for vulkaninfo, `swapon`, `/proc/cmdline`,
`systemctl show` and `/proc/self/limits`; no machine state is read.
