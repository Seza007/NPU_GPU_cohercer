# Kernel command line: ~20 GB GTT heap (Phase 0)

If Vulkan does not already expose a heap of about 20 GiB, add these two
parameters to the kernel command line:

```
ttm.pages_limit=5242880 ttm.page_pool_size=5242880
```

- 5 242 880 pages × 4 KiB = 20 GiB (21 474 836 480 bytes).
- `ttm.pages_limit` is the hard maximum for the TTM pool (GTT on AMD APUs).
- `ttm.page_pool_size` is the pool size TTM keeps available; keeping it equal to
  the limit gives the iGPU the full ~20 GB that Vulkan reports as its
  device-local heap.
- They are optional on kernels/drivers that already expose a Vulkan heap of
  about 20 GiB. The Phase 0 exit test is the reported heap size, not presence
  of these exact command-line parameters.
- If the heap is below the target, the parameters may increase the available
  TTM/GTT pool; reboot and verify the resulting Vulkan heap.

Leave headroom: 24 GB total − ~0.5 GB firmware − 20 GB GTT ≈ 3.5 GB for the OS,
which is why the desktop is separately capped at 5 GB with a disk swapfile
behind it (see `README.md`).

## systemd-boot

Edit the entry that boots Arch (commonly `/boot/loader/entries/arch.conf`) and
append the parameters to its `options` line:

```ini
title   Arch Linux
linux   /vmlinuz-linux
initrd  /initramfs-linux.img
options root=UUID=YOUR-UUID rw quiet ttm.pages_limit=5242880 ttm.page_pool_size=5242880
```

If your setup generates entries from `/etc/kernel/cmdline`, append there
instead and run `sudo mkinitcpio -P` (or the kernel-install hook your system
uses). Keep the file as your single source of truth; do not edit both.

Then reboot.

## GRUB

Edit `/etc/default/grub`:

```sh
GRUB_CMDLINE_LINUX_DEFAULT="quiet ttm.pages_limit=5242880 ttm.page_pool_size=5242880"
```

Rebuild the config:

```sh
sudo grub-mkconfig -o /boot/grub/grub.cfg
```

Then reboot. On BIOS systems the path is `/boot/grub/grub.cfg` as shown; on
UEFI systems it is `/boot/grub/grub.cfg` when using the Arch `grub` package.

## Verify

After reboot, run these from the project root:

```sh
# 1. The parameters are live.
python3 -m setup.checks cmdline /proc/cmdline

# 2. Vulkan reports the large heap. Full vulkaninfo output includes memoryHeaps.
vulkaninfo > /tmp/vulkaninfo.txt
python3 -m setup.checks vulkaninfo /tmp/vulkaninfo.txt --min-gib 19

# 3. Quick human-readable view of the heaps.
grep -A2 'memoryHeaps\[' /tmp/vulkaninfo.txt
```

Expected: `PASS vulkan_heap` with a max heap of about 20 GiB. If the heap passes
without the parameters, `ttm_cmdline` reports `WARN`; it reports `FAIL` only
when both the parameters are absent/wrong and the Vulkan heap is below target.
A heap of ~19.5–20 GiB is normal; the check allows anything at or above 19 GiB.
If Vulkan still reports a small heap, confirm the running command line with
`cat /proc/cmdline` and review the bootloader entry actually used.

## Note on `amdgpu.gttsize`

Older guides use `amdgpu.gttsize=<MB>`. Do not combine it with the ttm
parameters: conflicting sizing knobs make the resulting heap hard to reason
about. The plan uses the `ttm.*` pair only.
