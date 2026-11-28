# BIOS checklist (Phase 0)

Target: Ryzen AI 7 350 / Radeon 860M / XDNA2 NPU, 24 GB shared RAM, Arch Linux.

The goal is to give the iGPU the largest possible GTT heap while keeping the
firmware carve-out small. The `ttm.*` kernel parameters (see `kernel-cmdline.md`)
allocate the ~20 GB heap at runtime; the BIOS only has to stop reserving memory
for a display-only iGPU.

## Settings

- [ ] **UMA Frame Buffer Size = 512 MB** (the minimum offered; "Auto" is fine if
      512 MB is not listed). This is the firmware carve-out, not the model
      memory. Do **not** set 2/4/8 GB here: that memory is taken away from the
      ~20 GB GTT heap and from the 24 GB system pool.
- [ ] **IOMMU = Enabled** (AMD CBS → NBIO Common Options → IOMMU, or the
      equivalent under Advanced → AMD CBS). The NPU driver needs IOMMU groups.
      If the option is hidden, enabling `Above 4G Decoding` usually reveals it.
- [ ] **Above 4G Decoding = Enabled** (needed for large BARs and usually for the
      IOMMU option to appear).
- [ ] **Secure Boot = Disabled** while using `amdxdna-dkms`. Re-enable it only
      after signing the module; the stock kernel module does not need this.
- [ ] **SVM / virtualization = Off** unless you use VMs. Not required for the
      NPU or the iGPU.
- [ ] Save and exit.

Menu names differ between laptop vendors (HP, Lenovo, ASUS, …). The values to
look for are `UMA Frame Buffer Size`, `IOMMU`, and `Above 4G Decoding`.

## After reboot (read-only checks)

```bash
# The firmware carve-out should be small (roughly 0.5 GB, not 2–8 GB).
grep -i -E 'vram|gtt' /sys/kernel/debug/dri/*/amdgpu_gem_info 2>/dev/null || true
cat /sys/class/drm/card*/device/mem_info_vram_total

# IOMMU groups should exist.
ls /sys/kernel/iommu_groups | wc -l

# The NPU module should load.
lsmod | grep '^amdxdna'
```

Expected: a small `mem_info_vram_total` (about 512 MB), a non-zero IOMMU group
count, and `amdxdna` present. The Vulkan heap size is verified after the kernel
command line is set (`verify.sh`).

## Why not a larger UMA buffer?

A larger UMA buffer is a static firmware reservation. The brain model needs
~15–17 GB and is backed by GTT, which is allocated on demand and reported by
Vulkan as the device-local heap. Reserving 8 GB in BIOS would remove it from
both the GTT heap and the 5 GB desktop slice, with no benefit.
