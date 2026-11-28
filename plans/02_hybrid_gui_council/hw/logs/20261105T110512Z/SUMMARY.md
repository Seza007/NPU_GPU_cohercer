# Interrupted pre-run attempt — 20261105T110512Z

The watchdog unit test passed and hwmon exposed CPU, GPU, and NVMe readings. This attempt was manually interrupted while an early version of the runner waited for CPU/GPU below 65°C before Phase 0. No phase command ran and no thermal abort occurred. Starting temperature was CPU 78.8°C, GPU 52.0°C, NVMe 42.9°C. See `sensor-preflight.log`, `thermal-guard-unit.log`, and `cooldown-before-phase-0/temps.csv`.

This is not the completed run. The subsequent run uses the corrected between-phase cooling behavior.
