# Abandoned runner attempt — 20261105T110442Z

The thermal unit test passed. The runner incorrectly treated a successful sensor-preflight `CompletedProcess` as a nonzero return code and marked every phase skipped. The recorded preflight log itself shows supported CPU, GPU, and NVMe readings. No phase command ran and no thermal abort occurred. This attempt is superseded by the Phase 0 run in `../20261105T110855Z/`.
