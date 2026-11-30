# Y4: review of WP-05 (CPU co-engine)

Reviewer: GPT-6 Luna (codex). Builder: Gemini 4 Hydrogen (after an unfinished Luna draft).

The reviewer reported passing builds but could not attribute 4 of 5 ThreadSanitizer
warnings to external libraries, and the report file it named did not exist.

## TSAN follow-up (orchestrator)

- Default run (2 threads per backend): 5 warnings. Four involve
  `ggml_compute_forward_mul_mat` on libgomp worker threads (or the test reading the
  result afterwards). One is inside `libvulkan_radeon.so`.
- Same test with 1 thread per backend (temporary edit, restored): 1 warning, the
  Vulkan driver one.
- Conclusion (inference): the four are false positives from the uninstrumented
  libgomp barrier. Two CPU backends computing concurrently showed no warning with
  1 thread each.

## Not reviewed

A full adversarial pass (worker lifetime, manual `mm->data`/`mm->buffer` assignment,
`can_run` checks) was requested; no written findings were delivered.
