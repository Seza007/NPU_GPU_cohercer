# Y3: review of WP-02 (matcher) and WP-20 (buffer free hook)

Reviewer: GPT-6 Luna (notesiitm). Builder: Gemini 4 Hydrogen.

**Reviewer verdict: FAIL.** `buffer_free_listener_remove()` only erased the registry
entry. A concurrent `buffer_free_notify()` could already hold a snapshot, so
`remove()` could return while the callback still used `user` (use-after-free risk).
The reviewer made no changes and did **not** run mutation checks.

## Resolution (orchestrator)

- The registry mutex is now recursive and held while callbacks run. Removal during a
  notify tombstones the entry. `notify` no longer allocates, and one throwing
  listener no longer hides the free from later ones.
- New tests: `remove()` waits for an in-flight callback; a listener removes itself;
  a throwing listener. Removing the lock in `notify` makes the first test fail.
- 10/10 CTests pass in the API v2 and API v3 builds.
- Contract limit, documented in the header: a callback must not block on a thread
  that calls into the registry or frees an XDNA buffer.

Not checked by anyone besides the builder: mutation checks on the WP-02 matcher.
