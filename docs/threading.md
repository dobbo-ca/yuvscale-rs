# Threading

`Scaler::scale` runs each pass of each plane (Y, then Cb, then Cr) on up to
`Limits::max_threads` threads, the calling thread included. A pass finishes before the next
starts: the vertical pass of a two-pass plane reads the whole intermediate plane the horizontal
pass wrote, and the other way round.

- A pass splits its output rows into bands of whole rows: rows of the intermediate plane for the
  first pass, rows of the target plane for the second (or only) one. A copied plane (same size,
  same siting) is not split.
- A band has at least `2^18` multiply-adds (output samples times taps): about 260 us scalar and
  40 us on AVX2, above the few us it costs to hand a band to a running pool worker. A pass with
  too little work for two bands runs on the calling thread and touches no pool; so does every
  call with `max_threads` 1 (or 0), which spawns nothing.
- Otherwise the pass runs on a `rayon` pool: the caller's (`Limits::pool`), which always wins,
  else the crate's shared pool. The shared pool is built once per process, by the first pass that
  has work for a second thread and no caller pool, with `available_parallelism()` threads. The
  threads of a pass are capped at `max_threads`, at its rows, at its work and at the pool's
  workers plus the calling thread.
- The pass makes about four bands per thread and hands `threads - 1` tasks to the pool. Each
  task, and the calling thread, takes the next band until none is left, so a worker that starts
  late does not hold the pass up.
- Every thread reads `cancel` before every output row. A band that sees it stops; the other
  threads see it at their next row, and the call returns `Error::Cancelled`. Errors are merged:
  the call returns the calling thread's error, else the first task's.

A call made on a `rayon` worker thread, of any pool, is the exception: every pass runs on that
thread and uses no pool. A worker that waited for bands would meanwhile run other jobs of its own
pool on the same stack, such as the caller's next frame, which can deadlock on the caller's lock.
For band threads, call from a thread that is not a `rayon` worker.

Without the `rayon` feature (on by default) there is no pool: every pass runs on the calling
thread, and `ThreadPool::threads` is 0.

## Same bytes at every thread count

Every output sample is a function of the source, the taps of its row and its column only: the
kernels sum in a fixed order (wrapping `i32`, so the order would not matter anyway), round and
clamp the same way on every thread, and the SIMD tier is read once per call and handed to every
thread. Bands are whole rows of one plane and write disjoint rows. So how the rows are split, and
which thread or pool runs a band, never changes a byte. The tests check it:

- `thread_counts_give_the_same_bytes` (`src/scaler.rs`): 1, 0, 2, 3, 4 and 7 threads, and 4
  threads on a caller's pool, give the bytes of one thread, padding included, on 60 random size
  pairs with random siting pairs, `u8` and `u16` at depth 8 and `u16` at depth 10. Test builds
  use bands of 64 multiply-adds, so these small frames split into many bands. It also checks that
  1 and 0 threads hand nothing to a pool and that a pass hands it at most `threads - 1` tasks.
- `tests/threads.rs`: the same at the real band size on 1280x720, 1920x1080 (with a siting
  change) and 721x1281 frames, depths 8 and 10, with a caller's pool too.
- `tests/shared_pool.rs` (its own test binary, so no other test builds the pool first): a tiny
  frame, `max_threads: 1` and a caller's pool do not build the shared pool; 4 threads without a
  pool do.
- The `scale` fuzz target compares 1 and 4 threads on every input (fuzzing builds use the small
  bands too).

## Memory and cost

- Threads take no working memory beyond the call's: each writes straight into its rows of the
  intermediate or target plane, and there is no row buffer. `max_alloc` (limits.md) is the same at
  every thread count. A threaded pass allocates only the tasks it hands to the pool (a few dozen
  bytes each); the shared pool's workers are allocated once, on its first use. Neither is
  charged.
- At one thread a second `scale` on the same `Scaler` makes no allocator call
  (`tests/alloc.rs`).
- The workers are started once (the shared pool) or by the caller (its own pool), not per call
  and not per pass, so a pass pays microseconds to hand its bands over.
