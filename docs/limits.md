# Resource limits

Every call that does work takes a `Limits` and a cancel flag; there is no unlimited call. Zero is
a real cap (nothing passes), not "use the default", except `max_threads`, where 0 is 1.

| Field | Unit | Default | Over it |
|---|---|---|---|
| `max_pixels` | luma pixels of the source (never smaller than the target) | `1 << 26` | `Error::PixelLimit` |
| `max_alloc` | bytes of working memory, all threads | `1 << 28` (256 MiB) | `Error::AllocLimit` |
| `max_threads` | threads, the calling one included; 0 is 1 | `available_parallelism()`, 1 if unknown | uses fewer |
| `pool` | `Option<ThreadPool>` | `None`: the crate's lazy shared pool | none |

- `max_alloc` covers what a `Scaler` builds and keeps: the tap tables (per changed axis of the
  luma and chroma planes, `n_d` rows of `i16` taps plus a start index each), the intermediate
  `u16` plane (`dst_w x src_h` or `src_w x dst_h`, whichever the pass order needs, for the larger
  plane), and the f64 weight row used while the taps are built. `Scaler::new` computes the need
  from the sizes before it allocates anything and refuses a need over the cap; `got` carries the
  need. `Scaler::scale` checks the bytes the scaler keeps, at their capacity, against the
  `max_alloc` of that call. A call within the cap whose allocation the allocator refuses is
  `Error::OutOfMemory`. Default use: 3840x2160 to 1920x1080 at depth 10 needs about 8 MiB (the intermediate plane).
- There is no separate maximum width or height: `max_pixels` and `max_alloc` bound every buffer,
  and all size arithmetic is checked (an overflow is `Error::Invalid("size overflows")`).
- The caller's frames are not charged. `Scaler::scale` at one thread allocates nothing (the first frame of the process reads `YUVSCALE_SIMD` once).
- Threads take no working memory: `max_alloc` and the need in `AllocLimit::got` are the same at
  every `max_threads`. At one thread `Scaler::scale` allocates nothing; more threads allocate
  only the tasks handed to the pool ([threading.md](threading.md)). The design's padded row
  buffer per running band is not needed, because bands write straight into their rows, so the
  need does not depend on the thread count.
- `max_threads` caps the threads of one call. 1 (or 0) runs on the calling thread, spawns
  nothing and touches no pool. There is no error for it, and the output of an `Ok` call does
  not depend on it.
- `pool`: the worker threads the call runs its bands on, at most `max_threads - 1` of them.
  A caller's `ThreadPool` (`ThreadPool::new(n)`, kept and cloned into each call's `Limits`)
  always wins. Else a call with `max_threads` above 1 uses the crate's shared pool, built by the
  first call that has work for a second thread, with `available_parallelism()` threads. A call
  made on a `rayon` worker thread uses no pool and runs on that thread, whatever `max_threads`
  and `pool` say ([threading.md](threading.md)).

## Errors

| Error | When |
|---|---|
| `Invalid(why)` | a zero size, a depth other than 8 or 10, `u8` samples at depth 10, a frame that does not match the `Spec`, a stride below the plane width, a plane buffer shorter than `stride * (rows - 1) + width`, a size that overflows |
| `Upscale` | a target dimension above the source's (equal is allowed per dimension) |
| `PixelLimit { got, max }` | the source's luma pixels over `max_pixels` |
| `AllocLimit { got, max }` | the working memory over `max_alloc`; `got` is the need |
| `OutOfMemory` | the allocator refused a size within the limits |
| `Cancelled` | the cancel flag was set |

The order of the checks: sizes and depth (`Invalid`, `Upscale`), then `max_pixels`, then
`max_alloc`; `Scaler::scale` first checks the frames (`Invalid`). No call writes to the target
after an argument or limit error.

## Cancellation

`cancel: &AtomicBool` is read in `Scaler::new` before every tap row, and in `Scaler::scale` before
every output row of every pass, by every thread (the planes run one after the other: Y, Cb, Cr).
Once it is set the call returns `Error::Cancelled`. The target can then be partly written: the rows
finished before the flag was seen, and which rows depends on `max_threads`.
