# Resource limits

Every call that does work takes a `Limits` and a cancel flag; there is no unlimited call. Zero is
a real cap (nothing passes), not "use the default".

| Field | Unit | Default | Over it |
|---|---|---|---|
| `max_pixels` | luma pixels of the source (never smaller than the target) | `1 << 26` | `Error::PixelLimit` |
| `max_alloc` | bytes of working memory | `1 << 28` (256 MiB) | `Error::AllocLimit` |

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
- The caller's frames are not charged. `Scaler::scale` allocates nothing (the first frame of the process reads `YUVSCALE_SIMD` once).
- This version runs on the calling thread. `max_threads` and a thread pool come with threading.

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
every output row of every pass (the planes run one after the other: Y, Cb, Cr). Once it is set the
call returns `Error::Cancelled`. The target can then be partly written: the rows finished before
the flag was seen.
