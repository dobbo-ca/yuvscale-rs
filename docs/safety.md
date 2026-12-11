# Safety and SIMD

The scalar passes in `src/scaler.rs` are always built and are the reference. Two SIMD tiers sit
beside them in `src/simd/`: AVX2 on x86_64 and NEON on aarch64, each with a vertical and a
horizontal pass for every sample type (`u8`, `u16` at depth 8, `u16` at depth 10, and the `u16`
intermediate). Every tier gives the scalar bytes for every input.

## Dispatch

- The tier is detected once (`is_x86_feature_detected!("avx2")`,
  `is_aarch64_feature_detected!("neon")`), best first, and kept in a `OnceLock`.
- `YUVSCALE_SIMD=scalar` forces scalar. `YUVSCALE_SIMD=avx2` caps x86_64 at AVX2, which is the best
  x86_64 tier today, so it changes nothing yet; CI uses it (and the bench will, in PR 4)
  so the AVX2 results stay AVX2 once a higher tier exists. `YUVSCALE_SIMD=avx512` asks for
  AVX-512, which has no tier yet
  (design.md section 9: only if the bench shows a 10% gain). Any other value detects normally.
- A tier the CPU lacks is not a panic: the best tier it has runs. The unit test
  `simd_tier_in_use` fails when `YUVSCALE_SIMD` asked for a tier that is not the one in use, and
  prints the tier with `--nocapture`, so a CI log shows what each run tested.
- `yuvscale::tier()` reports `"avx2"`, `"neon"` or `"generic"` (scalar). It takes no `Limits`: it
  spawns no thread and allocates only once, on the first call, to read `YUVSCALE_SIMD`.
- `Scaler::scale` reads the tier once per call and passes it to every pass. A pass row asks the
  tier for the outputs it can do; the tier returns how many it finished from the start of the row,
  and the scalar code does the rest. A fuzzing build (`--cfg fuzzing`) also has
  `yuvscale::force_scalar(bool)`, which makes every pass scalar while set (docs/fuzzing.md).

## Kernels

| Tier | Vertical pass | Horizontal pass |
|---|---|---|
| AVX2 | 16 columns per step: the rows of a tap pair interleaved (VPUNPCKLWD, VPUNPCKHWD), VPMADDWD with the pair `(c[k], c[k + 1])`, two `i32` accumulators | per output, VPMADDWD of 16 taps and 16 samples per step into one `i32` accumulator, then a horizontal add |
| NEON | 8 columns per step: SMLAL and SMLAL2 by each tap, two `i32` accumulators | per output, SMLAL and SMLAL2 of 8 taps and 8 samples per step, then ADDV |

- Loaders: `u8` widens to `v << 8` (VPMOVZXBW and a shift; USHLL #8), `u16` at depth 8 to
  `min(v, 255) << 8` (VPMINUW; UMIN), `u16` at depth 10 and the intermediate as they are. Then the
  top bit is flipped, which is the scalar load minus 32768 as an `i16` lane.
- The tier computes only the tap sums. Each output then goes through the scalar code's own
  `finish` (`((acc + 8192) >> 14) + 32768`, clamped to `[0, max]`) and its store (the `u16`
  intermediate, or the sample: round half to even to 8 bits at depth 8), the same closure the
  scalar pass calls.
- Horizontal: tap rows are `width` taps long and packed, so the last step of an output loads taps
  past the row (the next row's) and masks them to 0 with a mask built once per pass. Its samples
  come from the row start to the end of the plane, so a step may read samples of the next row;
  each is multiplied by a zero tap. When a step's taps or samples would run past the end of the
  table or the plane, the tier stops there and the scalar code does that output and the rest of
  the row (in practice the last one or two outputs of the last rows).
- Vertical: a step needs its 16 (8) columns in every tap row; a short slice stops the tier there.
  Odd column counts end in a scalar tail.

### Why every tier equals scalar

- The loads give the same 16-bit value as the scalar load, bit for bit (above).
- The scalar sum is a wrapping `i32` sum of `i16 x i16` products. Each product is exact in `i32`
  in every tier (VPMADDWD, SMLAL). The tiers add the same products in another order, with
  wrapping adds (VPADDD, the adds inside VPMADDWD, SMLAL, ADDV, the horizontal add). Addition
  modulo `2^32` does not depend on the order, so the `i32` sum is the same, overflow included.
  VPMADDWD's one saturating-looking case, both products `-32768 x -32768`, wraps to `-2^31`,
  which is the modular sum too.
- A masked tap is 0, so its product is 0 whatever the sample.
- The rounding, clamping and narrowing are the scalar code, run on that sum.
- There is no error diffusion in the passes (it is in the tap tables, built once in f64 for every
  tier).

So the bytes do not depend on the tier, and the gate's results do not either.

## Unsafe

`unsafe` is denied crate-wide (`#![deny(unsafe_code)]`) and allowed only in `src/simd/avx2.rs` and
`src/simd/neon.rs`:

- Load and store helpers, each taking an array reference, so the array type proves the bytes are
  in bounds (all unaligned): AVX2 `ld128(&[u8; 16])` (SSE2, baseline on x86_64), `ldw(&[u16; 16])`,
  `ldc(&[i16; 16])`, `st(&mut [i32; 8])`; NEON `ldb(&[u8; 8])`, `ldw(&[u16; 8])`, `ldc(&[i16; 8])`,
  `st(&mut [i32; 4])` (NEON is baseline on aarch64).
- Two dispatch fns per tier, `v_row` and `h_row`, each calling its `#[target_feature]` kernel
  under a SAFETY comment. They take the tier's `Token`, a type whose only field is private to its
  module, so only that module's `detect` can build one, after the CPU check; the compiler, not a
  convention, keeps a kernel from running on a CPU without the tier.
- The kernels are safe `#[target_feature]` fns with no `unsafe` in them. Every slice access is
  checked (`get`, `first_chunk`, `as_chunks_mut`); a failed one ends the tier's part of the row.

Not done: AVX-512 (design.md section 9: only if the bench shows a 10% gain over AVX2), and the
design's 4-outputs-at-once horizontal sum and padded row buffer: the masked last step and the
read to the end of the plane do the same job without a buffer, so `max_alloc` is unchanged.
