#!/usr/bin/env bash
# The scaler gate (docs/testing.md). Runs inside the `gate` image of .github/ci/Dockerfile:
# makes the synthetic fixtures with ffmpeg, scales them with yuvscale (`gate`, examples/gate.rs)
# and with zscale (the oracle) using the same filter and siting, and holds every frame to
# PSNR >= 50 dB per plane and SSIMULACRA2 >= 90. Writes $OUT/summary.md and $OUT/cases.tsv
# (text only) and exits non-zero on any miss.
set -euo pipefail

export OUT=${OUT:-/out}
export WORK=${WORK:-/tmp/gate}
export FRAMES=8
export PSNR_FLOOR=50
export SSIM_FLOOR=90
JOBS=${JOBS:-$(nproc)}
mkdir -p "$OUT" "$WORK/res"
status=0

{
  echo "## Scaler gate"
  echo
  echo '```'
  ffmpeg -hide_banner -version | head -n 1
  dpkg-query -W 'libzimg*' 2>/dev/null || echo "zimg package not found"
  echo "ssimulacra2 from libjxl ${SSIMULACRA2_TAG:-unknown}"
  echo '```'
  echo
} | tee "$OUT/summary.md"

# ssimulacra2 must give an image 100 against itself.
ffmpeg -nostdin -v error -f lavfi -i "testsrc2=s=256x144" -frames:v 1 -update 1 -pix_fmt rgb48be "$WORK/self.ppm"
self=$(ssimulacra2 "$WORK/self.ppm" "$WORK/self.ppm")
if awk -v s="$self" 'BEGIN { exit !(s > 99.999) }'; then
  echo "ssimulacra2 self-check: $self" | tee -a "$OUT/summary.md"
else
  echo "ssimulacra2 self-check failed: $self, not 100" | tee -a "$OUT/summary.md"
  exit 1
fi

# gen SOURCE WxH VARIANT OUT: $FRAMES moving frames of a synthetic source, as 8-bit SDR (sdr8,
# yuv420p), 10-bit SDR (sdr10, yuv420p10le) or 10-bit HLG BT.2020 limited range (hlg).
gen() {
  local src=$1 size=$2 variant=$3 out=$4 lav vf fmt=yuv420p10le max=1023
  if [ "$variant" = sdr8 ]; then fmt=yuv420p; max=255; fi
  case $src in
    # Precision 6 keeps zoneplate's integer phase within range at 3840 wide; kx2 = ky2 = 32
    # reaches the Nyquist frequency at the edges.
    zoneplate) lav="zoneplate=s=$size:precision=6:kx2=32:ky2=32:kt=3:ku=16:kv=40" ;;
    testsrc2) lav="testsrc2=s=$size" ;;
    mandelbrot) lav="mandelbrot=s=$size:maxiter=256" ;;
    gradients) lav="gradients=s=$size:speed=0.05" ;;
    noise | checker) lav="nullsrc=s=$size" ;;
    *) echo "unknown source $src" >&2; return 1 ;;
  esac
  if [ "$variant" = hlg ]; then
    case $src in
      noise) vf="format=gbrp,geq=r='min(trunc(random(1)*256),255)':g='min(trunc(random(2)*256),255)':b='min(trunc(random(3)*256),255)'," ;;
      checker) vf="format=gbrp,geq=r='255*mod(X+Y+N,2)':g='255*mod(X+Y+N+1,2)':b='255*mod(X+Y+N,2)'," ;;
      *) vf="" ;;
    esac
    # Lavfi frames carry no transfer or primaries, so the input tags are set.
    vf+="format=gbrp,zscale=transferin=709:primariesin=709:transfer=arib-std-b67:primaries=2020:matrix=2020_ncl:range=limited:chromal=left,format=yuv420p10le"
  else
    local n=$((max + 1))
    case $src in
      noise) vf="format=$fmt,geq=lum='min(trunc(random(1)*$n),$max)':cb='min(trunc(random(2)*$n),$max)':cr='min(trunc(random(3)*$n),$max)'" ;;
      checker) vf="format=$fmt,geq=lum='$max*mod(X+Y+N,2)':cb='$max*mod(X+Y+N+1,2)':cr='$max*mod(X+Y+N,2)'" ;;
      *) vf="format=$fmt" ;;
    esac
  fi
  ffmpeg -nostdin -v error -f lavfi -i "$lav" -frames:v "$FRAMES" -vf "$vf" -f rawvideo "$out"
}

# case_run FIXTURE SRC DST VARIANT SOURCE FILTER: one case, written to $WORK/res as one
# tab-separated line: variant, source, src, dst, filter, the lowest PSNR of Y, Cb and Cr over the
# frames ("inf": identical), the lowest SSIMULACRA2, the share of identical samples and the
# largest difference per plane, and pass or FAIL.
case_run() {
  local fx=$1 ss=$2 ds=$3 variant=$4 source=$5 filter=$6
  local depth=10 pix=yuv420p10le matrix=709 zf=filter=spline36
  if [ "$variant" = sdr8 ]; then depth=8; pix=yuv420p; fi
  if [ "$variant" = hlg ]; then matrix=2020_ncl; fi
  if [ "$filter" = lanczos ]; then zf=filter=lanczos:param_a=3; fi
  local name="$variant-$source-$ss-$ds-$filter" dir
  dir=$(mktemp -d "$WORK/case.XXXXXX")
  gate scale "$fx" "$dir/ours.yuv" "$ss" "$ds" "$depth" "$filter"
  ffmpeg -nostdin -v error -filter_threads 1 -f rawvideo -pix_fmt "$pix" -s "$ss" -i "$fx" \
    -vf "zscale=w=${ds%x*}:h=${ds#*x}:$zf:dither=none:chromalin=left:chromal=left:rangein=limited:range=limited" \
    -f rawvideo -pix_fmt "$pix" "$dir/oracle.yuv"
  local same
  same=$(gate cmp "$dir/ours.yuv" "$dir/oracle.yuv" "$ds" "$depth" | awk '{ print $2 "\t" $3 "\t" $4 "\t" $6 "\t" $7 "\t" $8 }')
  ffmpeg -nostdin -v error -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/ours.yuv" \
    -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/oracle.yuv" \
    -lavfi "psnr=stats_file=$dir/psnr.log" -f null -
  local psnr
  psnr=$(awk '
    function v(k) { return a[k] == "inf" ? 1e9 : a[k] + 0 }
    { for (i = 1; i <= NF; i++) if (split($i, kv, ":") == 2) a[kv[1]] = kv[2]
      if (NR == 1 || v("psnr_y") < y) y = v("psnr_y")
      if (NR == 1 || v("psnr_u") < u) u = v("psnr_u")
      if (NR == 1 || v("psnr_v") < w) w = v("psnr_v") }
    function show(x) { return x >= 1e9 ? "inf" : sprintf("%.2f", x) }
    END { if (NR == 0) { print "none\tnone\tnone"; exit }
          print show(y) "\t" show(u) "\t" show(w) }' "$dir/psnr.log")
  local side
  for side in ours oracle; do
    ffmpeg -nostdin -v error -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/$side.yuv" \
      -vf "zscale=matrixin=$matrix:rangein=limited:chromalin=left:filter=spline36,format=gbrp16le" \
      -pix_fmt rgb48be -start_number 0 "$dir/${side}_%04d.ppm"
  done
  local i ssim scores result=pass
  scores=$(for ((i = 0; i < FRAMES; i++)); do
    printf -v f '%04d' "$i"
    ssimulacra2 "$dir/oracle_$f.ppm" "$dir/ours_$f.ppm" || exit 1
  done) || result=FAIL
  if [ "$(printf '%s\n' "$scores" | grep -c .)" -ne "$FRAMES" ]; then
    result=FAIL
  fi
  ssim=$(printf '%s\n' "$scores" | sort -g | head -n 1)
  if ! awk -v p="$psnr" -v s="$ssim" -v pf="$PSNR_FLOOR" -v sf="$SSIM_FLOOR" 'BEGIN {
      n = split(p, x, "\t"); ok = n == 3 && s != "" && s + 0 >= sf
      for (i = 1; i <= n; i++) if (x[i] != "inf" && !(x[i] + 0 >= pf)) ok = 0
      exit !ok }'; then
    result=FAIL
  fi
  # Identity must be byte-equal to the source and to zscale.
  if [ "$ss" = "$ds" ] && ! { cmp -s "$fx" "$dir/ours.yuv" && cmp -s "$dir/ours.yuv" "$dir/oracle.yuv"; }; then
    result=FAIL
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$variant" "$source" "$ss" "$ds" "$filter" \
    "$psnr" "${ssim:-none}" "$same" "$result" > "$WORK/res/$name.tsv"
  rm -rf "$dir"
}
export -f case_run

SOURCES="zoneplate testsrc2 mandelbrot noise gradients checker"
declare -A TARGETS=(
  [1280x720]="640x360 1280x360 1280x720"
  [1920x1080]="1280x720 640x360"
  [3840x2160]="1920x1080"
  [1080x1920]="720x1280"
  [1922x1082]="1920x1080"
)
expected=0
for ss in 1280x720 1920x1080 3840x2160 1080x1920 1922x1082; do
  for variant in sdr8 sdr10 hlg; do
    : > "$WORK/cases.txt"
    for source in $SOURCES; do
      fx="$WORK/fx-$variant-$source-$ss.yuv"
      gen "$source" "$ss" "$variant" "$fx"
      for ds in ${TARGETS[$ss]}; do
        for filter in lanczos spline36; do
          echo "$fx $ss $ds $variant $source $filter" >> "$WORK/cases.txt"
          expected=$((expected + 1))
        done
      done
    done
    echo "$ss $variant: $(wc -l < "$WORK/cases.txt") cases"
    xargs -P "$JOBS" -L 1 bash -euo pipefail -c 'case_run "$@"' _ < "$WORK/cases.txt" || status=1
    rm -f "$WORK"/fx-*.yuv
  done
done

# An upscale request must fail with yuvscale's Upscale error.
if gate scale /dev/null "$WORK/up.yuv" 640x360 1280x720 8 lanczos 2> "$WORK/up.err"; then
  upscale="FAIL: an upscale was accepted"
  status=1
elif grep -q 'upscale' "$WORK/up.err"; then
  upscale="pass: $(cat "$WORK/up.err")"
else
  upscale="FAIL: $(cat "$WORK/up.err")"
  status=1
fi

# Columns of cases.tsv: 1 variant, 2 source, 3 src, 4 dst, 5 filter, 6-8 PSNR Y Cb Cr,
# 9 SSIMULACRA2, 10-12 identical % Y Cb Cr, 13-15 largest difference Y Cb Cr, 16 result.
cat "$WORK"/res/*.tsv 2>/dev/null | sort > "$OUT/cases.tsv" || true
total=$(wc -l < "$OUT/cases.tsv")
misses=$(awk -F'\t' '$16 != "pass"' "$OUT/cases.tsv" | wc -l)
if [ "$total" -ne "$expected" ] || [ "$misses" -ne 0 ]; then status=1; fi
# The default-filter rule (docs/design.md section 10): Lanczos-3 if all its cases pass, else
# spline36 if all of its pass.
all_pass() { awk -F'\t' -v f="$1" '$5 == f && $16 != "pass" { bad = 1 } END { exit bad }' "$OUT/cases.tsv"; }
if all_pass lanczos; then pick=lanczos3; elif all_pass spline36; then pick=spline36; else pick="none (both filters miss)"; fi

{
  if [ "$status" -eq 0 ]; then echo "**Result: pass**"; else echo "**Result: FAIL**"; fi
  echo
  echo "- Cases: $total of $expected, $misses below a floor (PSNR >= $PSNR_FLOOR dB per plane, SSIMULACRA2 >= $SSIM_FLOOR, identity byte-equal)."
  echo "- Upscale request: $upscale"
  echo "- Default filter by the rule: $pick"
  awk -F'\t' '
    function lo(x, cur) { return (x != "inf" && (cur == "" || x + 0 < cur + 0)) ? x : cur }
    { for (i = 6; i <= 8; i++) p = lo($i, p); s = lo($9, s)
      for (i = 10; i <= 12; i++) { same = lo($i, same); if ($(i + 3) + 0 > d) d = $(i + 3) + 0 } }
    END { printf "- Lowest PSNR %s dB (blank: all identical), lowest SSIMULACRA2 %s, lowest identical share %s%%, largest difference %d.\n", p, s, same, d }' "$OUT/cases.tsv"
  echo
  echo "| variant | source | size | filter | PSNR Y | Cb | Cr | SSIMULACRA2 | identical Y % | Cb % | Cr % | max diff Y | Cb | Cr | result |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  awk -F'\t' '{ printf "| %s | %s | %s to %s | %s |", $1, $2, $3, $4, $5
                for (i = 6; i <= 16; i++) printf " %s |", $i; print "" }' "$OUT/cases.tsv"
} | tee -a "$OUT/summary.md"

exit "$status"
