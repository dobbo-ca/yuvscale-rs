#!/usr/bin/env bash
# The scaler gate (docs/gate.md). Runs inside the `gate` image of .github/ci/Dockerfile: makes the
# fixtures with ffmpeg (synthetic, or from the real clips under $CLIPS), scales them with
# yuvscale (`gate`, examples/gate.rs) and with an oracle using the same filter and sitings
# (zscale; zscale on a 4:4:4 frame for odd luma; the f64 model for odd chroma), and holds every
# frame to PSNR >= 50 dB per plane and SSIMULACRA2 >= 90. Writes $OUT/summary.md and
# $OUT/cases.tsv (text), the worst-5 crops under $OUT/worst (PNG), and exits non-zero on any
# miss.
#
# The synthetic cases can be split (ci.yml): SHARD=i/N runs every Nth group (source size and
# variant), starting at group i. MERGE=DIR runs no case: it reads DIR/gate-shard-*, fails unless
# their cases are each case of the whole list exactly once, and writes the report of all of them.
set -euo pipefail

export OUT=${OUT:-/out}
export WORK=${WORK:-/tmp/gate}
export FRAMES=8
export PSNR_FLOOR=50
export SSIM_FLOOR=90
# Set: the real-clip run (gate-clips.yml), from the clips listed in $CLIPS/ready.tsv.
CLIPS=${CLIPS:-}
SHARD=${SHARD:-1/1}
MERGE=${MERGE:-}
# 1: the group being listed runs here.
mine=1
JOBS=${JOBS:-$(nproc)}
mkdir -p "$OUT" "$WORK/res" "$WORK/crops"
status=0

if [ -n "$MERGE" ]; then
  # The versions and the ssimulacra2 self-check, as a shard printed them.
  sed '/^ssimulacra2 self-check/q' "$MERGE"/gate-shard-1/summary.md | tee "$OUT/summary.md"
else
  {
    if [ -n "$CLIPS" ]; then echo "## Scaler gate: real clips"; else echo "## Scaler gate"; fi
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
fi

# gen SOURCE WxH VARIANT OUT: $FRAMES moving frames of a synthetic source, as 8-bit SDR (sdr8,
# yuv420p), 10-bit SDR (sdr10, yuv420p10le) or 10-bit HLG BT.2020 limited range (hlg). An odd
# size is made at the next even size and cropped (zscale refuses odd 4:2:0 sizes; crop does not).
gen() {
  local src=$1 size=$2 variant=$3 out=$4 lav vf fmt=yuv420p10le max=1023 crop=""
  local w=${size%x*} h=${size#*x}
  if [ $((w % 2 + h % 2)) -ne 0 ]; then
    crop=",crop=$w:$h:0:0:exact=1"
    size="$((w + w % 2))x$((h + h % 2))"
  fi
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
  ffmpeg -nostdin -v error -f lavfi -i "$lav" -frames:v "$FRAMES" -vf "$vf$crop" -f rawvideo "$out"
}

# case_run FIXTURE SRC DST VARIANT SOURCE FILTER IN OUT LEG RANGE: one case, written to
# $WORK/res as one tab-separated line (the columns of cases.tsv, below). LEG is zscale (4:2:0,
# sitings IN to OUT), y444 (the Y planes in 4:4:4 frames against zscale) or model (the f64
# model). RANGE is limited, or full for the full-range case. A case with any difference also
# leaves the crops of its worst frame in $WORK/crops/NAME.
case_run() {
  local fx=$1 ss=$2 ds=$3 variant=$4 source=$5 filter=$6 cin=$7 cout=$8 leg=$9 range=${10}
  local depth=10 pix=yuv420p10le matrix=709 zf=filter=spline36 layout=420
  if [ "$variant" = sdr8 ]; then depth=8; pix=yuv420p; fi
  if [ "$variant" = hlg ]; then matrix=2020_ncl; fi
  if [ "$filter" = lanczos ]; then zf=filter=lanczos:param_a=3; fi
  local name="$leg-$variant-$source-$ss-$ds-$filter-$cin-$cout-$range" dir
  dir=$(mktemp -d "$WORK/case.XXXXXX")
  local zs="zscale=w=${ds%x*}:h=${ds#*x}:$zf:dither=none:rangein=$range:range=$range"
  gate scale "$fx" "$dir/ours.yuv" "$ss" "$ds" "$depth" "$filter" "$cin" "$cout"
  case $leg in
    zscale)
      ffmpeg -nostdin -v error -filter_threads 1 -f rawvideo -pix_fmt "$pix" -s "$ss" -i "$fx" \
        -vf "$zs:chromalin=$cin:chromal=$cout" -f rawvideo -pix_fmt "$pix" "$dir/oracle.yuv"
      ;;
    model)
      gate scale "$fx" "$dir/oracle.yuv" "$ss" "$ds" "$depth" "$filter" "$cin" "$cout" --reference
      ;;
    y444)
      # zimg checks divisibility only for subsampled planes, so odd luma goes through 4:4:4.
      layout=444
      pix=${pix/420/444}
      gate y444 "$fx" "$dir/src444.yuv" "$ss" "$depth"
      gate y444 "$dir/ours.yuv" "$dir/ours444.yuv" "$ds" "$depth"
      mv "$dir/ours444.yuv" "$dir/ours.yuv"
      ffmpeg -nostdin -v error -filter_threads 1 -f rawvideo -pix_fmt "$pix" -s "$ss" -i "$dir/src444.yuv" \
        -vf "$zs" -f rawvideo -pix_fmt "$pix" "$dir/oracle.yuv"
      rm -f "$dir/src444.yuv"
      ;;
    *) echo "unknown leg $leg" >&2; return 1 ;;
  esac
  local same
  same=$(gate cmp "$dir/ours.yuv" "$dir/oracle.yuv" "$ds" "$depth" "$layout" | awk '{ print $2 "\t" $3 "\t" $4 "\t" $6 "\t" $7 "\t" $8 }')
  # ours.yuv equal to oracle.yuv and FRAMES whole frames long: PSNR is inf and SSIMULACRA2 is
  # 100 by definition, so neither is run.
  local psnr side i ssim scores result=pass wf=0
  local w=${ds%x*} h=${ds#*x} samples
  if [ "$layout" = 420 ]; then samples=$((w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2)))
  else samples=$((3 * w * h)); fi
  if cmp -s "$dir/ours.yuv" "$dir/oracle.yuv" &&
    [ "$(wc -c < "$dir/ours.yuv")" -eq $((samples * (depth > 8 ? 2 : 1) * FRAMES)) ]; then
    psnr=$'inf\tinf\tinf'
    ssim=100.00000000
  else
    ffmpeg -nostdin -v error -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/ours.yuv" \
      -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/oracle.yuv" \
      -lavfi "psnr=stats_file=$dir/psnr.log" -f null -
    psnr=$(awk '
      function v(k) { return a[k] == "inf" ? 1e9 : a[k] + 0 }
      { for (i = 1; i <= NF; i++) if (split($i, kv, ":") == 2) a[kv[1]] = kv[2]
        if (NR == 1 || v("psnr_y") < y) y = v("psnr_y")
        if (NR == 1 || v("psnr_u") < u) u = v("psnr_u")
        if (NR == 1 || v("psnr_v") < w) w = v("psnr_v") }
      function show(x) { return x >= 1e9 ? "inf" : sprintf("%.2f", x) }
      END { if (NR == 0) { print "none\tnone\tnone"; exit }
            print show(y) "\t" show(u) "\t" show(w) }' "$dir/psnr.log")
    for side in ours oracle; do
      ffmpeg -nostdin -v error -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/$side.yuv" \
        -vf "zscale=matrixin=$matrix:rangein=$range:chromalin=$cout:filter=spline36,format=gbrp16le" \
        -pix_fmt rgb48be -start_number 0 "$dir/${side}_%04d.ppm"
    done
    scores=$(for ((i = 0; i < FRAMES; i++)); do
      printf -v f '%04d' "$i"
      ssimulacra2 "$dir/oracle_$f.ppm" "$dir/ours_$f.ppm" || exit 1
    done) || result=FAIL
    if [ "$(printf '%s\n' "$scores" | grep -c .)" -ne "$FRAMES" ]; then
      result=FAIL
    fi
    ssim=$(printf '%s\n' "$scores" | sort -g | head -n 1)
  fi
  if ! awk -v p="$psnr" -v s="$ssim" -v pf="$PSNR_FLOOR" -v sf="$SSIM_FLOOR" 'BEGIN {
      n = split(p, x, "\t"); ok = n == 3 && s != "" && s + 0 >= sf
      for (i = 1; i <= n; i++) if (x[i] != "inf" && !(x[i] + 0 >= pf)) ok = 0
      exit !ok }'; then
    result=FAIL
  fi
  if [ "$ss" = "$ds" ] && [ "$cin" = "$cout" ]; then
    # Identity must be byte-equal to the source and to zscale.
    if ! { cmp -s "$fx" "$dir/ours.yuv" && cmp -s "$dir/ours.yuv" "$dir/oracle.yuv"; }; then
      result=FAIL
    fi
  elif [ "$ss" = "$ds" ]; then
    # A siting change at the same size: luma byte-equal to the source and to zscale.
    local ymax
    ymax=$(gate cmp "$dir/ours.yuv" "$fx" "$ds" "$depth" | awk '{ print $6 }')
    if [ "$ymax" != 0 ] || [ "$(printf '%s\n' "$same" | cut -f 4)" != 0 ]; then
      result=FAIL
    fi
  fi
  # Full range takes zimg's limited-range integer path, so it must be byte-equal too.
  if [ "$range" = full ] && ! cmp -s "$dir/ours.yuv" "$dir/oracle.yuv"; then
    result=FAIL
  fi
  # The worst frame: lowest SSIMULACRA2, ties to the lowest plane PSNR.
  # With no psnr.log the frames are identical and it is frame 0.
  if [ -f "$dir/psnr.log" ]; then
    wf=$(printf '%s\n' "$scores" | awk -v pl="$dir/psnr.log" '
      BEGIN { while ((getline l < pl) > 0) { m = 1e9; n = split(l, f, " ")
                for (i = 1; i <= n; i++) if (split(f[i], kv, ":") == 2 && kv[1] ~ /^psnr_[yuv]$/) {
                  v = kv[2] == "inf" ? 1e9 : kv[2] + 0; if (v < m) m = v }
                p[k++] = m } }
      NF { if (!seen || $1 + 0 < s || ($1 + 0 == s && p[NR - 1] < q)) { seen = 1; s = $1 + 0; q = p[NR - 1]; w = NR - 1 } }
      END { print w + 0 }')
  fi
  if printf '%s\n' "$same" | awk -F'\t' '{ exit !($4 + $5 + $6 > 0) }'; then
    local cx cy cw ch c="$WORK/crops/$name"
    read -r cx cy cw ch < <(gate window "$dir/ours.yuv" "$dir/oracle.yuv" "$ds" "$depth" "$layout" "$wf")
    mkdir -p "$c"
    local cut="trim=start_frame=$wf:end_frame=$((wf + 1)),crop=$cw:$ch:$cx:$cy"
    ffmpeg -nostdin -v error -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/ours.yuv" \
      -f rawvideo -pix_fmt "$pix" -s "$ds" -i "$dir/oracle.yuv" -filter_complex \
      "[0]$cut,split[a][a2];[1]$cut,split[b][b2];[a2][b2]blend=all_mode=difference,lutyuv=y='min(val*8,maxval)':u='(maxval+1)/2':v='(maxval+1)/2'[d]" \
      -map '[a]' -frames:v 1 -update 1 "$c/ours.png" \
      -map '[b]' -frames:v 1 -update 1 "$c/oracle.png" \
      -map '[d]' -frames:v 1 -update 1 "$c/diff-x8.png"
    echo "frame $wf, window ${cw}x$ch at $cx,$cy" > "$c/where.txt"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$leg" "$variant" "$source" "$ss" "$ds" \
    "$filter" "$cin>$cout" "$range" "$psnr" "${ssim:-none}" "$same" "$result" "$wf" > "$WORK/res/$name.tsv"
  rm -rf "$dir"
}
export -f case_run

expected=0
# add FIXTURE SRC DST VARIANT SOURCE IN OUT LEG RANGE: one case per filter.
add() {
  local filter
  for filter in lanczos spline36; do
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s>%s\t%s\n' "$8" "$4" "$5" "$2" "$3" "$filter" "$6" "$7" "$9" >> "$WORK/all.tsv"
    if [ "$mine" -eq 0 ]; then continue; fi
    echo "$1 $2 $3 $4 $5 $filter $6 $7 $8 $9" >> "$WORK/cases.txt"
    expected=$((expected + 1))
  done
}
# Runs the cases in cases.txt, then drops the fixtures.
run_group() {
  [ -s "$WORK/cases.txt" ] || return 0
  echo "$1: $(wc -l < "$WORK/cases.txt") cases"
  xargs -P "$JOBS" -L 1 bash -euo pipefail -c 'case_run "$@"' _ < "$WORK/cases.txt" || status=1
  rm -f "$WORK"/fx-*.yuv
  : > "$WORK/cases.txt"
}
: > "$WORK/cases.txt"
: > "$WORK/all.tsv"

if [ -z "$CLIPS" ]; then
  SOURCES="zoneplate testsrc2 mandelbrot noise gradients checker"
  declare -A TARGETS=(
    [1280x720]="640x360 1280x360 1280x720"
    [1920x1080]="1280x720 640x360"
    [3840x2160]="1920x1080"
    [1080x1920]="720x1280"
    [1922x1082]="1920x1080"
    [1281x721]="1280x720"
    [1919x1079]="1918x1078"
    [721x1281]="720x1280"
  )
  group=0
  for ss in 1280x720 1920x1080 3840x2160 1080x1920 1922x1082 1281x721 1919x1079 721x1281; do
    for variant in sdr8 sdr10 hlg; do
      mine=$((group % ${SHARD#*/} == ${SHARD%/*} - 1))
      if [ -n "$MERGE" ]; then mine=0; fi
      group=$((group + 1))
      for source in $SOURCES; do
        fx="$WORK/fx-$variant-$source-$ss.yuv"
        if [ "$mine" -eq 1 ]; then gen "$source" "$ss" "$variant" "$fx"; fi
        for ds in ${TARGETS[$ss]}; do
          case $ss in
            1281x721 | 1919x1079 | 721x1281)
              # Odd sizes: luma by zscale in a 4:4:4 frame, chroma by the f64 model.
              add "$fx" "$ss" "$ds" "$variant" "$source" left left y444 limited
              add "$fx" "$ss" "$ds" "$variant" "$source" left left model limited
              ;;
            *) add "$fx" "$ss" "$ds" "$variant" "$source" left left zscale limited ;;
          esac
        done
        if [ "$variant" != sdr8 ] && [ "$ss" = 1920x1080 ]; then
          # The five other sitings kept, and the conversions 1, 3, 4, 5 to 0.
          for loc in center topleft top bottomleft bottom; do
            add "$fx" "$ss" 1280x720 "$variant" "$source" "$loc" "$loc" zscale limited
          done
          for loc in center top bottomleft bottom; do
            add "$fx" "$ss" 1280x720 "$variant" "$source" "$loc" left zscale limited
          done
        fi
        if [ "$variant" != sdr8 ] && [ "$ss" = 1280x720 ]; then
          # The conversions at the same size: luma copied, chroma resampled.
          for loc in center top bottomleft bottom; do
            add "$fx" "$ss" 1280x720 "$variant" "$source" "$loc" left zscale limited
          done
        fi
        if [ "$variant" = sdr8 ] && [ "$ss" = 1920x1080 ]; then
          add "$fx" "$ss" 1280x720 "$variant" "$source" left left zscale full
        fi
      done
      run_group "$ss $variant"
    done
  done

  if [ -n "$MERGE" ]; then
    for dir in "$MERGE"/gate-shard-*; do
      cp "$dir/cases.tsv" "$WORK/res/${dir##*-}.tsv"
      if [ -d "$dir/worst" ]; then cp -r "$dir/worst/." "$WORK/crops/"; fi
    done
    expected=$(wc -l < "$WORK/all.tsv")
    upscale=$(sed -n 's/^- Upscale request: //p' "$MERGE"/gate-shard-*/summary.md | sort -u)
    case $upscale in pass:*) ;; *) status=1 ;; esac
  else
    # An upscale request must fail with yuvscale's Upscale error.
    if gate scale /dev/null "$WORK/up.yuv" 640x360 1280x720 8 lanczos left left 2> "$WORK/up.err"; then
      upscale="FAIL: an upscale was accepted"
      status=1
    elif grep -q 'upscale' "$WORK/up.err"; then
      upscale="pass: $(cat "$WORK/up.err")"
    else
      upscale="FAIL: $(cat "$WORK/up.err")"
      status=1
    fi
  fi
else
  # Real clips: ready.tsv (tests/gate/fetch-clips.sh) lists the fetched, hash- and
  # licence-checked clips, tab-separated: name, variant, crop size, targets (space-separated),
  # seek seconds and first image number ("-" for the one not used), input file or image
  # pattern, input tags of an HLG conversion ("-" for none).
  upscale="not run (real clips)"
  while IFS=$'\t' read -r name variant crop targets seek first input tags; do
    fx="$WORK/fx-$name.yuv"
    vf="crop=${crop%x*}:${crop#*x}"
    if [ "$variant" = hlg ]; then
      vf+=",format=gbrp16le,zscale=$tags:transfer=arib-std-b67:primaries=2020:matrix=2020_ncl:range=limited:chromal=left,format=yuv420p10le"
    else
      vf+=",format=yuv420p"
    fi
    if [ "$first" != - ]; then
      ffmpeg -nostdin -v error -start_number "$first" -i "$CLIPS/$input" -frames:v "$FRAMES" -vf "$vf" -f rawvideo "$fx"
    else
      ffmpeg -nostdin -v error -ss "$seek" -i "$CLIPS/$input" -frames:v "$FRAMES" -vf "$vf" -f rawvideo "$fx"
    fi
    for ds in $targets; do
      add "$fx" "$crop" "$ds" "$variant" "$name" left left zscale limited
    done
    run_group "$name"
  done < "$CLIPS/ready.tsv"
fi

# Columns of cases.tsv: 1 leg, 2 variant, 3 source, 4 src, 5 dst, 6 filter, 7 sitings in>out,
# 8 range, 9-11 PSNR Y Cb Cr, 12 SSIMULACRA2, 13-15 identical % Y Cb Cr, 16-18 largest
# difference Y Cb Cr, 19 result, 20 worst frame.
cat "$WORK"/res/*.tsv 2>/dev/null | sort > "$OUT/cases.tsv" || true
# A case that no shard ran, or that ran twice, is shown here (columns 1-8 name a case).
if [ -n "$MERGE" ] && ! diff <(sort "$WORK/all.tsv") <(cut -f 1-8 "$OUT/cases.tsv" | sort); then status=1; fi
total=$(wc -l < "$OUT/cases.tsv")
misses=$(awk -F'\t' '$19 != "pass"' "$OUT/cases.tsv" | wc -l)
if [ "$total" -ne "$expected" ] || [ "$misses" -ne 0 ] || [ "$expected" -eq 0 ]; then status=1; fi
# The default-filter rule (docs/design.md section 10): Lanczos-3 if all its cases pass, else
# spline36 if all of its pass.
all_pass() { awk -F'\t' -v f="$1" '$6 == f && $19 != "pass" { bad = 1 } END { exit bad }' "$OUT/cases.tsv"; }
if all_pass lanczos; then pick=lanczos3; elif all_pass spline36; then pick=spline36; else pick="none (both filters miss)"; fi

# The worst 5 cases with a difference (lowest SSIMULACRA2, ties to the lowest plane PSNR): the
# crops of their worst frame, ours, the oracle's and the difference times 8.
mkdir -p "$OUT/worst"
worst=0
while read -r name; do
  if [ "$worst" -lt 5 ] && [ -d "$WORK/crops/$name" ]; then
    cp -r "$WORK/crops/$name" "$OUT/worst/$name"
    worst=$((worst + 1))
  fi
done < <(awk -F'\t' '
  function lo(a, b) { a = a == "inf" ? 1e9 : a + 0; b = b == "inf" ? 1e9 : b + 0; return a < b ? a : b }
  { print $12 "\t" lo(lo($9, $10), $11) "\t" $1 "-" $2 "-" $3 "-" $4 "-" $5 "-" $6 "-" $7 "-" $8 }' "$OUT/cases.tsv" \
  | sed 's/>/-/' | sort -t$'\t' -k1,1g -k2,2g | cut -f 3)

{
  if [ "$status" -eq 0 ]; then echo "**Result: pass**"; else echo "**Result: FAIL**"; fi
  echo
  echo "- Cases: $total of $expected, $misses below a floor (PSNR >= $PSNR_FLOOR dB per plane, SSIMULACRA2 >= $SSIM_FLOOR, identity byte-equal, luma byte-equal at a siting change of the same size, full range byte-equal)."
  echo "- Upscale request: $upscale"
  echo "- Default filter by the rule: $pick"
  echo "- Crops of the worst cases with a difference (gate-worst artifact): $worst"
  awk -F'\t' '
    function lo(x, cur) { return (x != "inf" && (cur == "" || x + 0 < cur + 0)) ? x : cur }
    { for (i = 9; i <= 11; i++) p = lo($i, p); s = lo($12, s)
      for (i = 13; i <= 15; i++) { same = lo($i, same); if ($(i + 3) + 0 > d) d = $(i + 3) + 0 } }
    END { printf "- Lowest PSNR %s dB (blank: all identical), lowest SSIMULACRA2 %s, lowest identical share %s%%, largest difference %d.\n", p, s, same, d }' "$OUT/cases.tsv"
  echo
  echo "| leg | variant | source | size | filter | sitings | range | PSNR Y | Cb | Cr | SSIMULACRA2 | identical Y % | Cb % | Cr % | max diff Y | Cb | Cr | result |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  awk -F'\t' '{ printf "| %s | %s | %s | %s to %s | %s | %s | %s |", $1, $2, $3, $4, $5, $6, $7, $8
                for (i = 9; i <= 19; i++) printf " %s |", $i; print "" }' "$OUT/cases.tsv"
} | tee -a "$OUT/summary.md"

exit "$status"
