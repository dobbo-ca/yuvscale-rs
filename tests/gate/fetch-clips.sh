#!/usr/bin/env bash
# Fetches the real clips of clips.toml into DIR for the gate-clips job (docs/gate.md). Runs on
# the CI runner, never in a PR. Every file must match its pinned sha256 (an empty or wrong one
# fails, printing the hash got); a file with unzip = "true" is then extracted into DIR. A clip with a licence_file is used only if that text has the
# licence_line as a whole line and names no NonCommercial or NoDerivatives term; otherwise it
# is left out and the HLG cases stay synthetic. Writes DIR/ready.tsv (the clips gate.sh runs)
# and DIR/report.md.
#
# Usage: fetch-clips.sh CLIPS_TOML DIR
set -euo pipefail

toml=$1
dir=$2
mkdir -p "$dir"

# The [[clip]] and [[file]] tables as TSV (only `key = "value"` lines are read).
awk -v clips="$dir/clips.tsv" -v files="$dir/files.tsv" '
  BEGIN { OFS = "\t"; printf "" > clips; printf "" > files }
  function d(x) { return x == "" ? "-" : x }
  function flush() {
    if (kind == "clip")
      print v["name"], v["enabled"], v["variant"], v["crop"], v["targets"], d(v["seek"]), d(v["first"]),
        v["input"], d(v["tags"]), d(v["licence_file"]), d(v["licence_line"]) > clips
    else if (kind == "file")
      print v["clip"], v["name"], v["url"], d(v["sha256"]), d(v["unzip"]) > files
    split("", v); kind = ""
  }
  /^\[\[clip\]\]/ { flush(); kind = "clip"; next }
  /^\[\[file\]\]/ { flush(); kind = "file"; next }
  /^[a-z0-9_]+ *= *"/ { k = $0; sub(/ *=.*/, "", k); val = $0; sub(/^[^"]*"/, "", val); sub(/"[^"]*$/, "", val); v[k] = val }
  END { flush() }' "$toml"

status=0
bad=" "
: > "$dir/report.md"
note() { echo "- $*" | tee -a "$dir/report.md"; }
enabled() { awk -F'\t' -v c="$1" '$1 == c && $2 == "true" { ok = 1 } END { exit !ok }' "$dir/clips.tsv"; }

while IFS=$'\t' read -r clip name url sha zip; do
  [ "$sha" = - ] && sha=
  enabled "$clip" || continue
  f="$dir/$name"
  if [ -n "$sha" ] && [ -f "$f" ] && [ "$(sha256sum < "$f" | cut -d' ' -f1)" = "$sha" ]; then
    continue
  fi
  if ! curl -fsSL --retry 3 -o "$f.part" "$url"; then
    note "$clip: $name: download failed ($url)"
    status=1
    bad+="$clip "
    continue
  fi
  mv "$f.part" "$f"
  got=$(sha256sum < "$f" | cut -d' ' -f1)
  if [ -z "$sha" ]; then
    note "$clip: $name: no sha256 pinned in clips.toml; got $got"
    if [ "$zip" = true ]; then
      note "$clip: $name: members: $(unzip -Z1 "$f" | tr '\n' ' ')"
    fi
  elif [ "$got" != "$sha" ]; then
    note "$clip: $name: sha256 $got, expected $sha"
  elif [ "$zip" != true ] || unzip -o -j -q "$f" -d "$dir"; then
    continue
  else
    note "$clip: $name: unzip failed"
  fi
  status=1
  bad+="$clip "
done < "$dir/files.tsv"

: > "$dir/ready.tsv"
while IFS=$'\t' read -r name on variant crop targets seek first input tags lfile lline; do
  if [ "$on" != true ]; then
    note "$name: disabled in clips.toml"
    continue
  fi
  if [[ "$bad" == *" $name "* ]]; then
    note "$name: not used (a file failed)"
    continue
  fi
  probe=$input
  if [ "$first" != - ]; then
    # shellcheck disable=SC2059 # the input is a printf frame pattern
    probe=$(printf "$input" "$((10#$first))")
  fi
  if [ ! -f "$dir/$probe" ]; then
    note "$name: $probe is not in the fetched files"
    status=1
    continue
  fi
  if [ "$lfile" != - ]; then
    text=$(sed 's/[[:space:]]*$//' "$dir/$lfile")
    if ! grep -qxF "$lline" <<< "$text" || grep -qiE 'non-?commercial|no-?derivatives' <<< "$text"; then
      note "$name: licence text is not \"$lline\"; not used (HLG stays synthetic)"
      continue
    fi
    note "$name: licence checked: \"$lline\" in $lfile"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$variant" "$crop" "$targets" "$seek" "$first" "$input" "$tags" >> "$dir/ready.tsv"
  note "$name: ready ($variant, $crop to $targets)"
done < "$dir/clips.tsv"

exit "$status"
