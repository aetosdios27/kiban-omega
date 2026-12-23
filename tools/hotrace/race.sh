#!/bin/bash
# race.sh <8|64> [rounds] [seconds]: every engine and workload, in turns. One line per run.
set -u
cd "$(dirname "$0")"; W=$PWD/work; V=$1 R=${2:-5} N=${3:-3}; D=$W/data
K=kiban/target/release
run() { # <engine> <z|u> <write %>
  mkdir -p "$D"; chattr +C "$D" 2>/dev/null
  local t="5000000 16 2097152"
  case $1 in
    kiban-memory) VAL=$V timeout 60 $K/memory $t "$W/traces/$2.bin" "$3" 1 "$N" ;;
    kiban-5ms) VAL=$V POCKET_L0_MIB=2048 timeout 60 $K/saving $t "$W/traces/$2.bin" "$3" 1 "$N" none "$D" ;;
    faster-memory) timeout 60 "$W/faster$V" faster $t "$W/traces/$2.bin" "$3" 1 "$N" 0 "$D" ;;
    faster-1s) timeout 60 "$W/faster$V" faster $t "$W/traces/$2.bin" "$3" 1 "$N" 1000 "$D" ;;
    tsavorite-memory) tsavorite "$2" "$3" 0 ;;
    tsavorite-1s) tsavorite "$2" "$3" 1000 ;;
  esac 2>&1
  rm -r -- "${D:?}"
}
tsavorite() {
  timeout 90 docker run --rm --init --network none --security-opt seccomp=unconfined --memory 12g -u "$(id -u):$(id -g)" \
    -e HOME=/tmp -e DOTNET_gcServer=1 -e DOTNET_TieredCompilation=0 -e VAL="$V" -e INDEX_MB=512 -e CKPT=snapshot \
    -v "$W/garnet/libs/storage/Tsavorite/cs/benchmark/Trace.benchmark/bin/Release/net10.0:/b:ro" -v "$W/traces:/t:ro" -v "$D:/d" \
    hotrace-tsavorite dotnet /b/Trace.benchmark.dll 5000000 16 2097152 "/t/$1.bin" "$2" 1 "$N" "$3" /d
}
for r in $(seq "$R"); do for w in "z 0" "z 5" "z 50" "u 50"; do
  E=(kiban-memory faster-memory tsavorite-memory kiban-5ms tsavorite-1s faster-1s)
  [ "$w" = "z 0" ] && E=(kiban-memory faster-memory tsavorite-memory kiban-5ms)
  for i in "${!E[@]}"; do
    e=${E[$(((i + r) % ${#E[@]}))]}
    sleep 4 # a hot CPU is a slow one
    echo "$V B | $w% writes | $e | $(run "$e" $w | grep -E '^ops|^read|^write|^end|rror|panick' | tr '\n' ' ')"
  done
done; done
