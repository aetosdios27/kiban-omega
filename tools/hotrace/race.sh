#!/bin/bash
# race.sh [--quick] <8|64> [rounds] [seconds]: every engine and workload, in turns. One line per run.
#
# Optional fast-iteration overrides (defaults preserve the full publication race unchanged):
#   --quick                 Shortcut for ROUNDS=1 SECS=1 COOL=0 ENGINES="kiban-memory kiban-5ms" WORKLOADS="z:5"
#   ENGINES="..."           Space-separated subset of engines to run
#   WORKLOADS="..."         Space-separated "dist:write_pct" pairs (e.g. "z:0 z:5")
#   COOL=<secs>             Cooldown sleep between runs (default: 4)
#   PRELOAD=<ops>           Preload op count (default: 5000000; --quick uses 500000)
set -u
cd "$(dirname "$0")"; W=$PWD/work

QUICK=0
if [ "${1:-}" = "--quick" ]; then
  QUICK=1
  shift
fi

V=${1:?usage: race.sh [--quick] <8|64> [rounds] [seconds]}
if [ "$QUICK" = 1 ]; then
  R=${2:-1}
  N=${3:-1}
  COOL=${COOL:-0}
  PRELOAD=${PRELOAD:-500000}
  ENGINES_OVERRIDE=${ENGINES:-"kiban-memory kiban-5ms"}
  WORKLOADS_OVERRIDE=${WORKLOADS:-"z:5"}
else
  R=${2:-5}
  N=${3:-3}
  COOL=${COOL:-4}
  PRELOAD=${PRELOAD:-5000000}
  ENGINES_OVERRIDE=${ENGINES:-}
  WORKLOADS_OVERRIDE=${WORKLOADS:-"z:0 z:5 z:50 u:50"}
fi

D=$W/data
K=kiban/target/release
run() { # <engine> <z|u> <write %>
  mkdir -p "$D"; chattr +C "$D" 2>/dev/null
  local t="$PRELOAD 16 2097152"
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
    hotrace-tsavorite dotnet /b/Trace.benchmark.dll "$PRELOAD" 16 2097152 "/t/$1.bin" "$2" 1 "$N" "$3" /d
}
for r in $(seq "$R"); do for spec in $WORKLOADS_OVERRIDE; do
  w="${spec/:/ }"
  if [ -n "$ENGINES_OVERRIDE" ]; then
    read -r -a E <<< "$ENGINES_OVERRIDE"
  else
    E=(kiban-memory faster-memory tsavorite-memory kiban-5ms tsavorite-1s faster-1s)
    [ "$w" = "z 0" ] && E=(kiban-memory faster-memory tsavorite-memory kiban-5ms)
  fi
  for i in "${!E[@]}"; do
    e=${E[$(((i + r) % ${#E[@]}))]}
    [ "$COOL" != "0" ] && sleep "$COOL" # a hot CPU is a slow one
    echo "$V B | $w% writes | $e | $(run "$e" $w | grep -E '^ops|^read|^write|^end|rror|panick' | tr '\n' ' ')"
  done
done; done
