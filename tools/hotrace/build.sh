#!/bin/bash
# Fetches FASTER and Tsavorite at the commits that were measured and builds everything in work/.
# needs: cargo, g++, liburing, libaio, libuuid, tbb, python3 with numpy, git, docker
set -euo pipefail
cd "$(dirname "$0")"; H=$PWD; W=$H/work; mkdir -p "$W/traces" "$W/nuget"
fetch() { # <dir> <url> <commit> [sparse paths]
  [ -d "$W/$1" ] && return
  git clone -q --filter=blob:none --no-checkout "$2" "$W/$1"
  [ $# -gt 3 ] && git -C "$W/$1" sparse-checkout set "${@:4}"
  git -C "$W/$1" checkout -q "$3"
}
fetch faster https://github.com/microsoft/FASTER 332ea7da532a688acf648ee60c4f63a1caeaf1f7 cc
fetch garnet https://github.com/microsoft/garnet 178f0aa14258dd3f76ddd9ef5b6e42afd237de37 libs/storage/Tsavorite/cs libs/diagnostics

[ -f "$W/traces/z.bin" ] || python3 traces.py "$W/traces"
cargo build --release --manifest-path kiban/Cargo.toml
C=$W/faster/cc/src
for v in 8 64; do
  g++ -std=c++17 -O3 -march=native -DFASTER_URING -DNDEBUG -DVALUE=$v -I"$C" ${CXXFLAGS:-} -o "$W/faster$v" faster/race.cc \
    "$C"/core/*.cc "$C"/environment/file_linux.cc ${LDFLAGS:-} -laio -luring -luuid -ltbb -lpthread -lstdc++fs
done
B=libs/storage/Tsavorite/cs/benchmark/Trace.benchmark
mkdir -p "$W/garnet/$B"; cp tsavorite/Program.cs tsavorite/Trace.benchmark.csproj "$W/garnet/$B/"
docker build -q -t hotrace-tsavorite tsavorite
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e DOTNET_CLI_TELEMETRY_OPTOUT=1 -e NUGET_PACKAGES=/w/nuget \
  -v "$W:/w" -w "/w/garnet/$B" hotrace-tsavorite dotnet build -c Release -f net10.0 -v quiet
