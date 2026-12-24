#!/usr/bin/env bash
set -euo pipefail
umask 077
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
node="$base/node_modules/node-linux-x64/bin/node"
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
  echo '이 배포본은 Linux x86_64 전용입니다.' >&2
  exit 1
fi
if [[ ! -f "$node" ]]; then
  echo '동봉된 런타임이 없습니다. 소스만 받았다면 오프라인 배포 ZIP을 사용하세요.' >&2
  exit 1
fi
[[ -x "$node" ]] || chmod u+x "$node"
unset NODE_OPTIONS NODE_PATH NODE_COMPILE_CACHE
export NODE_DISABLE_COMPILE_CACHE=1
exec "$node" "$base/cli.mjs" "$@"
