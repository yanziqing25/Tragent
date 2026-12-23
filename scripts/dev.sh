#!/usr/bin/env bash
# Runs the API, Celery worker, Celery beat, broker, and Vite on a Linux or macOS host until Ctrl+C.
# Uses the python and node on PATH, so activate the project's environment first. The
# infrastructure stays in Docker, started with: docker compose up -d --wait
# It keeps to what macOS ships: bash 3.2 and the BSD tools.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

export PYTHONUNBUFFERED=1

grace_seconds=20

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

python -c 'import celery, tragent, uvicorn' 2>/dev/null ||
  fail "$(command -v python || echo python) lacks Tragent's packages. Activate the project's environment first."
command -v node >/dev/null || fail "node is not on PATH."
[[ -x frontend/node_modules/.bin/vite ]] || fail "Vite is missing. Run npm ci in frontend."

# The services' own settings name the infrastructure, so .env decides where each one is checked.
python - <<'EOF'
import socket
import sys

from tragent.config import load_settings

settings = load_settings()
kafka_host, _, kafka_port = settings.kafka_bootstrap_servers.split(",")[0].rpartition(":")
for name, host, port in (
    ("postgres", settings.postgres_host, settings.postgres_port),
    ("redis", settings.redis_url.host, settings.redis_url.port),
    ("kafka", kafka_host, int(kafka_port)),
    ("seaweedfs", settings.s3_endpoint_url.host, settings.s3_endpoint_url.port),
):
    try:
        socket.create_connection((host, port), timeout=1).close()
    except OSError:
        sys.exit(f"{name} is not reachable at {host}:{port}. Run: docker compose up -d --wait")
EOF

# The PID and command line of each process whose PID is a line of the input.
describe() {
  local pids
  pids=$(paste -sd, -)
  if [[ -n $pids ]]; then
    ps -o pid=,args= -p "$pids"
  fi
}

# Vite proxies to 8000 and brokers return users to 5173, so neither port can move. The holder is
# named, as the API's reload child outlives a killed run under a command line nothing else here
# recognizes.
for port in 8000 5173; do
  if python -c "import socket; socket.create_connection(('localhost', $port), 1)" 2>/dev/null; then
    holders=$(lsof -nP -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null | describe || true)
    fail "Port $port is already in use."${holders:+$'\n'"$holders"}
  fi
done

# A second broker would fight over each Gateway's clientId, and a second beat would double the
# morning's deployments.
running=$(pgrep -f 'tragent\.api\.app:create_app|-A tragent\.worker|tragent\.trading\.broker' |
  describe || true)
if [[ -n $running ]]; then
  fail "Already running on the host:"$'\n'"$running"
fi
containers=$(docker ps --format '{{.Names}}' 2>/dev/null |
  grep -E '^tragent-(api|worker|beat|broker)-[0-9]+$' || true)
if [[ -n $containers ]]; then
  fail "Already running in Docker:"$'\n'"$containers"
fi

names=()
pids=()

# Keeps printing through shutdown, so each service's last lines still reach the terminal. The
# signals are ignored in a bash of its own, as bash 5 lets awk die of SIGINT after a process
# substitution's trap ''.
prefix() {
  exec "$BASH" -c 'trap "" INT TERM HUP; exec awk -v tag="$1" "{ print tag \$0; fflush() }"' _ \
    "$(printf '\033[%sm%-6s|\033[0m ' "$2" "$1")"
}

# Each service leads a session of its own, so its children can be stopped along with it. On Linux
# it is also killed if this script dies without stopping it, as Celery outlives a lost terminal;
# macOS has no such signal.
launcher='
import ctypes, os, sys
os.setsid()
if sys.platform == "linux":
    ctypes.CDLL(None).prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
os.execvp(sys.argv[1], sys.argv[1:])
'

start() {
  local name=$1 color=$2
  shift 2
  python -c "$launcher" "$@" > >(prefix "$name" "$color") 2>&1 </dev/null &
  pids+=("$!")
  names+=("$name")
}

groups_alive() {
  local pid
  for pid in "${pids[@]}"; do
    if kill -0 -- "-$pid" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

# The first signal asks each service to finish; a second one skips the wait.
stop() {
  local pid
  deadline=$((SECONDS + grace_seconds))
  trap 'deadline=0' INT TERM HUP
  for pid in "${pids[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  # bash 3.2 runs no trap during this one, but Ctrl+C and a closed terminal end the sleep too.
  while ((SECONDS < deadline)) && groups_alive; do
    sleep 0.2 || deadline=0
  done
  for pid in "${pids[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null || true
  done
  wait "${pids[@]}" 2>/dev/null || true
}

trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# A study's event stream stays open until the study ends, so a reload does not wait for it.
start api 36 python -m uvicorn tragent.api.app:create_app --factory --reload --reload-dir src \
  --timeout-graceful-shutdown 3
start worker 33 python -m celery -A tragent.worker worker --loglevel=info
start beat 35 python -m celery -A tragent.worker beat --loglevel=info
start broker 32 python -m tragent.trading.broker
# Vite runs without npm, which would exit on SIGTERM and leave Vite behind.
start web 34 frontend/node_modules/.bin/vite frontend --strictPort

# The services only work together, so losing one stops them all. bash 3.2 has no wait -n, so
# each is looked at twice a second.
while true; do
  sleep 0.5
  for i in "${!pids[@]}"; do
    if ! kill -0 "${pids[i]}" 2>/dev/null; then
      status=0
      wait "${pids[i]}" || status=$?
      printf '%s exited with status %d. Stopping the others.\n' "${names[i]}" "$status" >&2
      exit 1
    fi
  done
done
