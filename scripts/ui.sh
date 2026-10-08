#!/usr/bin/env bash
# Start / stop the BhashaMeet demo UI and print the links to open it.
#
#   ./scripts/ui.sh            start (or report it is already running) and print links
#   ./scripts/ui.sh stop       stop it
#   ./scripts/ui.sh status     show whether it is running
#   ./scripts/ui.sh restart    stop, then start
#
# Settings: BHASHAMEET_DATA (required; can live in a gitignored .env file at the repo root)
#           PORT (default 8765)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && . ./.env && set +a
PORT="${PORT:-8765}"

if [ -z "${BHASHAMEET_DATA:-}" ]; then
  echo "BHASHAMEET_DATA is not set. Add it to $ROOT/.env, e.g.:" >&2
  echo "  echo 'BHASHAMEET_DATA=/path/to/data' > $ROOT/.env" >&2
  exit 1
fi
export BHASHAMEET_DATA PATH="$HOME/.local/bin:$PATH"
STATE="$BHASHAMEET_DATA/cache"
PIDFILE="$STATE/ui.pid"
LOG="$STATE/ui.log"
mkdir -p "$STATE"

running_pid() {  # pid if our server is alive and listening on PORT, else empty
  local pid
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "$pid"; fi
}

port_owner() {  # pid of whatever listens on PORT (empty if free)
  ss -ltnp 2>/dev/null | awk -v p=":$PORT" '$4 ~ p"$"' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true
}

links() {
  local ip host
  ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  host="$(hostname -f 2>/dev/null || hostname)"
  cat <<EOF

  BhashaMeet is running (pid $(running_pid), port $PORT)

  On this server:        http://localhost:$PORT
  Same network / VPN:    http://$ip:$PORT
  From your laptop:      VS Code → Ports tab → Forward a Port → $PORT → open http://localhost:$PORT
                         or run on your laptop:  ssh -N -L $PORT:localhost:$PORT $USER@$host
                         then open http://localhost:$PORT

  Logs: $LOG     Stop: ./scripts/ui.sh stop
EOF
}

start() {
  if [ -n "$(running_pid)" ]; then links; return; fi
  local owner
  owner="$(port_owner)"
  if [ -n "$owner" ]; then
    echo "Port $PORT is already used by another process (pid $owner). Try: PORT=8766 ./scripts/ui.sh" >&2
    exit 1
  fi
  echo "Starting BhashaMeet UI on port $PORT ..."
  setsid nohup uv run --no-sync bhashameet serve --port "$PORT" >"$LOG" 2>&1 </dev/null &
  for _ in $(seq 1 60); do
    if curl -sf -o /dev/null "http://localhost:$PORT/api/meetings"; then
      port_owner >"$PIDFILE"
      links
      return
    fi
    sleep 1
  done
  echo "The server did not come up within 60 s. Last log lines:" >&2
  tail -n 20 "$LOG" >&2
  exit 1
}

stop() {
  local pid
  pid="$(running_pid)"
  if [ -z "$pid" ]; then echo "Not running."; rm -f "$PIDFILE"; return; fi
  kill "$pid"
  for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
  rm -f "$PIDFILE"
  echo "Stopped (pid $pid)."
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) if [ -n "$(running_pid)" ]; then links; else echo "Not running."; fi ;;
  *) echo "usage: $0 [start|stop|status|restart]" >&2; exit 2 ;;
esac
