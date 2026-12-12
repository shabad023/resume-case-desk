#!/bin/bash
# Double-click to open the Shortlist page on http://localhost:8000 (close this window to stop it).
cd "$(dirname "$0")"
PORT=8000
while lsof -i :$PORT >/dev/null 2>&1; do PORT=$((PORT+1)); done
echo "Serving the Shortlist page at http://localhost:$PORT  (close this window to stop)"
(sleep 1; open "http://localhost:$PORT") &
python3 -m http.server $PORT
