#!/usr/bin/env bash
# Stop the app started by start.sh.
cd "$(dirname "$0")/.."
if [ -f app.pid ] && kill "$(cat app.pid)" 2>/dev/null; then
  echo "Stopped."
else
  echo "App was not running."
fi
rm -f app.pid
