#!/bin/bash
# Runs window tests one after another: tests/run_gui.sh gui_flow gui_joints. Waits up to 60 s while another python test runs; prints exit codes.
cd "$(dirname "$0")/.."
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'tests[\\\\/]|pytest|gui_' }).Count" | tr -d '\r'; }
for g in "$@"; do
  n=0; while [ "$(busy)" != "0" ]; do n=$((n + 1)); [ $n -ge 12 ] && { echo "$g NOT RUN: another test is running"; continue 2; }; sleep 5; done
  timeout 100 .venv/Scripts/python -u "tests/$g.py" > "_shots/$g.txt" 2>&1; c=$?
  [ $c -ne 0 ] && cp "_shots/$g.txt" "_shots/$g.failed.$(date +%H%M%S).txt"
  echo "$g exit $c: $(grep -c ^PASS "_shots/$g.txt") passed; $(tail -1 "_shots/$g.txt")"; grep ^FAIL "_shots/$g.txt"; echo "$(date '+%F %T')  $g exit $c" >> motion.log
done
