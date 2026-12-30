#!/bin/bash
# Runs window tests one after another: tests/run_gui.sh gui_flow gui_joints. Waits up to 60 s while another python test runs; prints exit codes.
cd "$(dirname "$0")/.."
export MOTION_SETTINGS=_shots/no_defaults.json      # the own defaults of the user must not change the tests
export MOTION_LIBRARY=_shots/library
export MOTION_SEGMENTS=_shots/no_segments.txt
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'tests[\\\\/]|pytest|gui_' }).Count" | tr -d '\r'; }
for g in "$@"; do
  n=0; while [ "$(busy)" != "0" ]; do n=$((n + 1)); [ $n -ge 12 ] && { echo "$g NOT RUN: another test is running"; continue 2; }; sleep 5; done
  # started from PowerShell, because bash shows every native crash as 127; exit codes above 255 are the Windows status in hex
  c=$(powershell -NoProfile -Command "\$p = Start-Process .venv/Scripts/python.exe -ArgumentList '-u','tests/$g.py' -PassThru -NoNewWindow -RedirectStandardOutput '_shots/$g.txt' -RedirectStandardError '_shots/$g.err'; \$null = \$p.Handle; if (-not \$p.WaitForExit(100000)) { \$p.Kill(); 'timeout' } elseif (\$p.ExitCode -ge 0 -and \$p.ExitCode -lt 256) { \$p.ExitCode } else { '0x{0:X8}' -f \$p.ExitCode }" | tr -d '\r')
  cat "_shots/$g.err" >> "_shots/$g.txt"
  [ "$c" != "0" ] && cp "_shots/$g.txt" "_shots/$g.failed.$(date +%H%M%S).txt"
  echo "$g exit $c: $(grep -c ^PASS "_shots/$g.txt") passed; $(tail -1 "_shots/$g.txt")"; grep ^FAIL "_shots/$g.txt"; echo "$(date '+%F %T')  $g exit $c" >> motion.log
done
