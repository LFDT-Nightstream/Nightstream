#!/bin/bash
set -euo pipefail
"$(dirname "$0")/bridge.sh" | python3 -c '
import sys
b = bytearray(sys.stdin.buffer.read())
if len(b) != 12504:
    raise SystemExit(1)
b[-1] ^= 1
sys.stdout.buffer.write(b)
'
