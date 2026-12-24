#!/bin/bash
. /opt/cut/h/lib.sh
echo "=== VERDICT $LEG"
cat "$OUT/results"
echo "=== END VERDICT $LEG"
! grep -q '^FAIL' "$OUT/results"
