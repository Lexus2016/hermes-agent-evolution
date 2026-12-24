#!/bin/bash
. /opt/cut/h/lib.sh
for f in gateway.log agent.log errors.log update.log; do [ -f "$HH/logs/$f" ] && cp "$HH/logs/$f" "$OUT/"; done
cp "$W/requests.jsonl" "$W/tool_results.jsonl" "$OUT/" 2>/dev/null
# Never upload secrets-bearing files.
rm -f "$OUT"/*.env
chmod -R a+rX "$W/out"
exit 0
