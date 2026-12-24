"""usage: cron.py list JOBS_JSON | cron.py diff BEFORE AFTER"""

import collections
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("jobs", []) if isinstance(data, dict) else data


def view(job):
    return (f"enabled={job.get('enabled') is not False} paused={job.get('state') == 'paused'} "
            f"reason={job.get('paused_reason') or '-'}")


if sys.argv[1] == "list":
    for job in sorted(load(sys.argv[2]), key=lambda j: str(j.get("name"))):
        print(job.get("name"), view(job), "schedule=" + str(job.get("schedule_display")))
    sys.exit(0)

before_rows, after_rows = load(sys.argv[2]), load(sys.argv[3])
# The two changes the layer makes on purpose; anything else is a failure.
cutover = sys.argv[1] == "diff-cutover"
before = {j.get("name"): j for j in before_rows}
after = {j.get("name"): j for j in after_rows}
missing = sorted(set(before) - set(after))
changed = [f"{name}: {view(before[name])} => {view(after[name])}"
           for name in sorted(set(before) & set(after)) if view(before[name]) != view(after[name])]
for name in sorted(set(before) & set(after)):
    if before[name].get("schedule") != after[name].get("schedule"):
        print(f"note: schedule of {name}: {before[name].get('schedule_display')} => {after[name].get('schedule_display')}")
intended = []
if cutover:
    sync = after.get("evolution-upstream-sync")
    if sync and sync.get("paused_reason") == "evolution: the upstream-sync stage no longer exists":
        intended = [c for c in changed if c.startswith("evolution-upstream-sync:")]
        changed = [c for c in changed if c not in intended]
print("intended:", intended)
duplicates = [n for n, c in collections.Counter(j.get("name") for j in after_rows).items() if c > 1]
print(f"counts: before={len(before_rows)} after={len(after_rows)}")
print("added:", [f"{n} ({view(after[n])})" for n in sorted(set(after) - set(before))])
print("missing:", missing)
print("changed:", changed)
print("duplicates:", duplicates)
sys.exit(1 if missing or changed or duplicates else 0)
