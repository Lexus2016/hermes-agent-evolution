"""usage: probe.py OUT AUDIT_FILE AUDIT_LINES_BEFORE REQUESTS_BEFORE RESULTS_BEFORE  -> KEY=VALUE."""
import json
import os
import sys

out, audit = sys.argv[1], sys.argv[2]
a0, q0, r0 = map(int, sys.argv[3:6])


def rows(path, skip):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()[skip:]


reqs = [json.loads(x) for x in rows(f"{out}/requests.jsonl", q0)]
results = [json.loads(x) for x in rows(f"{out}/tool_results.jsonl", r0)]
offered = sorted({t for r in reqs for t in r["tools"]})
new_audit = rows(audit, a0)


def result(tool):
    return " ".join(r["content"] for r in results if str(r["id"]).startswith(f"call_{tool}_"))


print(f"OFFERED_COUNT={len(offered)}")
print(f"REPO_MAP_OFFERED={'yes' if 'repo_map' in offered else 'no'}")
print(f"TOOL_BRIDGE={','.join(t for t in offered if t in ('tool_search', 'tool_call', 'tool_describe')) or 'none'}")
print(f"READ_OK={'yes' if 'hmig_sample_function' in result('read_file') else 'no'}")
print(f"REPO_MAP_OK={'yes' if 'HmigSample' in result('repo_map') and 'mod.py' in result('repo_map') else 'no'}")
print(f"AUDIT_READ={'yes' if any('read_file' in x for x in new_audit) else 'no'}")
print(f"AUDIT_REPO_MAP={'yes' if any('repo_map' in x for x in new_audit) else 'no'}")
print(f"SEARCH_FINDS_REPO_MAP={'yes' if 'repo_map' in result('tool_search') else 'no'}")
print("REPO_MAP_RESULT=" + json.dumps(result("repo_map")[:300]))
