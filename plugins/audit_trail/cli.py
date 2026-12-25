"""``hermes audit``: verify, list, show and prune the audit trail.

Flags and output match the fork's ``hermes audit`` so existing scripts keep working. A bare
``hermes audit`` runs ``verify``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import trail


def setup_parser(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="audit_command", metavar="<subcommand>")

    _add_path(subs.add_parser("verify", help="Verify the cryptographic integrity of the audit trail hash chain"))

    show = subs.add_parser("show", help="Reconstruct action -> artifact -> validation DAG for a session")
    show.add_argument("session_id", help="Session ID to inspect")
    show.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted text")
    _add_path(show)

    listing = subs.add_parser("list", help="List recent audit trail events")
    listing.add_argument("--session-id", default=None, help="Filter by session ID")
    listing.add_argument("--event-type", default=None, choices=trail.EVENT_TYPES, help="Filter by event type")
    listing.add_argument("--limit", type=int, default=50, help="Maximum events to return (default: 50)")
    listing.add_argument("--json", action="store_true", help="Output raw JSON")

    prune = subs.add_parser("prune", help="Prune entries older than retention window and re-anchor hash chain")
    prune.add_argument("--days", type=int, default=None, help="Override retention window in days")
    _add_path(prune)


def _add_path(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--path", default=None, help="Custom path to audit trail JSONL file")


def run(args: argparse.Namespace) -> None:
    command = getattr(args, "audit_command", None) or "verify"
    _HANDLERS[command](args)


def _path(args: argparse.Namespace) -> Optional[Path]:
    raw = getattr(args, "path", None)
    return Path(raw) if raw else None


def _fmt_ts(ts: Any) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts or 0))


def _verify(args: argparse.Namespace) -> None:
    valid, count = trail.verify(_path(args))
    if valid:
        print(f"✓ Audit trail valid: hash chain intact ({count} events verified).")
        return
    print(f"✗ Audit trail integrity verification FAILED at entry {count}!", file=sys.stderr)
    sys.exit(1)


def _list(args: argparse.Namespace) -> None:
    events = trail.query_trail(session_id=args.session_id, event_type=args.event_type, limit=args.limit,
                               path=_path(args))
    if args.json:
        print(json.dumps([e["payload"] for e in events], indent=2, ensure_ascii=False))
        return
    print(f"Found {len(events)} audit event(s):")
    for event in events:
        p = event["payload"]
        etype = p.get("event_type", "action")
        sid = str(p.get("session_id", ""))[:12]
        tool = p.get("tool_name") or p.get("status", "")
        print(f"{_fmt_ts(p.get('ts'))} | {etype:<11} | {sid} | {tool}")


def _show(args: argparse.Namespace) -> None:
    recon = trail.reconstruct_run(args.session_id, path=_path(args))
    if args.json:
        print(json.dumps(recon, indent=2, ensure_ascii=False))
        return
    _print_show(args.session_id, recon)


def _print_show(session_id: str, recon: dict[str, Any]) -> None:
    summary = recon["summary"]
    chain_icon = "✓" if recon["valid_chain"] else "✗"
    print(f"═══ Audit Trail for Session: {session_id} ═══")
    print(f"Global Hash-Chain Integrity: {chain_icon} ({recon['event_count']} events in session)")
    print(
        f"Summary: {summary['actions_count']} actions, "
        f"{summary['artifacts_count']} artifacts, "
        f"{summary['validations_count']} validations, "
        f"{summary['delegations_count']} delegations "
        f"(success rate: {summary['success_rate'] * 100:.1f}%)"
    )
    print()
    _print_list("📦 Artifacts:", recon["artifacts"])
    _print_list("🧪 Validations:", recon["validations"])
    _print_delegations(recon["delegations"])
    _print_actions(recon["actions"])


def _print_list(title: str, items: list[str]) -> None:
    if not items:
        return
    print(title)
    for item in items:
        print(f"  • {item}")
    print()


def _print_delegations(delegations: list[dict[str, Any]]) -> None:
    if not delegations:
        return
    print("🔀 Subagent Delegations:")
    for d in delegations:
        meta = d.get("metadata", {})
        goal = meta.get("goal") or d.get("inputs_digest") or ""
        print(f"  [{d.get('status', 'unknown')}] {d.get('task_id', 'subagent')}: {str(goal)[:80]}")
    print()


def _print_actions(actions: list[dict[str, Any]]) -> None:
    if not actions:
        return
    print("⚡ Actions:")
    for act in actions[:30]:
        print(f"  {_fmt_ts(act.get('ts'))} [{act.get('status', 'ok')}] {act.get('tool_name', 'unknown')}")
    if len(actions) > 30:
        print(f"  ... and {len(actions) - 30} more actions")


def _prune(args: argparse.Namespace) -> None:
    removed = trail.prune(days=args.days, path=_path(args))
    print(f"✓ Pruned {removed} expired audit trail event(s). Hash chain re-anchored.")


_HANDLERS = {"verify": _verify, "list": _list, "show": _show, "prune": _prune}
