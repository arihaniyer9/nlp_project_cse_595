"""Create labels, milestones, and issues on GitHub from tasks_data.py using the `gh` CLI.

Usage (run from the repo root, after `gh auth login`):
    python scripts/github/setup_github.py --list        # print the plan; makes no changes
    python scripts/github/setup_github.py --check       # check gh auth and collaborator access
    python scripts/github/setup_github.py --apply       # create labels, milestones, issues; update docs/TASKS.md

Idempotent: existing labels are updated, existing milestones and issues (matched by title) are reused.
After --apply, issue numbers are saved to scripts/github/issue_map.json and docs/TASKS.md is
re-rendered with links; commit both.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from render_tasks import render  # noqa: E402
from tasks_data import LABELS, MEMBERS, MILESTONES, REPO, TASKS, assignees, owner_label, owner_name  # noqa: E402

ISSUE_MAP = HERE / "issue_map.json"
MS_TITLE = {k: t for k, t, _ in MILESTONES}


def gh(*args: str, check: bool = True) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout.strip()


def issue_body(task: dict, numbers: dict[str, int] | None) -> str:
    lines = [task["desc"], "", f"**Owner:** {owner_name(task['owner'])}  ", f"**Dates:** {task['dates']} (due {task['due']})", "", "### Acceptance criteria"]
    lines += [f"- [ ] {a}" for a in task["acc"]]
    if task["deps"]:
        lines += ["", "### Dependencies"]
        for d in task["deps"]:
            ref = f"#{numbers[d]}" if numbers and d in numbers else f"task {d}"
            lines.append(f"Depends on {ref} ({d})")
    lines += ["", f"Task ID: {task['id']} (docs/TASKS.md)"]
    return "\n".join(lines)


def print_plan() -> None:
    print(f"Repository: {REPO}\n")
    print("Labels:", ", ".join(LABELS))
    print("\nMilestones:")
    for _, title, due in MILESTONES:
        print(f"  {title:45s} due {due}")
    print(f"\nIssues ({len(TASKS)}):")
    print(f"  {'ID':3s} {'Assignee(s)':45s} {'MS':3s} {'Due':10s} Title / labels / depends")
    for t in TASKS:
        who = ", ".join(assignees(t["owner"]))
        labels = owner_label(t["owner"]) + t["labels"]
        dep = f"  depends: {', '.join(t['deps'])}" if t["deps"] else ""
        print(f"  {t['id']:3s} {who:45s} {t['ms']:3s} {t['due']}  {t['title']}\n      labels: {', '.join(labels)}{dep}")
    counts: dict[str, int] = {}
    for t in TASKS:
        for a in assignees(t["owner"]):
            counts[a] = counts.get(a, 0) + 1
    print("\nIssues per member (shared issues count for everyone):", counts)


def check() -> bool:
    gh("auth", "status")
    collabs = set(json.loads(gh("api", f"repos/{REPO}/collaborators", "--jq", "[.[].login]")))
    invited = set(json.loads(gh("api", f"repos/{REPO}/invitations", "--jq", "[.[].invitee.login]") or "[]"))
    ok = True
    for m in MEMBERS.values():
        status = "collaborator" if m["gh"] in collabs else ("invited (pending)" if m["gh"] in invited else "MISSING")
        print(f"  {m['gh']:20s} {status}")
        if status != "collaborator":
            ok = False
            if status == "MISSING":
                print(f"    invite with: gh api -X PUT repos/{REPO}/collaborators/{m['gh']}")
    if not ok:
        print("Issues cannot be assigned to users who have not accepted the invitation.")
    return ok


def apply(allow_missing: bool) -> None:
    if not check() and not allow_missing:
        sys.exit("Stopping: not every member is a collaborator. Re-run after they accept, or pass --allow-missing.")
    for name, (color, desc) in LABELS.items():
        gh("label", "create", name, "--color", color, "--description", desc, "--force", "--repo", REPO)
    print(f"labels: {len(LABELS)} ok")
    existing_ms = {m["title"]: m["number"] for m in json.loads(gh("api", f"repos/{REPO}/milestones?state=all&per_page=100") or "[]")}
    for _, title, due in MILESTONES:
        if title not in existing_ms:
            gh("api", "-X", "POST", f"repos/{REPO}/milestones", "-f", f"title={title}", "-f", f"due_on={due}T12:00:00Z")
    print(f"milestones: {len(MILESTONES)} ok")

    existing = {i["title"]: i["number"] for i in json.loads(gh("issue", "list", "--repo", REPO, "--state", "all", "--limit", "500", "--json", "number,title"))}
    numbers: dict[str, int] = json.loads(ISSUE_MAP.read_text()) if ISSUE_MAP.exists() else {}
    collabs = set(json.loads(gh("api", f"repos/{REPO}/collaborators", "--jq", "[.[].login]")))
    for t in TASKS:
        title = f"[{t['id']}] {t['title']}"
        if title in existing:
            numbers[t["id"]] = existing[title]
            continue
        args = ["issue", "create", "--repo", REPO, "--title", title, "--body", issue_body(t, numbers), "--milestone", MS_TITLE[t["ms"]]]
        for lab in owner_label(t["owner"]) + t["labels"]:
            args += ["--label", lab]
        for a in assignees(t["owner"]):
            if a in collabs:
                args += ["--assignee", a]
        url = gh(*args)
        numbers[t["id"]] = int(url.rstrip("/").split("/")[-1])
        print(f"  #{numbers[t['id']]:<3d} {title}")
    # Close tasks already completed before the issues existed.
    for t in TASKS:
        if t.get("done"):
            gh("issue", "close", str(numbers[t["id"]]), "--repo", REPO, "--reason", "completed",
               "--comment", "Completed before issue creation; see docs/TASKS.md and docs/RUNBOOK.md.", check=False)
    # Second pass: fill in dependency issue numbers.
    for t in TASKS:
        if t["deps"]:
            gh("issue", "edit", str(numbers[t["id"]]), "--repo", REPO, "--body", issue_body(t, numbers))
    ISSUE_MAP.write_text(json.dumps(numbers, indent=1) + "\n")
    render(numbers)
    print(f"issues: {len(numbers)} ok; wrote {ISSUE_MAP.name} and docs/TASKS.md (commit both)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="create issues even if some members are not collaborators yet (they stay unassigned)")
    args = ap.parse_args()
    if args.list:
        print_plan()
    elif args.check:
        sys.exit(0 if check() else 1)
    else:
        apply(args.allow_missing)


if __name__ == "__main__":
    main()
