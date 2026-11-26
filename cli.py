"""
Command line: triage one .eml file or every .eml in a folder.

  python cli.py data/samples
  python cli.py path/to/email.eml
"""
from __future__ import annotations

import sys
from pathlib import Path

from app.emails import from_eml_file
from app.outputs import FileLocked
from app.pipeline import Triage, paths
from app.providers import ProviderError


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not argv:
        print(__doc__)
        return 1
    target = Path(argv[0])
    files = sorted(target.glob("*.eml")) if target.is_dir() else [target]
    try:
        t = Triage()
    except ProviderError as e:
        print(f"Error: {e}")
        return 1

    print(f"\nAI provider: {t.provider.name} · {len(files)} email(s)\n")
    for f in files:
        try:
            r = t.process(from_eml_file(f))
        except (ProviderError, FileLocked) as e:
            print(f"  !  {f.name}: {e}")
            continue
        if r.get("duplicate"):
            print(f"  =  {f.name}: already triaged as {r['ticket_id']}")
            continue
        flag = "  REVIEW" if r["needs_review"] else ""
        print(f"  {r['ticket_id']}  P{r['priority']}  {r['team']:<24} {r['warranty_status']:<17} {f.name}{flag}")
        if r["missing_required"]:
            print(f"      missing: {', '.join(r['missing_required'])}")
        for reason in r["review_reasons"]:
            print(f"      review: {reason}")
    p = paths(t.cfg)
    print(f"\nLog: {p.log}\nReplies: {p.replies}\nTickets: {p.tickets}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
