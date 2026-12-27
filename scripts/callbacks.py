"""List the call-back requests the agent has promised (D-043).

Usage:  uv run python scripts/callbacks.py [path/to/bookings.db]

For the clinic team: each row is a caller who was told "the clinic team
will call you back". Names are shown here on purpose (this is the team's
list); the server's logs never contain them. Reads only: it changes
nothing. The default file is BOOKINGS_PATH, or data/bookings.db.
"""

import os
import pathlib
import sys

from clinic_voice.appointments import Appointments, Callback

ROOT = pathlib.Path(__file__).resolve().parents[1]


def describe(cb: Callback) -> str:
    when = f"{cb.day:%a %d %b}" if cb.day else "-"
    if cb.at:
        when += f" {cb.at:%H:%M}"
    name = cb.name or "(no name given)"
    if cb.name and cb.spelled != "yes":
        name += " (not spelled)"
    return f"{cb.created:%Y-%m-%d %H:%M}  {cb.reason:<6}  {name:<34}  appointment: {when}"


def main() -> None:
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                        os.environ.get("BOOKINGS_PATH", ROOT / "data/bookings.db"))
    if not path.exists():
        sys.exit(f"no bookings file at {path}")
    store = Appointments(path)
    try:
        rows = store.callbacks()
    finally:
        store.close()
    if not rows:
        print("no call-backs")
        return
    for cb in rows:
        print(describe(cb))
    print(f"{len(rows)} call-back(s)")


if __name__ == "__main__":
    main()
