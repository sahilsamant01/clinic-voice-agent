"""D-043: the clinic team's call-back list."""
import sys
from datetime import date, datetime, time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import callbacks  # noqa: E402

from clinic_voice.appointments import TZ, Appointments  # noqa: E402

NOW = datetime(2026, 12, 29, 10, 5, tzinfo=TZ)


def test_rows_show_reason_name_and_appointment(tmp_path, capsys, monkeypatch):
    db = tmp_path / "bookings.db"
    store = Appointments(db)
    store.add_callback("cancel", "Sam Nguyen", date(2027, 1, 8), time(9, 0), "yes", NOW)
    store.add_callback("move", "Priyasha", None, None, None, NOW)
    store.add_callback("other", None, None, None, None, NOW)
    store.close()
    monkeypatch.setattr(sys, "argv", ["callbacks.py", str(db)])
    callbacks.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("2026-12-29 10:05  cancel  Sam Nguyen ") and out[0].endswith("appointment: Fri 08 Jan 09:00")
    assert "Priyasha (not spelled)" in out[1] and out[1].endswith("appointment: -")
    assert "(no name given)" in out[2]
    assert out[3] == "3 call-back(s)"


def test_an_empty_list_and_a_missing_file(tmp_path, capsys, monkeypatch):
    db = tmp_path / "bookings.db"
    Appointments(db).close()
    monkeypatch.setattr(sys, "argv", ["callbacks.py", str(db)])
    callbacks.main()
    assert capsys.readouterr().out == "no call-backs\n"
    monkeypatch.setattr(sys, "argv", ["callbacks.py", str(tmp_path / "none.db")])
    with pytest.raises(SystemExit):
        callbacks.main()
    assert not (tmp_path / "none.db").exists()        # reading never creates a file
