import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import referent_report as R  # noqa: E402
from pair_report import paired_diff  # noqa: E402

T = "PickPlaceCounterToCabinet"


def row(seed, d, ok=0, scored=1, done=0, ref="distr_counter", close="10"):
    return dict(task=T, seed=seed, success=ok, referent_scored=scored, referent_done_at_reset=done, referent=ref,
                min_dist_cmd_cm=d, success_on_target=0, first_close_step=close, went_to="referent" if d == 3.0 else "neither")


def test_valid_rows_and_counts(tmp_path, capsys):
    for note, near in (("a", 3.0), ("b", 30.0)):
        d = tmp_path / "parts" / f"{note}_{T}"
        d.mkdir(parents=True)
        rows = [row(s, near, ok=int(note == "a")) for s in range(6)]
        rows += [row(6, 1, done=1), row(7, 1, scored=0), row(8, 1, ref="distr_sink"), row(9, "", close="")]
        with open(d / "shard0.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sys.argv = ["x", "--a", "a", "--b", "b", "--tasks", T, "--results", str(tmp_path)]
    R.main()
    o = capsys.readouterr().out
    assert "a (10 rows, 7 valid): near 6/7" in o and "success 6/7" in o and "no_close 1/7" in o and "b (10 rows, 7 valid): near 0/7" in o
    assert "paired near: 7 seeds, A 6 vs B 0, A-only 6, B-only 0, exact McNemar p = 0.03125, A - B +85.7 points" in o
    assert "went_to referent 6, target 0, neither 1" in o and "went_to referent 0, target 0, neither 7" in o


def test_paired_diff():
    d, lo, hi = paired_diff(10, 20, 100)
    assert d == -10 and lo < -10 < hi and round(lo, 1) == -20.3 and round(hi, 1) == 0.7
    assert paired_diff(0, 0, 50)[0] == 0
