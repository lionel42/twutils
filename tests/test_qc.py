"""Run check: filament emission, signal, duration, unreadable files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import QC_BUFS as N_BUFS
from conftest import QC_DT as DT
from conftest import QC_WRITES as N_WRITES
from conftest import write_run

import twutils
from twutils.cli import main
from twutils.qc import QCConfig, check


def lowered_target(rt):
    """As the acquisition does: 0.05 mA between 10 and 200 s and 380 and 900 s, 0.5 mA otherwise."""
    return np.where(((rt > 10) & (rt < 200)) | ((rt > 380) & (rt < 900)), 0.05, 0.5)


def test_ok(tmp_path):
    qc = check(write_run(tmp_path / "241007.0423.air.1.h5", unwritten=7))
    assert qc.ok and qc.status == "ok"
    assert qc.n_scans == N_WRITES * N_BUFS - 7  # unwritten buffers left out
    assert qc.emission_ratio == pytest.approx(1.0)
    assert qc.name == "241007.0423.air.1"
    assert "ok" in str(qc)


def test_status_enum(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", emission=lambda rt: np.zeros_like(rt)))
    assert qc.status is twutils.RunStatus.FILAMENT_OFF and qc.status == "filament_off"
    assert qc.to_dict()["status"] == "filament_off" and type(qc.to_dict()["status"]) is str
    assert twutils.qc.STATUSES[0] == "unreadable" and twutils.qc.STATUSES[-1] == "ok"


def test_lowered_target_is_ok(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", target=lowered_target))
    assert qc.ok
    assert qc.fraction_no_emission == 0


def test_filament_off(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", emission=lambda rt: np.zeros_like(rt), sum_max=53))
    assert qc.status == "filament_off" and not qc.ok
    assert qc.emission_ratio == 0


def test_times_from_attributes(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", unwritten=7, attrs=True))
    assert qc.ok and qc.n_scans == (N_WRITES - 1) * N_BUFS  # the incomplete last write left out
    assert qc.duration == pytest.approx(((N_WRITES - 1) * N_BUFS - 1) * DT)


def test_emission_switched_off(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", target=lambda rt: np.zeros_like(rt), sum_max=53))
    assert qc.status == "switched_off" and not qc.ok
    assert "target 0" in qc.message


def test_switched_off_during_run(tmp_path):
    # as 240522.1607.std.7: the acquisition sets the target to 0, not a failure of the filament
    qc = check(write_run(tmp_path / "a.h5", target=lambda rt: np.where(rt < 600, 0.5, 0.0)))
    assert qc.status == "switched_off" and qc.rt_failure == pytest.approx(600)


def test_monitor_lag_after_step_is_ok(tmp_path):
    # the monitor follows a step of the target 0.05 -> 0.5 mA in ~1 s (5 scans at 6 Hz)
    def emission(rt):
        return np.where((rt >= 200) & (rt < 201), 0.05, lowered_target(rt))

    assert check(write_run(tmp_path / "a.h5", target=lowered_target, emission=emission)).ok
    assert check(write_run(tmp_path / "b.h5", target=lowered_target, emission=emission),
                 QCConfig(min_gap=0)).status == "filament_unstable"


def test_filament_failed(tmp_path):
    # broken during a lowered-target period, as 261031.1617.tank.9
    path = write_run(tmp_path / "a.h5", target=lowered_target, unwritten=5,
                     emission=lambda rt: np.where(rt < 196.5, lowered_target(rt), 0.0))
    qc = check(path)
    assert qc.status == "filament_failed"
    assert qc.rt_failure == pytest.approx(197.0)
    assert "197.0" in qc.message


def test_failed_then_switched_off_is_failed(tmp_path):
    # the emission is lost at 400 s, the sequence sets the target to 0 at 800 s: still a failure
    qc = check(write_run(tmp_path / "a.h5", target=lambda rt: np.where(rt < 800, 0.5, 0.0),
                         emission=lambda rt: np.where(rt < 400, 0.5, 0.0)))
    assert qc.status == "filament_failed" and qc.rt_failure == pytest.approx(400)


def test_failure_in_the_last_seconds(tmp_path):
    # shorter than min_gap and after the last sampled scan, but until the end of the run: not a lag
    qc = check(write_run(tmp_path / "a.h5", emission=lambda rt: np.where(rt < 997, 0.5, 0.0), attrs=True))
    assert qc.status == "filament_failed" and qc.rt_failure == pytest.approx(997)


def test_short_target_zero_gives_finite_ratio(tmp_path):
    def target(rt):
        return np.where((rt >= 500) & (rt < 502), 0.0, 0.5)

    qc = check(write_run(tmp_path / "a.h5", target=target, emission=target))
    assert qc.ok and np.isfinite(qc.emission_ratio) and qc.emission_ratio == pytest.approx(1.0)


def test_filament_unstable(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", emission=lambda rt: np.where((rt > 300) & (rt < 350), 0.0, 0.5)))
    assert qc.status == "filament_unstable"
    # rt 301-349 s, sampled at the first scan of each write (every 10 s here)
    assert qc.fraction_no_emission == pytest.approx(0.045, abs=0.01)


def test_switched_on_after_start_is_ok(tmp_path):
    # as 240425.1141.tank.3: target 0 during the first ~30 s of the acquisition
    def target(rt):
        return np.where(rt < 32, 0.0, 0.5)

    assert check(write_run(tmp_path / "a.h5", target=target, emission=target)).ok
    # then warm-up: target 0.05 mA from 12 s, emission reached at 32 s
    target2 = lambda rt: np.where(rt < 12, 0.0, 0.05)  # noqa: E731
    emission2 = lambda rt: np.where(rt < 32, 0.0, 0.05)  # noqa: E731
    assert check(write_run(tmp_path / "b.h5", target=target2, emission=emission2)).ok
    late = lambda rt: np.where(rt < 120, 0.0, 0.05)  # noqa: E731
    assert check(write_run(tmp_path / "c.h5", target=target2, emission=late)).status == "filament_unstable"


def test_no_signal(tmp_path):
    assert check(write_run(tmp_path / "a.h5", sum_max=50)).status == "no_signal"


def test_short(tmp_path):
    qc = check(write_run(tmp_path / "a.h5", n_writes=4))
    assert qc.status == "short"
    assert check(write_run(tmp_path / "b.h5", n_writes=4), QCConfig(min_duration=10)).ok


def cf3_trace(height, spike=0.0):
    """CF3 of PeakData: baseline 0.03 with noise, a peak of ``height`` at 700 s (5 s wide), a spike of
    one scan at 800 s."""
    def cf3(rt):
        noise = np.random.default_rng(0).normal(0, 0.005, len(rt))
        return 0.03 + noise + height * np.exp(-0.5 * ((rt - 700) / 5) ** 2) + np.where(rt == 800, spike, 0)

    return cf3


AFTER_AIR = QCConfig(sample_rt_start=500)  # the runs of write_run last 1000 s


def test_compounds_eluted_is_ok(tmp_path):
    qc = check(write_run(tmp_path / "241007.0423.air.1.h5", cf3=cf3_trace(10)), AFTER_AIR)
    assert qc.ok and qc.sample_height == pytest.approx(10, rel=0.05)
    assert "compound peaks" in str(qc)


def test_low_signal(tmp_path):
    # as 261204.0229.air.1: trap 2 not heated, only the baseline of CF3 after the air part
    qc = check(write_run(tmp_path / "241007.0423.air.1.h5", cf3=cf3_trace(0.005, spike=5)), AFTER_AIR)
    assert qc.status == "low_signal" and not qc.ok
    assert qc.sample_height < 0.05  # the spike of one scan is not a peak
    assert "CF3 peaks at most" in qc.message and "after 500 s" in qc.message and "normal ~10" in qc.message
    # the peaks before sample_rt_start (air part) do not count
    early = check(write_run(tmp_path / "241007.0423.std.1.h5", cf3=cf3_trace(10)), QCConfig(sample_rt_start=800))
    assert early.status == "low_signal"


def test_low_signal_not_checked(tmp_path, caplog):
    low = cf3_trace(0.005)
    # a blank has no compounds
    blank = check(write_run(tmp_path / "241007.0423.blank.0.h5", cf3=low), AFTER_AIR)
    assert blank.ok and blank.sample_height is None
    # without PeakData or without CF3 in TofDaq's peak table: not checked, with a warning
    assert check(write_run(tmp_path / "a.h5"), AFTER_AIR).ok
    caplog.clear()
    other = check(write_run(tmp_path / "b.h5", cf3=low, peak_labels=("N2", "nominal")), AFTER_AIR)
    assert other.ok and other.sample_height is None
    assert "no CF3 in PeakData" in caplog.text
    # a run whose filament failed: its status, not low_signal
    failed = check(write_run(tmp_path / "c.h5", cf3=low, emission=lambda rt: np.where(rt < 600, 0.5, 0.0)),
                   AFTER_AIR)
    assert failed.status == "filament_failed" and failed.sample_height is None


def test_without_tps2(tmp_path):
    assert check(write_run(tmp_path / "a.h5", tps2=False)).ok
    assert check(write_run(tmp_path / "b.h5", tps2=False, sum_max=50)).status == "no_signal"


def test_unreadable(tmp_path):
    bad = tmp_path / "a.h5"
    bad.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 88)  # truncated
    assert check(bad).status == "unreadable"
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["x"] = 1
    assert check(tmp_path / "b.h5").status == "unreadable"


def test_cli(tmp_path, capsys):
    ok = write_run(tmp_path / "ok.h5")
    off = write_run(tmp_path / "off.h5", emission=lambda rt: np.zeros_like(rt))
    assert main(["check", str(ok)]) == 0
    csv = tmp_path / "qc.csv"
    assert main(["check", str(tmp_path / "*.h5"), "--not-ok", "--csv", str(csv)]) == 1
    out = capsys.readouterr().out
    assert "filament_off" in out and "ok.h5" not in out.split("\n")[-2]
    import pandas as pd

    table = pd.read_csv(csv, index_col="name")
    assert table.loc["off", "status"] == "filament_off" and table.loc["ok", "status"] == "ok"
    assert off.is_file()


REAL = Path("/media/Shuttle/TOF-Data/2026")


@pytest.mark.real_data
@pytest.mark.skipif(not (REAL / "261031.1447.std.3.h5").is_file(), reason="needs /media/Shuttle")
def test_real_broken_filament():
    """The filament broke on 2026-10-31 at 196.6 s of 261031.1617.tank.9."""
    assert twutils.check(REAL / "261031.1447.std.3.h5").ok
    failed = twutils.check(REAL / "261031.1617.tank.9.h5")
    assert failed.status == "filament_failed" and failed.rt_failure == pytest.approx(196.6, abs=0.2)
    assert twutils.check(REAL / "261031.1747.std.3.h5").status == "filament_off"


@pytest.mark.real_data
@pytest.mark.skipif(not (REAL / "261204.0229.air.1.h5").is_file(), reason="needs /media/Shuttle")
def test_real_trap_not_heated():
    """Trap 2 was not heated from 2026-12-04 02:29: nothing eluted (as on 06-24, 07-26)."""
    assert twutils.check(REAL / "261204.0059.air.1.h5").ok
    for name in ("261204.0229.air.1", "260624.1606.air.1", "260726.1441.air.1"):
        assert twutils.check(REAL / f"{name}.h5").status == "low_signal", name
