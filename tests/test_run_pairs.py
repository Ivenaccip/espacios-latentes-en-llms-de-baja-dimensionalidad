"""The multi-pair runner: ordering, disk housekeeping and the combined report (no model needed)."""

from pathlib import Path

import pytest

from latkeys import run_pairs as rp
from latkeys.data import load_pairs


def test_default_order_keeps_shared_models_together():
    pairs = load_pairs()
    assert set(rp.DEFAULT_ORDER) == set(pairs["pairs"]) - {"P0", "P5", "P6"}  # the Hito 3 pairs
    # A model's pairs are consecutive, so its weights can be deleted right after.
    for model in {m for p in rp.DEFAULT_ORDER for m in rp.models_of(p, pairs)}:
        where = [i for i, p in enumerate(rp.DEFAULT_ORDER) if model in rp.models_of(p, pairs)]
        assert where == list(range(where[0], where[-1] + 1)), model


def test_purge_model_removes_only_that_model(tmp_path, monkeypatch):
    import huggingface_hub.constants as hc

    monkeypatch.setattr(hc, "HF_HUB_CACHE", str(tmp_path))
    for name in ("models--org--big", "models--org--other"):
        (tmp_path / name / "blobs").mkdir(parents=True)
        (tmp_path / name / "blobs" / "w").write_bytes(b"x" * 2048)
    assert rp.purge_model("org/big") == pytest.approx(2048 / 2**30)
    assert not (tmp_path / "models--org--big").exists() and (tmp_path / "models--org--other").exists()
    assert rp.purge_model("org/missing") == 0.0


def test_purge_model_with_shared_blobs(tmp_path, monkeypatch):
    """Layout seen on the rented GPU: one `hub/blobs` for every repo, links in the repo folders."""
    import huggingface_hub.constants as hc

    monkeypatch.setattr(hc, "HF_HUB_CACHE", str(tmp_path))
    blobs = tmp_path / "blobs" / "ab"
    blobs.mkdir(parents=True)
    for name, size in (("big", 4096), ("other", 1024)):
        (blobs / name).write_bytes(b"x" * size)
        snap = tmp_path / f"models--org--{name}" / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "model.safetensors").symlink_to(blobs / name)
    (blobs / "download.incomplete").write_bytes(b"x" * 10)  # a download in progress is left alone
    assert rp.purge_model("org/big") == pytest.approx(4096 / 2**30)
    assert not (blobs / "big").exists() and not (tmp_path / "models--org--big").exists()
    assert (blobs / "other").exists() and (blobs / "download.incomplete").exists()
    assert (tmp_path / "models--org--other" / "snapshots" / "rev" / "model.safetensors").read_bytes() == b"x" * 1024


def test_unknown_pair_is_rejected():
    with pytest.raises(SystemExit):
        rp.run_pairs(["P9"])


def test_blocked_models_skip_their_pairs_without_loading_anything(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_FAKEtokenFAKEtoken")
    monkeypatch.setattr(rp, "check_access", lambda mid, rev: "sin licencia" if "llama" in mid.lower() else None)
    ran = []
    monkeypatch.setattr(rp, "run_all", lambda cfg: ran.append(cfg.pair) or {"pair": cfg.pair})
    status = rp.run_pairs(["P1", "P2", "P3"], hito="h3")
    assert ran == ["P1"]
    assert status["P1"]["ok"] and not status["P2"]["ok"] and not status["P3"]["ok"]
    assert "sin licencia" in status["P2"]["error"]
    printed = capsys.readouterr().out
    assert "HF_TOKEN: presente" in printed and "hf_FAKEtokenFAKEtoken" not in printed  # never printed


def test_a_failing_pair_does_not_stop_the_rest(monkeypatch):
    monkeypatch.setattr(rp, "check_access", lambda mid, rev: None)

    def fake(cfg):
        if cfg.pair == "P1":
            raise RuntimeError("boom")
        return {"pair": cfg.pair}

    monkeypatch.setattr(rp, "run_all", fake)
    status = rp.run_pairs(["P1", "P4"], hito="h3")
    assert not status["P1"]["ok"] and "boom" in status["P1"]["error"]
    assert status["P4"]["ok"]


def test_report_collects_summaries_and_archives(tmp_path):
    out = tmp_path / "h3" / "P1"
    out.mkdir(parents=True)
    (out / "summary.txt").write_text("=== Resumen P1 ===\nrescate 1%\n")
    status = {
        "P1": {"ok": True, "minutes": 12.0, "out_dir": str(out)},
        "P2": {"ok": False, "error": "meta-llama/Llama-3.2-3B: falta aceptar la licencia"},
    }
    report = rp.write_report(status, "h3", str(tmp_path))
    text = report.read_text()
    assert "P1: listo en 12.0 min" in text and "P2: NO corrió" in text and "=== Resumen P1 ===" in text
    assert (tmp_path / "h3.tar.gz").stat().st_size > 0
