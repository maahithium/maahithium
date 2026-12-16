"""End-to-end run on small synthetic files in the original C-MAPSS format."""

import json

from aeropredict import report, run, verify


def test_run_report_and_verify(synthetic_dir, tmp_path):
    out = tmp_path / "results"
    args = ["--data-dir", str(synthetic_dir), "--out", str(out), "--subsets", "FD001"]
    assert run.main([*args, "--seeds", "0", "1", "--models", "constant", "ridge", "cnn", "--max-epochs", "2"]) == 0

    runs = [json.loads(line) for line in (out / "FD001" / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 6
    for record in runs:
        assert record["train_engines"] + record["val_engines"] == 12
        assert record["test_engines"] == 6
        assert set(record["test"]) == {"rmse", "mae", "bias", "nasa_score"}
    env = json.loads((out / "FD001" / "environment.json").read_text())
    assert env["dataset_sha256"] and env["seeds"] == [0, 1] and env["subset"] == "FD001"
    assert len((out / "FD001" / "predictions.csv").read_text().splitlines()) == 1 + 6 * 6

    assert report.main(["--results", str(out)]) == 0
    summary = (out / "summary.md").read_text()
    assert "Selected on validation" in summary and "Ridge regression" in summary
    assert (out / "figures" / "test_rmse.png").stat().st_size > 0

    verify_args = ["--data-dir", str(synthetic_dir), "--results", str(out), "--subset", "FD001", "--seed", "1"]
    assert verify.main([*verify_args, "--models", "ridge", "cnn"]) == 0
    assert verify.main([*verify_args, "--models", "gbt"]) == 1  # no committed gbt result


def test_ablation_writes_every_variant(synthetic_dir, tmp_path):
    from aeropredict import ablation

    out = tmp_path / "ablation"
    assert (
        ablation.main(["--data-dir", str(synthetic_dir), "--out", str(out), "--subsets", "FD001", "--seeds", "0", "1"])
        == 0
    )
    records = [json.loads(line) for line in (out / "ablation.jsonl").read_text().splitlines()]
    assert {r["variant"] for r in records} == set(ablation.VARIANTS)
    assert len(records) == 2 * len(ablation.VARIANTS)
    assert "shuffled_labels" in (out / "ablation.md").read_text()
