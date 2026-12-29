import json

import yaml

from fabric_defect.cli import main


def test_cli_demo_end_to_end(tmp_path, capsys):
    demo_dir = tmp_path / "demo"
    config_path = tmp_path / "demo.yaml"
    run_dir = tmp_path / "run"

    assert (
        main(
            [
                "make-demo-data",
                "--output-dir",
                str(demo_dir),
                "--train-per-class",
                "10",
                "--val-per-class",
                "4",
                "--test-per-class",
                "4",
                "--image-size",
                "48",
                "--seed",
                "123",
            ]
        )
        == 0
    )
    capsys.readouterr()

    config = {
        "seed": 123,
        "data": {
            "image_dir": str(demo_dir / "images"),
            "train_manifest": str(demo_dir / "splits" / "train.csv"),
            "val_manifest": str(demo_dir / "splits" / "val.csv"),
            "test_manifest": str(demo_dir / "splits" / "test.csv"),
        },
        "preprocessing": {"image_size": [48, 48], "enhancement": "none"},
        "features": ["glcm", "lbp"],
        "classifier": {"name": "svm", "params": {"C": 1.0}},
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    assert main(["train", "--config", str(config_path), "--output", str(run_dir)]) == 0
    train_output = capsys.readouterr().out
    assert '"validation"' in train_output

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_size"] == 20
    assert metrics["val_size"] == 8
    assert metrics["feature_dim"] == 30
    assert "test" not in metrics
    assert metrics["validation"]["accuracy"] >= 0.5
    assert (run_dir / "model.joblib").is_file()
    assert (run_dir / "config.yaml").is_file()

    assert (
        main(
            [
                "evaluate",
                "--model",
                str(run_dir / "model.joblib"),
                "--output",
                str(run_dir / "test_metrics.json"),
            ]
        )
        == 0
    )
    evaluate_output = json.loads(capsys.readouterr().out)
    assert evaluate_output["size"] == 8
    test_metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert test_metrics["metrics"]["accuracy"] >= 0.5
    assert "confusion_matrix" in test_metrics["metrics"]


def test_cli_reports_missing_config_without_traceback(tmp_path, capsys):
    exit_code = main(
        [
            "train",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--output",
            str(tmp_path / "outputs"),
        ]
    )

    assert exit_code == 2
    captured = capsys.readouterr()
    assert "找不到配置文件" in captured.err
    assert "Traceback" not in captured.err


def test_cli_rejects_non_positive_demo_counts(tmp_path, capsys):
    exit_code = main(
        [
            "make-demo-data",
            "--output-dir",
            str(tmp_path / "demo"),
            "--train-per-class",
            "0",
        ]
    )

    assert exit_code == 2
    assert "正整数" in capsys.readouterr().err
