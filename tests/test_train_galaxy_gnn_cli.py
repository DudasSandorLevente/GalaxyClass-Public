from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import train_galaxy_gnn as cli
from Source import TrainingConfig as config, TrainingTrainer as trainer
from test_training_config import clean_git, monitoring_inputs, reference
from test_training_resume import inventory, paths, run_root, spec_run
from test_training_trainer import proposal_for, status


_REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("arguments, expected", [
    (["--help"], 0),
    (["start", "--help"], 0),
    (["start", "--config", "nonexistent.json"], 2),
    (["resume", "--config", "nonexistent.json"], 2),
    (["start", "--config", "nonexistent.json", "--reference-sha256", "bad"], 2),
    (["start", "--allow-failed", "--config", "nonexistent.json", "--reference-sha256", "a" * 64], 2),
    (["unknown"], 2),
])
def test_standalone_argument_gate(arguments, expected):
    observed = subprocess.run([sys.executable, "-B", str(_REPO / "scripts/train_galaxy_gnn.py"), *arguments],
                              cwd=_REPO, capture_output=True, text=True, timeout=30)
    assert observed.returncode == expected
    assert "usage:" in (observed.stdout if expected == 0 else observed.stderr)
    print("TRAINER_CLI " + json.dumps({"arguments": arguments, "exit": observed.returncode}))


def test_import_does_not_load_torch_or_training_modules(tmp_path):
    code = ("import sys; import scripts.train_galaxy_gnn; "
            "assert 'torch' not in sys.modules and 'Source.TrainingTrainer' not in sys.modules")
    environment = {**os.environ, "PYTHONPATH": str(_REPO)}
    observed = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=environment,
                              capture_output=True, text=True, timeout=30)
    assert observed.returncode == 0, observed.stderr
    assert not observed.stdout and not observed.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows writer lock")
@pytest.mark.parametrize("failure,exit_code", [(KeyboardInterrupt, 130), (OSError, 1)])
def test_cli_start_resume_status_and_failures(spec_run, tmp_path, monkeypatch, capsys, failure, exit_code):
    proposal = proposal_for(spec_run)
    path = tmp_path / "input-config.json"
    path.write_bytes(config.encode_run_config(proposal))
    monkeypatch.setattr(cli, "_REPO_ROOT", spec_run[-1])
    arguments = ["--config", str(path), "--reference-sha256", spec_run[3].reference_sha256]
    root = run_root(spec_run)
    assert cli.main(["resume", *arguments]) == 1
    assert not root.exists()
    original_train = trainer.train_epoch

    def fail(model, loaders, optimizer, loss, device, epoch, step, **kwargs):
        if epoch == 1:
            raise failure("CLI injected failure")
        return original_train(model, loaders, optimizer, loss, device, epoch, step, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "train_epoch", fail)
        assert cli.main(["start", *arguments]) == exit_code
    assert status(spec_run).state == ("INTERRUPTED" if exit_code == 130 else "FAILED")
    before = inventory(root)
    assert cli.main(["start", *arguments]) == 1
    capsys.readouterr()
    runs_root, run_id = paths(spec_run)
    assert cli.main(["status", "--runs-root", str(runs_root), "--run-id", run_id]) == 0
    diagnostic = json.loads(capsys.readouterr().out)
    assert diagnostic["head"]["completed_epoch"] == 0
    assert inventory(root) == before
    if exit_code == 1:
        assert cli.main(["resume", *arguments]) == 1
        assert inventory(root) == before
    flags = ["--allow-failed"] if exit_code == 1 else []
    assert cli.main(["resume", *arguments, *flags, "--tensorboard-mode", "disabled",
                     "--no-console-progress", "--batch-every", "2"]) == 0
    assert status(spec_run).state == "COMPLETED"
    output = capsys.readouterr().out
    assert "Run directory:" in output and "COMPLETED: stop_reason=epoch_limit" in output
    print("TRAINER_CLI " + json.dumps({"start": exit_code, "resume": 0, "status": 0,
                                        "overwriting_start": 1, "failed_requires_flag": exit_code == 1}))


def test_invalid_config_is_runtime_error_without_opening_data(spec_run, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_REPO_ROOT", spec_run[-1])
    monkeypatch.setattr(trainer, "open_training_data", lambda *_: pytest.fail("Opened data"))
    path = tmp_path / "invalid.json"
    path.write_bytes(b"{}")
    assert cli.main(["start", "--config", str(path), "--reference-sha256", "0" * 64]) == 1
    assert not run_root(spec_run).exists()


def test_interop_change_requires_a_fresh_process(spec_run, monkeypatch):
    proposal = spec_run[0]
    numeric = replace(proposal.reproducibility.numeric,
                      interop_threads=proposal.reproducibility.numeric.interop_threads + 1)
    changed = replace(proposal, reproducibility=replace(proposal.reproducibility, numeric=numeric))

    def forbid(_):
        raise RuntimeError("interop pool already initialized")

    monkeypatch.setattr(trainer.torch, "set_num_interop_threads", forbid)
    with pytest.raises(RuntimeError, match=r"numeric.interop_threads.*fresh process"):
        trainer.apply_training_numerics(changed)
