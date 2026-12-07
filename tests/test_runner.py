# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""The epoch runner (run.py): exact resume, continued runs, failures, metrics and the finals protocol."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import perturbatorch.utils as utils
import run as runner
from helpers import (assert_same_weights, batches, build, loaders, run_training, runner_config, step,
                     with_training)

#: metrics.csv columns that must not depend on how a run was split into jobs (timing columns do).
RESULT_COLUMNS = ["epoch", "lr", "next_lr", "training_loss", "trained_samples", "training_acc",
                  "clip_tensor_rate", "clip_step_rate", "train_loss", "train_acc", "val_loss", "val_acc"]


def _results(directory):
    frame = pd.read_csv(directory / "metrics.csv")
    return frame[[c for c in RESULT_COLUMNS if c in frame]]


def _options(rule, optimizer, learning=None, training=None, lr=None, network=None):
    cfg = runner_config(rule, optimizer)
    if network is not None:
        cfg.task.network = network
    for key, value in (learning or {}).items():
        OmegaConf.update(cfg.learning, key, value)
    if lr is not None:
        cfg.optimizer.fwd_lr = lr
    return with_training(cfg, **(training or {}))


ADAPTIVE = {"grad_clip": "adaptive", "grad_clip_adaptive_factor": 1.2, "grad_clip_adaptive_warmup": 2,
            "grad_clip_adaptive_window": 4}
#: The 4 -> 16 conv at 4 x 4 has L = 16 <= d / 2 patches: per-sample even kappa takes the factored route,
#: which draws extra (parameter, offset) noise streams.
FACTORED_CONV = dict(type="conv", channel_sizes=[4, 16], hidden_layer_sizes=[], kernel_sizes=3, strides=1,
                     paddings=1, max_pooling=True, bias=True)
RESUME_CASES = {
    "BP": _options("BP", "sgd"),
    "WP-adam": _options("WP", "adam"),
    "NP-sgd": _options("NP", "sgd"),
    "SZO1-adam": _options("SZO1", "adam"),
    "SZO1-soap": _options("SZO1", "soap"),
    "SZO1-conv-per-sample-kappa2": _options("SZO1", "sgd", learning={"noise.kappa": 2.0}, network=FACTORED_CONV),
    "SZOINF-shared-adam": _options("SZOINF", "adam", learning={"batch_mode": False}),
    "NTWP-adaptive-clip": _options("NTWP", "sgd", learning=ADAPTIVE),
    "NP-adaptive-clip": _options("NP", "sgd", learning=ADAPTIVE),
    "NTWP-no-train-eval": _options("NTWP", "sgd", training={"eval_train": False}),
}


@pytest.mark.parametrize("case", RESUME_CASES)
def test_resume_at_an_epoch_boundary_matches_the_uninterrupted_run(tmp_path, case):
    """A 2-epoch run extended to 4 epochs gives bit-identical weights and metrics to the 4-epoch run.

    Covers the sampler stream, optimizer and scheduler state and the adaptive clip history.
    """
    cfg = RESUME_CASES[case]
    full, expected, _ = run_training(cfg, tmp_path / "full")
    _, boundary, _ = run_training(with_training(cfg, nb_epochs=2), tmp_path / "part")
    assert boundary["metadata"]["epoch"] == 2 and boundary["scheduler_state_dict"]["last_epoch"] == 2
    resumed = with_training(cfg, resume_from=str(tmp_path / "part/latest_model.pt"))
    actual, state, logger = run_training(resumed, tmp_path / "resumed")

    assert_same_weights(expected, state)
    pd.testing.assert_frame_equal(_results(tmp_path / "full"), _results(tmp_path / "resumed"))
    assert list(_results(tmp_path / "resumed").epoch) == [0, 1, 2, 3, 4]
    assert state["metadata"]["epoch"] == 4 and state["scheduler_state_dict"]["last_epoch"] == 4
    assert "final_val_loss" in logger.summary and "best_test_acc" not in logger.summary
    assert "val_acc" in state["metadata"] and "test_acc" not in state["metadata"]
    frame = _results(tmp_path / "full")
    if case.endswith("adaptive-clip"):
        assert any("grad_clip_norms" in k for k in boundary["state_dict"])
        assert frame.clip_tensor_rate.iloc[1:].sum() > 0


def test_resume_refuses_a_changed_protocol_but_ignores_data_paths(tmp_path):
    cfg = runner_config()
    run_training(with_training(cfg, nb_epochs=1), tmp_path / "first")
    changed = with_training(cfg, resume_from=str(tmp_path / "first/latest_model.pt"))
    changed.learning.noise.scale = .01
    with pytest.raises(ValueError, match="Resume protocol differs"):
        run_training(changed, tmp_path / "changed")

    from perturbatorch.run_state import run_protocol
    moved = OmegaConf.create(OmegaConf.to_container(cfg))
    moved.data.dataset_root = "/elsewhere"
    assert run_protocol(cfg) == run_protocol(moved)  # a job may stage the data anywhere
    moved.data.split_seed = 7
    assert run_protocol(cfg) != run_protocol(moved)


def test_epoch_zero_is_the_untrained_network(tmp_path, monkeypatch):
    cfg = with_training(runner_config(), nb_epochs=0)
    seen, update_metrics = [], utils.update_metrics

    def record(model, metrics, device, split, loader, loss_func, epoch, **kwargs):
        seen.append((epoch, {k: v.clone() for k, v in model.state_dict().items()}))
        return update_metrics(model, metrics, device, split, loader, loss_func, epoch, **kwargs)

    monkeypatch.setattr(utils, "update_metrics", record)
    _, state, _ = run_training(cfg, tmp_path / "zero")
    assert seen[0][0] == 0
    for name, value in seen[0][1].items():
        assert torch.equal(value, state["state_dict"][name])
    assert state["metadata"]["epoch"] == 0 and state.get("sampler_step_count", 0) == 0
    assert state["scheduler_state_dict"]["last_epoch"] == 0


# --- continuing runs: extend, checkpoint_dir chains, init_from ------------------------------------


def test_a_run_can_be_extended_but_never_shortened(tmp_path):
    constant = runner_config("WP", "sgd")
    run_training(constant, tmp_path / "full")
    with pytest.raises(ValueError, match="below the 4 epochs"):
        run_training(with_training(constant, nb_epochs=2, resume_from=str(tmp_path / "full/latest_model.pt")),
                     tmp_path / "y")
    changed = with_training(constant, nb_epochs=6, resume_from=str(tmp_path / "full/latest_model.pt"))
    changed.optimizer.fwd_lr = 0.02
    with pytest.raises(ValueError, match="Resume protocol differs"):
        run_training(changed, tmp_path / "z")


@pytest.mark.parametrize("rule", ["BP", "NTWP"])
def test_checkpoint_dir_chain_resumes_itself_and_marks_done(tmp_path, monkeypatch, rule):
    """A Slurm chain reruns the same command line until DONE exists."""
    cfg = runner_config(rule, "sgd")
    full, expected, _ = run_training(with_training(cfg, checkpoint_dir=str(tmp_path / "chain_full")),
                                     tmp_path / "full")
    chained = with_training(cfg, checkpoint_dir=str(tmp_path / "chain"))
    original = runner.utils.save_checkpoint

    def killed_after_saving_epoch_two(model, path, metadata, *args, **kwargs):
        original(model, path, metadata, *args, **kwargs)
        if str(path).startswith(str(tmp_path / "chain")) and metadata["epoch"] == 2:
            raise SystemExit("time limit")

    monkeypatch.setattr(runner.utils, "save_checkpoint", killed_after_saving_epoch_two)
    with pytest.raises(SystemExit):
        run_training(chained, tmp_path / "segment1")  # job hit its time limit
    monkeypatch.setattr(runner.utils, "save_checkpoint", original)
    assert (tmp_path / "chain/latest_model.pt").exists() and not runner.chain_finished(chained)
    actual, state, _ = run_training(chained, tmp_path / "segment2")
    assert_same_weights(expected, state)
    np.testing.assert_array_equal(full["val"]["loss"], actual["val"]["loss"])
    assert runner.chain_finished(chained)
    assert list(pd.read_csv(tmp_path / "chain/metrics.csv").epoch) == [0, 1, 2, 3, 4]


def test_chain_done_marker_semantics(tmp_path):
    """DONE records the protocol: another configuration raises, a longer constant run continues,
    a diverged run is finished (status failed); checkpoint_dir and resume_from exclude each other."""
    cfg = with_training(runner_config("NTWP", "sgd"), checkpoint_dir=str(tmp_path / "c"),
                        nb_epochs=2)
    run_training(cfg, tmp_path / "first")
    assert runner.chain_finished(cfg)
    changed = with_training(cfg)
    changed.optimizer.fwd_lr = 0.5
    with pytest.raises(ValueError, match="different configuration"):
        runner.chain_finished(changed)
    longer = with_training(cfg, nb_epochs=4)
    assert not runner.chain_finished(longer)
    _, expected, _ = run_training(runner_config("NTWP", "sgd"), tmp_path / "full")
    _, state, _ = run_training(longer, tmp_path / "extended")
    assert_same_weights(expected, state)
    assert runner.chain_finished(longer)
    assert json.loads((tmp_path / "c/DONE").read_text())["completed_epochs"] == 4

    diverging = with_training(runner_config("WP", "sgd"), checkpoint_dir=str(tmp_path / "d"), abort_loss=1e-6)
    with pytest.raises(FloatingPointError):
        run_training(diverging, tmp_path / "diverged")
    done = json.loads((tmp_path / "d/DONE").read_text())
    assert done["status"] == "failed" and "exceeded" in done["reason"] and runner.chain_finished(diverging)
    assert json.loads((tmp_path / "d/status.json").read_text())["status"] == "failed"

    with pytest.raises(ValueError, match="exclusive"):
        run_training(with_training(cfg, resume_from="x.pt"), tmp_path / "both")


@pytest.mark.parametrize("init_optimizer", [False, True])
def test_init_from_starts_a_new_run_from_saved_weights(tmp_path, init_optimizer):
    parent_cfg = runner_config("BP", "adam")
    parent, parent_state, _ = run_training(with_training(parent_cfg, nb_epochs=2), tmp_path / "parent")
    child_cfg = runner_config("BP", "adam")
    child_cfg.optimizer.fwd_lr = 0.005
    child_cfg = with_training(child_cfg, nb_epochs=0, init_from=str(tmp_path / "parent/latest_model.pt"),
                              init_optimizer=init_optimizer)
    child, child_state, logger = run_training(child_cfg, tmp_path / "child")
    assert_same_weights(parent_state, child_state)
    assert child["val"]["loss"][0] == parent["val"]["loss"][-1]
    assert child_state["metadata"]["epoch"] == 0 and logger.summary["init_from_epoch"] == 2
    optimizer_state = child_state["optimizer_state_dict"]
    assert bool(optimizer_state["state"]) is init_optimizer
    assert all(group["lr"] == 0.005 for group in optimizer_state["param_groups"])
    with pytest.raises(ValueError, match="init_from"):
        run_training(with_training(child_cfg, resume_from="b.pt"), tmp_path / "both")


def test_init_from_starts_a_fresh_adaptive_clip_history(tmp_path):
    for parent_clip, child_clip in [(0.0, "adaptive"), ("adaptive", 0.0), ("adaptive", "adaptive")]:
        name = f"{parent_clip}-{child_clip}"
        parent = runner_config("NTWP", "sgd")
        parent.learning.grad_clip = parent_clip
        run_training(with_training(parent, nb_epochs=1), tmp_path / f"parent-{name}")
        child = runner_config("NTWP", "sgd")
        child.learning.grad_clip = child_clip
        _, state, _ = run_training(with_training(child, nb_epochs=0, init_from=str(
            tmp_path / f"parent-{name}/latest_model.pt")), tmp_path / f"child-{name}")
        counts = [v for k, v in state["state_dict"].items() if k.rsplit(".", 1)[-1].startswith("grad_clip_count_")]
        assert bool(counts) is (child_clip == "adaptive"), name
        assert all(int(c) == 0 for c in counts), name


def test_aggregate_skips_interrupted_runs(tmp_path, monkeypatch, capsys):
    """An interrupted run is continued in another run directory; complete and failed runs are kept."""
    import aggregate

    experiment = tmp_path / "outputs" / "exp"
    for name, status in [("a__1", "interrupted"), ("b__2", "complete"), ("c__3", "failed")]:
        (experiment / name).mkdir(parents=True)
        pd.DataFrame({"epoch": [0, 1]}).to_csv(experiment / name / "metrics.csv", index=False)
        (experiment / name / "status.json").write_text(json.dumps({"status": status}))
    monkeypatch.setattr(aggregate, "__file__", str(tmp_path / "aggregate.py"))
    monkeypatch.setattr("sys.argv", ["aggregate.py", "exp"])
    aggregate.main()
    assert len(pd.read_csv(experiment / "results.csv")) == 4
    assert "Skipping 1" in capsys.readouterr().out


# --- failures --------------------------------------------------------------------------------------


def test_failure_keeps_the_last_completed_epoch(tmp_path, monkeypatch):
    original = utils.train

    def fail_in_epoch_two(*args, **kwargs):
        if args[4] == 2:
            raise FloatingPointError("injected bad gradient")
        return original(*args, **kwargs)

    monkeypatch.setattr(utils, "train", fail_in_epoch_two)
    with pytest.raises(FloatingPointError):
        run_training(runner_config(), tmp_path / "failed")
    assert list(pd.read_csv(tmp_path / "failed/metrics.csv").epoch) == [0, 1]
    assert torch.load(tmp_path / "failed/latest_model.pt", weights_only=False)["metadata"]["epoch"] == 1
    status = json.loads((tmp_path / "failed/status.json").read_text())
    assert (status["status"], status["completed_epochs"], status["reason"]) == ("failed", 1, "injected bad gradient")


def test_nonfinite_gradient_is_rejected_before_the_optimizer_step():
    class Broken(torch.nn.Linear):
        def train_step(self, *args):
            self.weight.grad = torch.full_like(self.weight, float("nan"))
            return torch.tensor(1.)

    model = Broken(3, 2)
    before = model.weight.detach().clone()
    with pytest.raises(FloatingPointError, match="Nonfinite gradient"):
        utils.train(model, "cpu", loaders()[0], torch.optim.SGD(model.parameters(), lr=.1), 1, lambda *_: None,
                    num_classes=2)
    assert torch.equal(before, model.weight)


# --- metrics ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["BP", "NTWP"])
def test_metrics_csv_running_scalars_and_timing(tmp_path, rule):
    cfg = runner_config(rule, "sgd")
    run_training(cfg, tmp_path / "run")
    frame = pd.read_csv(tmp_path / "run/metrics.csv")
    timing = ["data_seconds", "estimate_seconds", "optimizer_seconds", "ms_per_step"]
    for key in ["training_acc", "other_seconds", *timing]:
        assert np.isnan(frame[key][0]), key  # nothing trained before epoch 0
    for key in timing:
        assert (frame[key][1:] >= 0).all(), key
    assert (frame.other_seconds[1:] > -1e-3).all()
    assert frame.training_acc[1:].between(0, 100).all()
    assert (frame.estimate_seconds[1:] + frame.optimizer_seconds[1:] <= frame.train_seconds[1:] + 1e-6).all()


def test_metrics_csv_clip_rates(tmp_path):
    for clip in (0.0, "adaptive"):
        cfg = with_training(runner_config("WP", "sgd"), nb_epochs=2)
        cfg.learning.grad_clip = clip
        cfg.learning.grad_clip_adaptive_factor = 1e-9  # every tensor clips once the warm-up is over
        cfg.learning.grad_clip_adaptive_warmup = 1
        run_training(cfg, tmp_path / str(clip))
        frame = pd.read_csv(tmp_path / str(clip) / "metrics.csv")
        if clip == 0.0:
            assert frame.clip_tensor_rate.isna().all() and frame.clip_step_rate.isna().all()
        else:  # 3 steps per epoch; the very first one is the warm-up (not counted)
            assert np.isnan(frame.clip_tensor_rate.iloc[0]) and np.isnan(frame.clip_step_rate.iloc[0])
            assert frame.clip_tensor_rate.iloc[1:].tolist() == [1.0, 1.0]
            assert frame.clip_step_rate.iloc[1:].tolist() == [2 / 3, 1.0]


def test_eval_train_false_skips_the_train_set_evaluation(tmp_path):
    metrics, _, _ = run_training(with_training(runner_config("WP", "sgd"), eval_train=False), tmp_path / "run")
    assert not metrics["train"].get("loss")
    frame = pd.read_csv(tmp_path / "run/metrics.csv")
    assert not [c for c in frame if c.startswith("train_") and c not in ("train_seconds", "train_peak_allocated_mib")]
    assert frame.val_loss.notna().all() and frame.training_acc[1:].notna().all()


@pytest.mark.parametrize("rule", ["BP", "WP", "NTWP"])
def test_running_accuracy_counts_the_pre_update_clean_outputs(rule):
    """At learning rate zero the running accuracy equals the evaluation accuracy."""
    model = build(rule, out=7)
    g = torch.Generator().manual_seed(2)
    data = torch.utils.data.TensorDataset(torch.randn(50, 6, generator=g), torch.randint(0, 7, (50,), generator=g))
    stats = utils.train(model, "cpu", DataLoader(data, batch_size=16), torch.optim.SGD(model.parameters(), lr=0.0),
                        1, utils.make_loss_func("CCE", 0.0), num_classes=7)
    with torch.no_grad():
        logits = model.eval()(data.tensors[0])
    labels = data.tensors[1]
    assert stats["correct"] == int((logits.argmax(1) == labels).sum())
    assert stats["samples"] == 50 and stats["steps"] == 4


def test_last_clean_output_is_a_copy_of_the_pre_update_clean_output():
    for network in ("mlp", "conv"):
        for mode, reuse in [("sequential", "auto"), ("sequential", "false"), ("simultaneous", "auto")]:
            model = build("NTWP", network, K=4, out=7, **{"layer_schedule.mode": mode,
                                                          "layer_schedule.reuse_clean": reuse})
            x, y = [t[:5] for t in batches(network, n=1, classes=7)[0]]
            with torch.no_grad():
                expected = model.eval()(x)
            step(model, x, y, classes=7)
            output = model.last_clean_output
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6, msg=f"{network} {mode} {reuse}")
            assert output.untyped_storage().nbytes() == output.numel() * output.element_size()  # not a view


def test_evaluation_loss_weights_partial_batches_by_example():
    class KnownLoss(torch.nn.Module):
        def test_step(self, data, target, *args):
            return data.square().mean(), torch.zeros(len(data), 2)

    loader = DataLoader(torch.utils.data.TensorDataset(torch.tensor([[1.], [3.], [5.]]),
                                                       torch.zeros(3, dtype=torch.long)), batch_size=2)
    result = utils.test(KnownLoss(), "cpu", "val", loader, loud=False, loss_func=lambda *_: None, num_classes=2)
    assert result["loss"] == pytest.approx(35 / 3)


def test_set_seed_disables_tf32():
    """TF32 rounding (~1e-3) buries the loss change of a 1e-3 perturbation; every run is float32."""
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        utils.set_seed(1)
        assert torch.backends.cudnn.allow_tf32 is False and torch.backends.cuda.matmul.allow_tf32 is False
    finally:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False


# --- the finals protocol: no model selection on the test split -------------------------------------


def test_finals_refuse_selection_on_the_test_split(tmp_path):
    finals = with_training(runner_config(), nb_epochs=2, validation=False, save_best_model=False)
    with pytest.raises(ValueError, match="save_best_model"):
        run_training(with_training(finals, save_best_model=True), tmp_path / "best")
    metrics, state, logger = run_training(finals, tmp_path / "finals")
    assert "test" in metrics and "val" not in metrics and state["metadata"]["eval_split"] == "test"
    assert "final_test_loss" in logger.summary and not (tmp_path / "finals/best_model.pt").exists()
    run_training(with_training(runner_config(), nb_epochs=2), tmp_path / "validation")
    assert (tmp_path / "validation/best_model.pt").exists()
