"""CPU-only synthetic checks of protocol E2.1 and a published ridge positive control."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits


REFERENCE = "https://github.com/raymondmyxu/to-grok-grokking/blob/4b01ed1d878a37a36b7872e6cbd2beabb8b23cce/ridge_regression.py"


def nuisance_pulse(initial, decay, rate=0.05, steps=20):
    signal, nuisance = 1.0, initial
    for _ in range(steps):
        signal -= rate * ((signal - 1.0) + decay * signal)
        nuisance *= 1.0 - rate * decay
    assert math.isclose(nuisance, initial * (1.0 - rate * decay) ** steps)
    return (signal - 1.0) ** 2 + nuisance ** 2


def adamw_check():
    dtype = torch.float64
    rate, base, pulse = 0.001, 0.01, 0.05
    weight = torch.nn.Parameter(torch.tensor([0.6, -1.2], dtype=dtype))
    bias = torch.nn.Parameter(torch.tensor(0.13, dtype=dtype))

    def optimizer(w, b):
        return torch.optim.AdamW([{"params": [w], "weight_decay": base},
                                  {"params": [b], "weight_decay": 0.0}], lr=rate, foreach=False)

    def update(w, b, opt, x, y):
        opt.zero_grad()
        ((x @ w + b - y).square().mean()).backward()
        opt.step()

    x = torch.tensor([[1.0, -0.3], [0.2, 0.9], [-0.5, 0.4]], dtype=dtype)
    y = torch.tensor([0.8, 0.5, -0.4], dtype=dtype)
    opt = optimizer(weight, bias)
    for offset in (0.0, 0.2, -0.1):
        update(weight, bias, opt, x, y + offset)
    assert torch.count_nonzero(opt.state[weight]["exp_avg"]) == weight.numel()

    def branch(decay):
        w = torch.nn.Parameter(weight.detach().clone())
        b = torch.nn.Parameter(bias.detach().clone())
        branch_opt = optimizer(w, b)
        branch_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        branch_opt.param_groups[0]["weight_decay"] = decay
        update(w, b, branch_opt, x, y)
        return w, b

    w0, b0 = branch(base)
    w1, b1 = branch(pulse)
    error = (w1 - w0 + rate * (pulse - base) * weight).abs().max().item()
    assert error < 1e-14 and torch.equal(b0, b1)
    holdout = torch.tensor([[0.7, -0.2], [-0.3, 0.8]], dtype=dtype)
    h = 0.002
    derivatives = []
    for offset in (-1.0, 1.0):
        # Two monitor labels make the local radial change favorable and unfavorable.
        center = (holdout @ w0 + b0).detach()
        labels = center + offset * (holdout @ weight.detach())

        def loss(w, b):
            return (holdout @ w + b - labels).square().mean()

        grad, = torch.autograd.grad(loss(w0, b0), w0)
        predicted = -rate * torch.dot(grad, weight).item()
        measured = (loss(*branch(base + h)) - loss(*branch(base - h))).item() / (2 * h)
        assert math.isclose(measured, predicted, abs_tol=1e-11, rel_tol=1e-7)
        derivatives.append(dict(monitor_offset=offset, analytic=predicted, finite_difference=measured))
    baseline_dose = -500 * math.log1p(-rate * base)
    pulse_dose = -500 * math.log1p(-rate * pulse)
    relative = math.exp(baseline_dose - pulse_dose)
    assert round(relative, 4) == 0.9802
    return dict(learning_rate=rate, baseline_decay=base, stronger_decay=pulse, steps_for_dose=500,
                max_absolute_one_step_error=error, zero_decay_bias_difference=(b1-b0).item(),
                baseline_nominal_dose=baseline_dose, stronger_nominal_dose=pulse_dose,
                relative_pure_shrink_factor=relative, monitor_derivatives=derivatives)


def ridge_positive_control(trial):
    """Same full-batch GD iterates as the public experiment, using a spectral recurrence."""
    n, m, n_monitor = 100, 1000, 2000
    decay, target, horizon = 2e-6, 0.01, 3_000_000
    seed = trial * 1000
    theta = np.random.default_rng(seed).normal(size=m)
    theta /= np.linalg.norm(theta)
    x = np.random.default_rng(seed + 1).normal(scale=1 / math.sqrt(m), size=(n, m))
    monitor = np.random.default_rng(seed + 2).normal(scale=1 / math.sqrt(m), size=(n_monitor, m))
    start = np.random.default_rng(100).normal(size=m)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    hessian = s ** 2 / n
    teacher_row, initial_row = vt @ theta, vt @ start
    equilibrium = hessian * teacher_row / (hessian + decay)
    amplitude = initial_row - equilibrium
    row_factors = 1 - hessian - decay
    null_start = start - vt.T @ initial_row

    def weights(t):
        return vt.T @ (equilibrium + amplitude * row_factors ** t) + null_start * (1 - decay) ** t

    direct = start.copy()
    train_y = x @ theta
    for _ in range(512):
        direct -= x.T @ (x @ direct - train_y) / n + decay * direct
    direct_error = float(np.max(np.abs(weights(512) - direct)))
    assert direct_error < 2e-12

    # Scan every integer step. Once row-space transients are negligible, a
    # quadratic in the null factor bounds the monitor loss until its first hit.
    cutoff = math.ceil(math.log(1e-17) / math.log(row_factors.max()))
    steps = np.arange(cutoff)
    modes = row_factors ** steps[:, None]
    null = (1 - decay) ** steps
    train_mse = (equilibrium - teacher_row + amplitude * modes) ** 2 @ hessian
    fit = int(np.flatnonzero(train_mse <= target)[0])
    remaining = (monitor @ vt.T) * amplitude
    fixed = monitor @ (vt.T @ equilibrium - theta)
    nuisance = monitor @ null_start
    basis = np.column_stack((remaining, nuisance, fixed))
    gram = basis.T @ basis / n_monitor
    coefficients = np.column_stack((modes, null, np.ones(cutoff)))
    early_loss = np.sum((coefficients @ gram) * coefficients, axis=1)
    early_hits = np.flatnonzero(early_loss <= target)
    c, b, a = np.mean(fixed ** 2), 2 * np.mean(nuisance * fixed), np.mean(nuisance ** 2)
    tail_rms_bound = np.linalg.norm(remaining) * math.sqrt(n / n_monitor) * row_factors.max() ** cutoff
    tail_error = tail_rms_bound * (2 * (math.sqrt(a) + math.sqrt(c)) + tail_rms_bound) + 1e-13

    def direct_loss(design, step):
        return float(np.mean((design @ (weights(step) - theta)) ** 2))

    recovery = int(early_hits[0]) if early_hits.size else None
    if recovery is None:
        for first in range(cutoff, horizon + 1, 32768):
            candidates = np.arange(first, min(first + 32768, horizon + 1))
            q = (1 - decay) ** candidates
            bounded_hits = candidates[(a*q + b)*q + c <= target + tail_error]
            for step in bounded_hits:
                if direct_loss(monitor, int(step)) <= target:
                    recovery = int(step)
                    break
            if recovery is not None:
                break
    assert recovery is not None and recovery > fit
    train_pair = [direct_loss(x, fit-1), direct_loss(x, fit)]
    monitor_pair = [direct_loss(monitor, recovery-1), direct_loss(monitor, recovery)]
    assert train_pair[0] > target >= train_pair[1] and monitor_pair[0] > target >= monitor_pair[1]
    return dict(trial_zero_based=trial, seeds=dict(teacher=seed,train=seed+1,monitor=seed+2,initialization=100),
                train_crossing=fit, independent_monitor_crossing=recovery, delay=recovery-fit,
                monitor_mse_at_train_crossing=direct_loss(monitor,fit),
                train_mse_previous_and_crossing=train_pair, monitor_mse_previous_and_crossing=monitor_pair,
                direct_512_update_max_weight_error=direct_error, spectral_tail_mse_error_bound=tail_error)


def main():
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        rows = [dict(initial_nuisance=b, baseline_mse=nuisance_pulse(b, .02),
                     stronger_mse=nuisance_pulse(b, .20)) for b in (1.0, .1)]
        result = dict(domain="synthetic CPU diagnostics", two_coordinate_pulse=rows, adamw=adamw_check(),
                      ridge=dict(source=REFERENCE, paper="https://proceedings.mlr.press/v306/xu26bd.html",
                                 dimensions=1000, train_samples=100, monitor_samples=2000, lr=1.0,
                                 decay=2e-6, threshold_mse=.01, horizon=3_000_000,
                                 event="first single reading at or below MSE threshold",
                                 trials=[ridge_positive_control(i) for i in range(3)]))
    out = Path("results/v2-diagnostics/synthetic-checks.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out)
    for row in result["ridge"]["trials"]:
        print(row["trial_zero_based"], row["train_crossing"], row["independent_monitor_crossing"])


if __name__ == "__main__":
    main()
