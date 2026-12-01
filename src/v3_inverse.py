"""Independent v3 inverse-design experiment; never overwrites v2 results.

Commands:
    python -u src/v3_inverse.py check
    python -u src/v3_inverse.py run --n 60 --budget 0.5 --seed 8301
    python -u src/v3_inverse.py physical_single --n 60 --budget 0.5 --seed 8301

The frozen direct_0 model is evaluated in float64 for a smooth differentiable
objective. Its forward values are checked against the original float32 Predictor.
All optimizers operate in the same unit parameter cube. Timing is end-to-end
search time, including per-target preparation and selection of evaluated points.
An objective evaluation already in progress may finish after its time deadline.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import hashlib
import json
import platform
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
import torch
from torch import nn

import study

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
METHODS = [
    "ssfm100_nm4", "proxy_nm1", "proxy_nm4", "proxy_lbfgs1", "proxy_lbfgs4"
]
# Fixed before generating any targets; all multi-start strategies use these.
STARTS_Q = np.array([[.5, .5, .5], [.15, .2, .8], [.8, .15, .25], [.75, .85, .75]])
LOW = study.BOUNDS[:, 0].copy()
SPAN = np.diff(study.BOUNDS, axis=1).ravel()


def to_physical(q):
    return LOW + np.asarray(q) * SPAN


class DifferentiableProxy(nn.Module):
    """Frozen POD-MLP, with normalization, POD decode and amplitude restoration."""
    def __init__(self):
        super().__init__()
        ck = torch.load(RESULTS / "direct_0.pt", map_location="cpu", weights_only=True)
        assert ck["steps"] == 0
        self.net = study.Net(ck["hidden"], ck.get("depth", 3))
        self.net.load_state_dict(ck["state_dict"])
        self.net = self.net.double().eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        z = np.load(ROOT / "data" / "latent_0.npz")
        self.register_buffer("mu", torch.tensor(z["mean"], dtype=torch.float64))
        self.register_buffer("basis", torch.tensor(z["basis"], dtype=torch.float64))
        self.register_buffer("low", torch.tensor(LOW, dtype=torch.float64))
        self.register_buffer("span", torch.tensor(SPAN, dtype=torch.float64))
        # The chirp has unit modulus and A is strictly positive in our domain.
        self.register_buffer("unit_norm", torch.tensor(np.linalg.norm(1 / np.cosh(study.TAU)), dtype=torch.float64))

    def forward(self, q):
        q = q.reshape(-1, 3)
        physical = self.low + q * self.span
        decoded = self.net(2 * q - 1) @ self.basis.T + self.mu
        return decoded * (physical[:, :1] * self.unit_norm)

    def field(self, q):
        with torch.no_grad():
            packed = self(torch.as_tensor(np.atleast_2d(q), dtype=torch.float64)).numpy()
        return packed[:, :1024] + 1j * packed[:, 1024:]


class TimeLimit(Exception):
    pass


def search(target, method, proxy, budget):
    """Return the best actually evaluated candidate, including interrupted solves."""
    started = time.perf_counter()
    overall_deadline = started + budget
    is_ssfm = method.startswith("ssfm100_nm")
    has_grad = "lbfgs" in method
    n_starts = 4 if method.endswith("4") else 1
    target_np = np.asarray(target, dtype=np.complex128)
    target_pack = torch.tensor(np.r_[target_np.real, target_np.imag], dtype=torch.float64)
    denominator_np = float(np.sum(abs(target_np) ** 2))
    denominator = torch.tensor(denominator_np, dtype=torch.float64)
    starts = STARTS_Q[:n_starts].copy()
    state = {"value": float("inf"), "q": None, "calls": 0, "grad_calls": 0,
             "max_eval_s": 0., "history": []}
    per_start = []

    for start_index, q0 in enumerate(starts):
        if time.perf_counter() >= overall_deadline:
            break
        slice_started = time.perf_counter()
        # Equal maximum shares; early-converged starts do not donate extra time.
        deadline = min(overall_deadline, slice_started + budget / n_starts)
        first_call_count = state["calls"]

        def objective(q):
            if time.perf_counter() >= deadline:
                raise TimeLimit()
            evaluation_started = time.perf_counter()
            q = np.asarray(q, dtype=np.float64)
            if is_ssfm:
                output = study.solve(to_physical(q)[None], 100)[0]
                value = float(np.sum(abs(output - target_np) ** 2) / denominator_np)
                gradient = None
            elif has_grad:
                qt = torch.tensor(q, dtype=torch.float64, requires_grad=True)
                value_tensor = ((proxy(qt)[0] - target_pack) ** 2).sum() / denominator
                gradient = torch.autograd.grad(value_tensor, qt)[0].detach().numpy()
                value = float(value_tensor.detach())
                state["grad_calls"] += 1
            else:
                with torch.no_grad():
                    qt = torch.tensor(q, dtype=torch.float64)
                    value = float(((proxy(qt)[0] - target_pack) ** 2).sum() / denominator)
                gradient = None
            completed = time.perf_counter()
            state["calls"] += 1
            state["max_eval_s"] = max(state["max_eval_s"], completed - evaluation_started)
            if value < state["value"]:
                state["value"], state["q"] = value, q.copy()
                state["history"].append({"time_s": completed - started, "objective": value,
                                         "start": start_index, "calls": state["calls"]})
            return (value, gradient) if has_grad else value

        def check_time(_):
            if time.perf_counter() >= deadline:
                raise TimeLimit()

        options = {"maxiter": 100000, "maxfun": 100000, "ftol": 1e-12,
                   "gtol": 1e-7, "maxls": 30}
        kwargs = {"method": "L-BFGS-B", "jac": True, "options": options}
        if not has_grad:
            simplex = np.vstack([q0, q0 + .1 * np.eye(3)])
            kwargs = {"method": "Nelder-Mead", "options": {
                "maxiter": 100000, "maxfev": 100000, "xatol": 1e-6,
                "fatol": 1e-10, "initial_simplex": simplex}}
        status = "time_limit"
        scipy_success = False
        try:
            result = minimize(objective, q0, bounds=[(0., 1.)] * 3,
                              callback=check_time, **kwargs)
            status = str(result.message)
            scipy_success = bool(result.success)
        except TimeLimit:
            pass
        per_start.append({"start_index": start_index, "q0": q0.tolist(),
                          "calls": state["calls"] - first_call_count,
                          "elapsed_s": time.perf_counter() - slice_started,
                          "status": status, "scipy_success": scipy_success})

    if state["q"] is None:
        raise RuntimeError("Budget expired before any evaluation; increase --budget.")
    # Candidate selection is included in search timing; never use hidden truth.
    best_q = state["q"].copy()
    params = to_physical(best_q)
    elapsed = time.perf_counter() - started
    return {"method": method, "estimated_params": params.tolist(), "q": best_q.tolist(),
            "objective": state["value"], "search_s": elapsed,
            "budget_s": budget, "overrun_s": max(0., elapsed - budget),
            "max_eval_s": state["max_eval_s"], "calls": state["calls"],
            "gradient_calls": state["grad_calls"], "starts_completed": len(per_start),
            "per_start": per_start, "incumbent_history": state["history"]}


def wilson(success, n):
    z = 1.959963984540054
    p = success / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0., center - half)), float(min(1., center + half))]


def summarize(records, methods=METHODS):
    summaries = []
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        errors = np.array([r["verified_rel"] for r in rows])
        successes = int(np.sum(errors <= .05))
        summary = {"method": method, "n": len(rows), "success_count": successes,
                   "success_5pct": successes / len(rows),
                   "success_wilson95": wilson(successes, len(rows)),
                   "verified_rel": study.stats(errors),
                   "false_proxy_success_count": sum(r["objective"] <= .05 ** 2 and r["verified_rel"] > .05 for r in rows)}
        for key in ["search_s", "verify_s", "total_s", "calls", "gradient_calls", "overrun_s"]:
            summary[key] = study.stats(np.array([r[key] for r in rows]))
        summaries.append(summary)
    paired = []
    rng = np.random.default_rng(8303)
    for method_a, method_b in combinations(methods, 2):
        a = sorted([r for r in records if r["method"] == method_a], key=lambda r: r["trial"])
        b = sorted([r for r in records if r["method"] == method_b], key=lambda r: r["trial"])
        sa = np.array([r["verified_rel"] <= .05 for r in a])
        sb = np.array([r["verified_rel"] <= .05 for r in b])
        delta = sb.astype(float) - sa.astype(float)
        boot = delta[rng.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
        paired.append({"method_a": method_a, "method_b": method_b,
                       "delta_definition": "B minus A; negative error/time is better for B",
                       "success_rate_delta": float(delta.mean()),
                       "success_delta_paired_bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
                       "a_only_success": int(np.sum(sa & ~sb)),
                       "b_only_success": int(np.sum(~sa & sb)),
                       "both_success": int(np.sum(sa & sb)),
                       "both_fail": int(np.sum(~sa & ~sb)),
                       "mean_verified_rel_delta": float(np.mean([rb["verified_rel"] - ra["verified_rel"] for ra, rb in zip(a, b)])),
                       "mean_total_s_delta": float(np.mean([rb["total_s"] - ra["total_s"] for ra, rb in zip(a, b)]))})
    return summaries, paired


def check(proxy, smoke=True):
    # Distinct from the experiment's seed; no model or hyperparameter selection.
    p = study.sample(12, study.BOUNDS, 8300)
    q = (p - LOW) / SPAN
    old = study.Predictor("direct_0")(p)
    new = proxy.field(q)
    forward_error = study.rel(new, old)
    assert forward_error.max() < 1e-5, forward_error
    gradient_checks = []
    target = proxy(torch.tensor(q[-1], dtype=torch.float64))[0].detach()
    den = (target ** 2).sum()
    for x in q[:6]:
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        loss = ((proxy(xt)[0] - target) ** 2).sum() / den
        exact = torch.autograd.grad(loss, xt)[0].numpy()
        finite = []
        h = 1e-6
        with torch.no_grad():
            for j in range(3):
                xp, xm = x.copy(), x.copy()
                xp[j] += h
                xm[j] -= h
                fp = ((proxy(torch.tensor(xp))[0] - target) ** 2).sum() / den
                fm = ((proxy(torch.tensor(xm))[0] - target) ** 2).sum() / den
                finite.append(float((fp - fm) / (2 * h)))
        finite = np.asarray(finite)
        relative = float(np.linalg.norm(exact - finite) / max(np.linalg.norm(finite), 1e-10))
        assert relative < 1e-6, (exact, finite, relative)
        gradient_checks.append({"q": x.tolist(), "automatic": exact.tolist(),
                                "finite_difference": finite.tolist(), "relative_error": relative})
    results = {"forward_vs_original_relative": study.stats(forward_error),
               "forward_tolerance": 1e-5, "gradient_tolerance": 1e-6,
               "gradient_checks": gradient_checks}
    if smoke:
        target_field = study.solve(p[-1:], 4000)[0]
        smoke_rows = []
        for method in METHODS:
            row = search(target_field, method, proxy, .08)
            assert np.isfinite(row["objective"]) and row["calls"] > 0
            assert np.all((np.asarray(row["q"]) >= 0) & (np.asarray(row["q"]) <= 1))
            assert row["gradient_calls"] == (row["calls"] if "lbfgs" in method else 0)
            values = np.array([h["objective"] for h in row["incumbent_history"]])
            assert np.all(np.diff(values) < 0)
            assert row["objective"] == values[-1]
            prediction = study.solve(np.array(row["estimated_params"])[None], 4000)[0]
            row["verified_rel"] = float(study.rel(prediction[None], target_field[None])[0])
            smoke_rows.append(row)
        results["smoke"] = smoke_rows
    results["all_passed"] = True
    return results


def run(args):
    torch.set_num_threads(2)
    proxy = DifferentiableProxy()
    checks = check(proxy, smoke=args.command == "check")
    if args.command == "check":
        out = RESULTS / "v3_inverse_checks.json"
        out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"all_passed": checks["all_passed"],
                          "forward": checks["forward_vs_original_relative"],
                          "max_gradient_rel": max(x["relative_error"] for x in checks["gradient_checks"]),
                          "path": str(out)}, indent=2), flush=True)
        return
    methods = ["ssfm100_nm1"] if args.command == "physical_single" else METHODS
    params = study.sample(args.n, study.BOUNDS, args.seed)
    generation_start = time.perf_counter()
    targets = study.solve(params, 4000)
    generation_seconds = time.perf_counter() - generation_start
    # Warm each route before all measured runs; excludes model load and import.
    for method in methods:
        search(targets[0], method, proxy, .05)
    order_rng = np.random.default_rng(args.seed + 1)
    records, orders = [], []
    verified_fields = np.empty((len(methods), args.n, 1024), dtype=np.complex128)
    for trial, (p, target) in enumerate(zip(params, targets)):
        order = order_rng.permutation(len(methods)).tolist()
        orders.append(order)
        for method_index in order:
            method = methods[method_index]
            row = search(target, method, proxy, args.budget)
            verify_started = time.perf_counter()
            verified = study.solve(np.array(row["estimated_params"])[None], 4000)[0]
            error = float(study.rel(verified[None], target[None])[0])
            verification_seconds = time.perf_counter() - verify_started
            row.update({"trial": trial, "true_params": p.tolist(), "verified_rel": error,
                        "verify_s": verification_seconds, "total_s": row["search_s"] + verification_seconds,
                        "success_5pct": error <= .05})
            records.append(row)
            verified_fields[method_index, trial] = verified
        print("TRIAL", trial + 1, "/", args.n,
              [(r["method"], round(r["verified_rel"], 4), round(r["search_s"], 3)) for r in records[-len(methods):]], flush=True)
    summaries, paired = summarize(records, methods)
    protocol = {
        "task": "reachable complex-field inverse design in fixed sech family",
        "task_error": "relative complex L2, no global phase alignment",
        "target_seed": args.seed, "target_count": args.n, "target_sampling": "Latin hypercube",
        "target_steps": 4000, "target_generation_s_excluded_from_query_time": generation_seconds,
        "bounds_A_C_xi": study.BOUNDS.tolist(), "frozen_model": "direct_0",
        "model_sha256": hashlib.sha256((RESULTS / "direct_0.pt").read_bytes()).hexdigest(),
        "forward_precision": "float64 copy of frozen float32 weights, numerically checked",
        "optimizers_coordinates": "unit cube; q=(p-low)/(high-low)",
        "starts_q": STARTS_Q.tolist(), "starts_physical": to_physical(STARTS_Q).tolist(),
        "budget_per_target_s": args.budget,
        "multi_start_allocation": "equal maximum budget/n_starts per start; no reallocation of unused time",
        "time_limit": "checked before objective calls and after optimizer iterations; one in-flight objective evaluation plus optimizer bookkeeping may overshoot",
        "candidate_selection": "minimum objective among every evaluated point, including interrupted optimizations",
        "timing_includes": ["target tensor preparation", "start/simplex preparation", "optimization", "candidate selection"],
        "timing_excludes": ["model loading", "imports", "target generation", "global warm-up", "serialization"],
        "verification": "all final estimates independently re-solved with 4000-step SSFM; verification and error computation included in total_s",
        "success_threshold_relative_L2": .05, "success_intervals": "Wilson 95%",
        "paired_intervals": "10000 paired target bootstrap resamples; descriptive, no multiplicity correction",
        "method_order": "independently randomized per target with seed target_seed+1; trivial for single-method appendix",
        "incumbent_history_note": "measured search objective, not high-fidelity error; endpoint CDF is not an optimization trajectory",
        "hardware": platform.platform(), "python": sys.version, "numpy": np.__version__,
        "torch": torch.__version__, "scipy": scipy.__version__, "torch_threads": torch.get_num_threads(),
        "limitations": ["single wall-clock repetition per target/method", "60 in-domain reachable field targets by default",
                        "fixed pulse family", "no experimental observations", "not a guarantee for unreachable engineering targets"]}
    if args.command == "physical_single":
        protocol["appendix"] = "Added physical single-start baseline after primary five-method results; same seed, targets, center start, optimizer tolerances and 0.5s budget. Separate timed block, not interleaved with the primary run."
        protocol["starts_q"] = STARTS_Q[:1].tolist()
        protocol["starts_physical"] = to_physical(STARTS_Q[:1]).tolist()
        protocol["paired_primary_file"] = "v3_inverse.json"
        primary = json.loads((RESULTS / "v3_inverse.json").read_text(encoding="utf-8"))
        assert primary["protocol"]["target_seed"] == args.seed
        assert primary["protocol"]["target_count"] == args.n
        original_params = {r["trial"]: r["true_params"] for r in primary["raw"]}
        assert all(np.array_equal(params[i], original_params[i]) for i in range(args.n))
        _, paired = summarize(primary["raw"] + records, METHODS + methods)
        paired = [r for r in paired if "ssfm100_nm1" in [r["method_a"], r["method_b"]]]
    output = {"protocol": protocol, "checks": checks, "method_order_indices": orders,
              "method_names": methods, "summary": summaries, "paired_comparisons": paired, "raw": records}
    output_name = args.output or ("v3_inverse_physical_single.json" if args.command == "physical_single" else "v3_inverse.json")
    json_path = RESULTS / output_name
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(json_path.with_suffix(".npz"), tau=study.TAU, target_params=params,
                        targets=targets, method_names=np.array(methods), verified_fields=verified_fields)
    print("SAVED", json_path, flush=True)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run", "physical_single"])
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--budget", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=8301)
    parser.add_argument("--output", default=None)
    arguments = parser.parse_args()
    if arguments.n < 1 or arguments.budget <= 0:
        parser.error("--n and --budget must be positive")
    run(arguments)
