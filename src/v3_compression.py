"""Predeclared physical pulse-compression design experiment.

No retraining or changes to v2 artifacts. Commands: check | run.
Search uses SSFM100 or the frozen direct_0 surrogate followed by SSFM100.
Every reported design is verified by SSFM4000. The displayed proxy landscape
is explicitly not a physical reference map. FWHM is an auxiliary peak-width
measure; the optimization uses the entire pulse's RMS width and a fixed-window
energy penalty to account for pedestals.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
import torch

import study
from v3_inverse import DifferentiableProxy, LOW, SPAN

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
AMPLITUDES = np.array([1.2, 1.5, 1.8])
METHODS = ["ssfm100_nm4", "proxy_lbfgs4_refine100"]
# C/xi coordinates in the unit square; fixed before any optimization results.
STARTS = np.array([[.25, .25], [.75, .25], [.25, .75], [.75, .75]])
WINDOW_HALF_WIDTH = 1.0
PENALTY_WEIGHT = .5
ROBUST_SEED = 8401
N_PERTURB = 32
PERTURB_STD_RANGE = .01
AUDIT_THRESHOLDS = {"field_step_rel": 1e-4, "field_grid_rel": 1e-3,
                    "rms_rel_change": .005, "fwhm_rel_change": .02}
TAU = study.TAU.copy()
MASK = np.abs(TAU) <= WINDOW_HALF_WIDTH
INPUT_RMS = float(np.sqrt(np.sum(TAU**2 / np.cosh(TAU)**2) /
                          np.sum(1 / np.cosh(TAU)**2)))


def center_window_weights(tau):
    """Integrate the linearly interpolated intensity over exactly [-1, 1]."""
    weights = np.zeros_like(tau, dtype=float)
    for i in range(len(tau)-1):
        a = max(tau[i], -WINDOW_HALF_WIDTH)
        b = min(tau[i+1], WINDOW_HALF_WIDTH)
        if b > a:
            dx = tau[i+1]-tau[i]
            weights[i] += (tau[i+1]*(b-a)-(b*b-a*a)/2)/dx
            weights[i+1] += ((b*b-a*a)/2-tau[i]*(b-a))/dx
    return weights / float(tau[1]-tau[0])


WINDOW_WEIGHTS = center_window_weights(TAU)


def params_from_q(amplitude, q2):
    q2 = np.atleast_2d(q2)
    return np.column_stack([np.full(len(q2), amplitude),
                            LOW[1:] + q2 * SPAN[1:]])


def q3_from_q2(amplitude, q2):
    q2 = np.atleast_2d(q2)
    return np.column_stack([np.full(len(q2), (amplitude-LOW[0])/SPAN[0]), q2])


def profile_values(field, tau=TAU):
    """Dimensionless widths; window membership is fixed, not peak-relative."""
    intensity = np.abs(np.atleast_2d(field))**2
    energy_sum = intensity.sum(axis=1)
    centroid = (intensity * tau).sum(axis=1) / energy_sum
    rms = np.sqrt((intensity * (tau[None, :] - centroid[:, None])**2).sum(axis=1) /
                  energy_sum)
    weights = WINDOW_WEIGHTS if tau is TAU else center_window_weights(tau)
    fraction = (intensity*weights).sum(axis=1) / energy_sum
    objective = rms / INPUT_RMS + PENALTY_WEIGHT * (1-fraction)
    return {"rms": rms, "center_energy_fraction": fraction,
            "objective": objective, "centroid": centroid,
            "energy": energy_sum * float(tau[1]-tau[0])}


def main_peak_fwhm(field, tau=TAU):
    """Connected half-height component containing the global intensity peak.

    Linear interpolation of the two threshold crossings reduces grid rounding.
    In ties use the peak closest to tau=0. Detached satellite components are
    counted but not silently merged into the principal peak's FWHM.
    """
    intensity = np.abs(field)**2
    peak = float(intensity.max())
    candidates = np.flatnonzero(np.isclose(intensity, peak, rtol=1e-10, atol=0))
    peak_index = int(candidates[np.argmin(abs(tau[candidates]))])
    half = peak / 2
    above = intensity >= half
    n_components = int(np.count_nonzero(above & ~np.r_[False, above[:-1]]))
    left = right = peak_index
    while left > 0 and above[left-1]:
        left -= 1
    while right < len(tau)-1 and above[right+1]:
        right += 1
    clipped = left == 0 or right == len(tau)-1
    if clipped:
        width = None
    else:
        def crossing(i, j):
            return float(tau[i] + (half-intensity[i]) *
                         (tau[j]-tau[i])/(intensity[j]-intensity[i]))
        width = crossing(right, right+1)-crossing(left-1, left)
    return {"fwhm": width, "peak_tau": float(tau[peak_index]),
            "peak_intensity": peak, "half_max_components": n_components,
            "fwhm_boundary_clipped": clipped}


def metrics(field, tau=TAU):
    output = {k: float(v[0]) for k, v in profile_values(field, tau).items()}
    output.update(main_peak_fwhm(field, tau))
    output["rms_compression_factor"] = INPUT_RMS / output["rms"]
    return output


def objective_torch(packed):
    tau = torch.as_tensor(TAU, dtype=packed.dtype, device=packed.device)
    intensity = packed[..., :len(TAU)]**2 + packed[..., len(TAU):]**2
    energy = intensity.sum(-1)
    centroid = (intensity*tau).sum(-1)/energy
    variance = (intensity*(tau-centroid[..., None])**2).sum(-1)/energy
    rms = torch.sqrt(variance + 1e-24)
    weights = torch.as_tensor(WINDOW_WEIGHTS, dtype=packed.dtype, device=packed.device)
    fraction = (intensity*weights).sum(-1)/energy
    return rms/INPUT_RMS + PENALTY_WEIGHT*(1-fraction)


class CallLimit(Exception):
    pass


def optimize_local(amplitude, start, proxy, kind, max_calls, simplex_scale=.1):
    state = {"calls": 0, "q": None, "value": float("inf")}

    def objective(q2):
        if state["calls"] >= max_calls:
            raise CallLimit()
        if kind == "proxy_gradient":
            q = torch.tensor(q2, dtype=torch.float64, requires_grad=True)
            qa = q.new_tensor([(amplitude-LOW[0])/SPAN[0]])
            value_tensor = objective_torch(proxy(torch.cat([qa, q])))[0]
            grad = torch.autograd.grad(value_tensor, q)[0].detach().numpy()
            value = float(value_tensor.detach())
        else:
            field = study.solve(params_from_q(amplitude, q2), 100)[0]
            value = float(profile_values(field)["objective"][0])
        state["calls"] += 1
        if value < state["value"]:
            state["q"], state["value"] = np.asarray(q2).copy(), value
        return (value, grad) if kind == "proxy_gradient" else value

    started = time.perf_counter()
    status = "call_limit"
    success = False
    if kind == "proxy_gradient":
        kw = {"method": "L-BFGS-B", "jac": True, "options": {
            "maxiter": max_calls, "maxfun": max_calls, "maxls": 25,
            "ftol": 1e-12, "gtol": 1e-8}}
    else:
        # Move inward near upper bounds to avoid a duplicated clipped simplex.
        signs = np.where(start + simplex_scale <= 1, 1., -1.)
        simplex = np.vstack([start, start + np.diag(signs*simplex_scale)])
        kw = {"method": "Nelder-Mead", "options": {
            "maxfev": max_calls, "xatol": 1e-5, "fatol": 1e-10,
            "initial_simplex": simplex}}
    try:
        result = minimize(objective, start, bounds=[(0., 1.)]*2, **kw)
        status = str(result.message)
        success = bool(result.success)
    except CallLimit:
        pass
    if state["q"] is None:
        raise RuntimeError("No completed objective evaluation")
    return {"q": state["q"].tolist(), "objective": state["value"],
            "calls": state["calls"], "kind": kind, "status": status,
            "scipy_success": success, "seconds": time.perf_counter()-started}


def design(amplitude, method, proxy):
    started = time.perf_counter()
    candidates = []
    for i, start in enumerate(STARTS):
        if method == "ssfm100_nm4":
            stage = optimize_local(amplitude, start, proxy, "ssfm100", 100)
            candidates.append({"start_index": i, "start_q": start.tolist(),
                               "stages": [stage], "q": stage["q"],
                               "physical_search_objective": stage["objective"]})
        else:
            first = optimize_local(amplitude, start, proxy, "proxy_gradient", 50)
            second = optimize_local(amplitude, np.array(first["q"]), proxy,
                                    "ssfm100", 50, simplex_scale=.05)
            candidates.append({"start_index": i, "start_q": start.tolist(),
                               "stages": [first, second], "q": second["q"],
                               "physical_search_objective": second["objective"]})
    # Candidate choice uses only the 100-step physics objective, never 4000 truth.
    best = min(candidates, key=lambda row: row["physical_search_objective"])
    estimated = params_from_q(amplitude, best["q"])[0]
    search_s = time.perf_counter()-started
    verify_started = time.perf_counter()
    field = study.solve(estimated[None], 4000)[0]
    verified = metrics(field)
    verify_s = time.perf_counter()-verify_started
    row = {"amplitude": float(amplitude), "method": method,
           "estimated_params": estimated.tolist(), "q2": best["q"],
           "selected_start": best["start_index"], "candidates": candidates,
           "search_objective_ssfm100": best["physical_search_objective"],
           "verified": verified, "search_s": search_s, "verify_s": verify_s,
           "total_s": search_s+verify_s,
           "proxy_value_gradient_calls": sum(s["calls"] for c in candidates
                 for s in c["stages"] if s["kind"] == "proxy_gradient"),
           "ssfm100_calls": sum(s["calls"] for c in candidates
                 for s in c["stages"] if s["kind"] == "ssfm100")}
    return row, field


def summarize(values):
    values = np.asarray(values)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "p05": float(np.quantile(values, .05)),
            "p50": float(np.quantile(values, .5)),
            "p95": float(np.quantile(values, .95)),
            "min": float(values.min()), "max": float(values.max())}


def robustness(row, offsets):
    q = np.asarray(row["q2"])
    raw = q+offsets
    clipped_q = np.clip(raw, 0, 1)
    clipped = raw != clipped_q
    params = params_from_q(row["amplitude"], clipped_q)
    started = time.perf_counter()
    fields = study.solve(params, 4000, batch=16)
    rows = [metrics(u) for u in fields]
    result = {"n": len(offsets), "verification_steps": 4000,
              "seconds": time.perf_counter()-started,
              "clipped_sample_fraction": float(clipped.any(axis=1).mean()),
              "clipped_coordinate_fraction": clipped.mean(axis=0).tolist(),
              "nominal_objective": row["verified"]["objective"],
              "summaries": {key: summarize([r[key] for r in rows]) for key in [
                  "objective", "rms", "fwhm", "center_energy_fraction",
                  "rms_compression_factor"]},
              "objective_degradation": summarize([r["objective"]-
                                     row["verified"]["objective"] for r in rows])}
    return result, params, fields


def protocol():
    return {"amplitudes": AMPLITUDES.tolist(), "methods": METHODS,
        "fixed_main_figure_amplitude": 1.5, "starts_unit_square": STARTS.tolist(),
        "physical_bounds_C_xi": study.BOUNDS[1:].tolist(),
        "objective": "RMS_width / input_RMS_width + 0.5 * (1 - fixed_center_energy_fraction)",
        "rms_definition": "intensity-weighted second central moment over the full time window",
        "input_rms": INPUT_RMS, "fixed_center_window": [-WINDOW_HALF_WIDTH, WINDOW_HALF_WIDTH],
        "window_discretization": "integrate piecewise-linear intensity exactly over [-1,1] using fixed quadrature weights",
        "fwhm_definition": "linearly interpolated connected half-height component of global main peak; nearest center in ties",
        "fwhm_role": "auxiliary only; disconnected satellites excluded from FWHM but included in RMS and energy fraction",
        "max_oracle_calls_per_method_amplitude": 400,
        "budget_split": {"ssfm100_nm4": "4 starts x 100 SSFM100 calls", "proxy_lbfgs4_refine100": "4 starts x (50 proxy value+gradient calls + 50 SSFM100 calls)"},
        "fairness": "same starts, bounds and max oracle calls; a gradient call is not equal compute to a physics call, so actual end-to-end time is reported",
        "selection": "choose best among four local candidates using SSFM100 objective only",
        "verification_steps": 4000, "verification_grid": len(TAU),
        "resolution_audit_thresholds": AUDIT_THRESHOLDS,
        "resolution_audit_note": "prespecified reporting tolerances; failed metrics are flagged, not silently treated as converged",
        "time_includes": "all local searches, candidate selection, one SSFM4000 solve and metric calculation",
        "time_excludes": "one-off model loading/warmup, landscape plotting, robustness campaign and resolution audit, reported separately",
        "robustness": {"seed": ROBUST_SEED, "n": N_PERTURB,
            "distribution": "shared zero-mean Gaussian draws in C and xi, std=1% of each allowed range, clipped to bounds",
            "std_as_range_fraction": PERTURB_STD_RANGE,
            "physical_std_C_xi": (PERTURB_STD_RANGE*SPAN[1:]).tolist(),
            "note": "same raw draws for every amplitude/method; clipping can induce nonzero mean near boundaries"},
        "landscape": "61x61 frozen direct_0 proxy objective; not high-precision physical truth",
        "predeclared": True}


def run():
    started = time.perf_counter()
    spec = protocol()
    # Persist the protocol before optimization, permitting audit of preselection.
    (RES/"v3_compression_protocol.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    setup = time.perf_counter()
    proxy = DifferentiableProxy()
    for _ in range(3):
        q = torch.tensor([.5, .5, .5], dtype=torch.float64, requires_grad=True)
        torch.autograd.grad(objective_torch(proxy(q))[0], q)
    study.solve(np.array([[1.5, 0, 2.25]]), 100)
    setup_s = time.perf_counter()-setup
    rows, fields = [], []
    # Reverse paired method order for the middle amplitude to reduce order bias.
    for j, amplitude in enumerate(AMPLITUDES):
        order = METHODS if j % 2 == 0 else METHODS[::-1]
        for method in order:
            row, field = design(amplitude, method, proxy)
            rows.append(row)
            fields.append(field)
            print("COMPRESSION", amplitude, method,
                  {k: round(row["verified"][k], 6) for k in ["objective", "rms", "fwhm", "center_energy_fraction"]},
                  "seconds", round(row["total_s"], 3), flush=True)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["amplitude"], METHODS.index(rows[i]["method"])))
    rows = [rows[i] for i in order]
    fields = np.array([fields[i] for i in order])
    offsets = np.random.default_rng(ROBUST_SEED).normal(0, PERTURB_STD_RANGE, (N_PERTURB, 2))
    robust_params, robust_fields = [], []
    for row in rows:
        result, pp, uu = robustness(row, offsets)
        row["robustness"] = result
        robust_params.append(pp)
        robust_fields.append(uu)
        print("ROBUST", row["amplitude"], row["method"],
              "objective P95", round(result["summaries"]["objective"]["p95"], 6), flush=True)
    # Resolution check is kept separate from the declared 4000-step metrics.
    audit_started = time.perf_counter()
    pp = np.array([r["estimated_params"] for r in rows])
    u8000 = study.solve(pp, 8000)
    tau2 = study.make_tau(2048, 40.)
    omega2 = study.make_omega(2048, 40.)
    init2 = np.stack([study.sech_pulse(tau2, a, c) for a, c in pp[:, :2]])
    u2048 = study.ssfm_batch_fast(init2, pp[:, 2], 8000, omega2)
    for j, row in enumerate(rows):
        fine_metrics = metrics(u2048[j], tau2)
        row["resolution_audit"] = {"field_rel_4000_vs8000": float(study.rel(fields[j:j+1], u8000[j:j+1])[0]),
            "field_rel_grid1024_vs2048": float(study.rel(u8000[j:j+1], u2048[j:j+1, ::2])[0]),
            "grid2048_steps8000_metrics": fine_metrics,
            "rms_absolute_change": fine_metrics["rms"]-row["verified"]["rms"],
            "fwhm_absolute_change": fine_metrics["fwhm"]-row["verified"]["fwhm"]}
        audit = row["resolution_audit"]
        audit["rms_relative_change"] = abs(audit["rms_absolute_change"])/fine_metrics["rms"]
        audit["fwhm_relative_change"] = abs(audit["fwhm_absolute_change"])/fine_metrics["fwhm"]
        audit["checks"] = {
            "step_converged": audit["field_rel_4000_vs8000"] <= AUDIT_THRESHOLDS["field_step_rel"],
            "grid_converged": audit["field_rel_grid1024_vs2048"] <= AUDIT_THRESHOLDS["field_grid_rel"],
            "rms_stable": audit["rms_relative_change"] <= AUDIT_THRESHOLDS["rms_rel_change"],
            "fwhm_stable": audit["fwhm_relative_change"] <= AUDIT_THRESHOLDS["fwhm_rel_change"]}
    audit_s = time.perf_counter()-audit_started
    landscape_started = time.perf_counter()
    axis = np.linspace(0, 1, 61)
    qgrid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    landscape = []
    for amplitude in AMPLITUDES:
        obj = []
        for k in range(0, len(qgrid), 128):
            out = proxy.field(q3_from_q2(amplitude, qgrid[k:k+128]))
            obj.append(profile_values(out)["objective"])
        landscape.append(np.concatenate(obj).reshape(61, 61))
    landscape_s = time.perf_counter()-landscape_started
    summary = {"protocol": spec, "environment": {"python": sys.version,
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "torch_threads": torch.get_num_threads()},
        "setup_s": setup_s, "resolution_audit_s": audit_s,
        "landscape_s": landscape_s, "rows": rows,
        "baseline_input": metrics(study.sech_pulse(TAU, 1.5, 0)),
        "total_campaign_s": time.perf_counter()-started,
        "interpretation_limits": ["Three prespecified amplitudes are case studies, not an estimate over all pulses.",
            "No global optimality guarantee: four fixed local starts only.",
            "The heatmap is a proxy prediction and may disagree with verified designs.",
            "FWHM may look favorable while satellites/pedestals remain; use RMS and central energy together."]}
    np.savez_compressed(RES/"v3_compression.npz", tau=TAU, amplitudes=AMPLITUDES,
        methods=np.array(METHODS), params=pp, outputs=fields, inputs=study.pulses(pp),
        proxy_objective_grid=np.array(landscape),
        grid_C=LOW[1]+axis*SPAN[1], grid_xi=LOW[2]+axis*SPAN[2],
        perturb_offsets_normalized=offsets, robust_params=np.array(robust_params),
        robust_outputs=np.array(robust_fields), fine_tau=tau2, fine_outputs=u2048)
    (RES/"v3_compression.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("COMPRESSION DONE", round(summary["total_campaign_s"], 3), flush=True)


def check():
    proxy = DifferentiableProxy()
    u0 = study.sech_pulse(TAU, 1.5, 0)
    initial = metrics(u0)
    assert abs(initial["rms"]-np.pi/np.sqrt(12)) < 1e-10
    assert abs(initial["fwhm"]-2*np.arccosh(np.sqrt(2))) < .005
    q = torch.tensor([.5, .42, .39], dtype=torch.float64, requires_grad=True)
    packed = proxy(q)
    torch_value = objective_torch(packed)[0]
    numpy_value = profile_values(proxy.field(q.detach().numpy()))["objective"][0]
    assert abs(float(torch_value.detach())-numpy_value) < 1e-12
    grad = torch.autograd.grad(torch_value, q)[0].detach().numpy()
    fd = []
    eps = 1e-5
    qn = q.detach().numpy()
    for k in range(3):
        delta = np.eye(3)[k]*eps
        fd.append((profile_values(proxy.field(qn+delta))["objective"][0]-
                   profile_values(proxy.field(qn-delta))["objective"][0])/(2*eps))
    grad_rel = float(np.linalg.norm(grad-np.array(fd))/np.linalg.norm(fd))
    assert grad_rel < 1e-5
    # A pair of widely separated equal peaks must not become one huge FWHM.
    split = np.exp(-(TAU-3)**2/.2)+np.exp(-(TAU+3)**2/.2)
    split_fwhm = main_peak_fwhm(split)
    assert split_fwhm["half_max_components"] == 2 and split_fwhm["fwhm"] < 1
    out = {"passed": True, "input_metrics": initial, "objective_torch_numpy_abs":
        abs(float(torch_value.detach())-numpy_value), "gradient_relative_error": grad_rel,
        "two_peak_fwhm": split_fwhm, "protocol": protocol()}
    (RES/"v3_compression_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "protocol"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "run"])
    args = parser.parse_args()
    globals()[args.command]()
