"""Read-only diagnostics of existing baselines and results; writes one new JSON.

No model is retrained, no search is rerun, and no existing result is overwritten.
"""
import collections
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch

import study
from v3_inverse import DifferentiableProxy

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def read(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def spectrum_summary(u):
    power = abs(np.fft.fft(u, axis=1)) ** 2
    total = power.sum(axis=1)
    k = abs(np.fft.fftfreq(u.shape[1]) * u.shape[1])
    valid = total > 1e-20
    power, total = power[valid], total[valid]
    k_rms = np.sqrt((power * k[None] ** 2).sum(axis=1) / total)
    order = np.argsort(k)
    cumulative = np.cumsum(power[:, order], axis=1) / total[:, None]
    k95 = k[order][np.argmax(cumulative >= .95, axis=1)]
    return {"n_nonzero": int(valid.sum()), "rms_frequency_index": study.stats(k_rms),
            "95pct_energy_half_bandwidth_index": study.stats(k95),
            "high_frequency_energy_fraction": {
                str(threshold): study.stats(power[:, k >= threshold].sum(axis=1) / total)
                for threshold in [32, 64, 128]},
            "interpretation": "Per-sample spectral shape normalized by that field's own spectral energy; a larger value does not imply larger absolute residual energy."}


def main():
    spec = importlib.util.spec_from_file_location("original_baseline_model", study.OLD / "04_源代码" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ck = torch.load(study.OLD / "05_训练结果" / "model_final.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    config = {k: cfg[k] for k in ["width", "n_blocks", "kernel", "use_fourier", "use_params", "modes"]}
    model = module.SurrogateNet(**config)
    model.load_state_dict(ck["state_dict"])
    conv_spec = {
        "config": config, "checkpoint_config": cfg,
        "total_trainable_parameters": sum(p.numel() for p in model.parameters()),
        "module_parameters": {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()},
        "architecture": "1D convolutional residual network with a single Fourier branch after all residual blocks; not a stack of FNO layers",
        "stem": "Conv1d(2,width,kernel=1)",
        "per_residual_block": "Conv1d(width,width,kernel), GroupNorm(8,width), GELU, Conv1d(width,width,kernel), GroupNorm(8,width), residual add, GELU",
        "parameter_embedding": "Linear(3,64), GELU, Linear(64,width), broadcast as channel bias",
        "fourier_branch": "rFFT, independent complex width-by-width linear mixing on first modes rFFT bins (including DC), irFFT; bins above modes are copied, not zeroed; branch output added to trunk",
        "head": "Conv1d(width,width,1), GELU, Conv1d(width,2,1); add normalized input pulse",
        "input": "1024-point initial complex field represented by 2 real channels, normalized by initial L2 norm, plus raw (A,C,xi)",
        "output": "2-channel normalized complex field, then restored by initial L2 norm",
        "source": str(study.OLD / "04_源代码" / "model.py")}
    pod_specs = {}
    for tag in ["direct_0", "hybrid_0", "shallow_0"]:
        ck = torch.load(RES / (tag + ".pt"), map_location="cpu", weights_only=True)
        hidden, depth = ck["hidden"], ck.get("depth", 3)
        net = study.Net(hidden, depth)
        net.load_state_dict(ck["state_dict"])
        pod_specs[tag] = {"widths": [3] + [hidden] * depth + [64], "activation": "GELU",
                          "coarse_ssfm_steps": ck["steps"],
                          "trainable_parameters": sum(p.numel() for p in net.parameters()),
                          "fixed_basis_shape": [2048, 64], "fixed_mean_shape": [2048],
                          "basis_fit": "training data only; direct output or residual normalized by input L2 norm"}
    lut = {"grid_per_axis": 12, "n_nodes": 12 ** 3, "axes": ["A", "C", "xi"],
           "bounds": study.BOUNDS.tolist(), "node_ssfm_steps": 2000,
           "constructor": "scipy.interpolate.RegularGridInterpolator(grids, complex_table)",
           "actual_default_method": inspect.signature(RegularGridInterpolator).parameters["method"].default,
           "kernel_description": "trilinear interpolation over eight neighboring grid nodes; complex real/imag components interpolated linearly",
           "table_shape": [12, 12, 12, 1024], "table_dtype": "complex128", "storage_bytes": 12 ** 3 * 1024 * 16,
           "source": str(ROOT / "src" / "study.py")}
    inverse = read("v3_inverse.json")
    appendix = read("v3_inverse_physical_single.json")
    rows = inverse["raw"] + appendix["raw"]
    inverse_checks = {"protocol": "Post-hoc diagnostics only; no changes to solver, model, targets or recorded timings.", "methods": {}}
    for method in inverse["method_names"] + appendix["method_names"]:
        selected = [r for r in rows if r["method"] == method]
        inverse_checks["methods"][method] = {
            "optimizer_termination_counts_per_start": dict(collections.Counter(s["status"] for r in selected for s in r["per_start"])),
            "actual_search_s": study.stats(np.array([r["search_s"] for r in selected])),
            "failed_trial_ids_zero_based": [r["trial"] for r in selected if r["verified_rel"] > .05],
            "objective_evaluations": study.stats(np.array([r["calls"] for r in selected])),
            "gradient_evaluations": study.stats(np.array([r["gradient_calls"] for r in selected]))}
    data = np.load(RES / "v3_inverse.npz")
    proxy = DifferentiableProxy()
    failures = []
    for r in inverse["raw"]:
        if "lbfgs" not in r["method"] or r["verified_rel"] <= .05:
            continue
        q = torch.tensor(r["q"], dtype=torch.float64, requires_grad=True)
        field = data["targets"][r["trial"]]
        target = torch.tensor(np.r_[field.real, field.imag], dtype=torch.float64)
        objective = ((proxy(q)[0] - target) ** 2).sum() / (target ** 2).sum()
        gradient = torch.autograd.grad(objective, q)[0].numpy()
        qn = q.detach().numpy()
        projected_gradient_mapping = qn - np.clip(qn - gradient, 0, 1)
        nm_row = next(a for a in inverse["raw"] if a["trial"] == r["trial"] and a["method"] == "proxy_nm4")
        true_q = (np.array(r["true_params"]) - study.BOUNDS[:, 0]) / np.diff(study.BOUNDS, axis=1).ravel()
        with torch.no_grad():
            feasible_objective = float(((proxy(torch.tensor(true_q))[0] - target) ** 2).sum() / (target ** 2).sum())
        failures.append({"trial": r["trial"], "method": r["method"], "q": qn.tolist(),
                         "verified_rel": r["verified_rel"], "objective_recomputed": float(objective.detach()),
                         "gradient_inf": float(np.max(abs(gradient))),
                         "projected_gradient_mapping_inf": float(np.max(abs(projected_gradient_mapping))),
                         "known_feasible_true_parameter_objective": feasible_objective,
                         "nm4_objective": nm_row["objective"], "nm4_verified_rel": nm_row["verified_rel"]})
    inverse_checks["failed_lbfgs_endpoint_checks"] = failures
    inverse_checks["interpretation_limits"] = [
        "Observed shorter search time and termination at first-order criteria support faster optimizer termination, not guaranteed global convergence.",
        "A small projected-gradient mapping with a known lower feasible objective supports a suboptimal approximately stationary endpoint; no Hessian/local-neighborhood test proves a local minimum here.",
        "Different endpoint success rates do not prove that Nelder-Mead escaped the same basin. Saved histories contain best objective values, not full parameter trajectories.",
        "Single- and multi-start experiments have different computational budgets actually used; all share the same maximum wall-clock cap."]
    examples = np.load(RES / "examples.npz")
    p, true = examples["params"], examples["true"]
    coarse = study.solve(p, 20)
    residual = true - coarse
    decomposition = {}
    for steps, tag in [(0, "direct_0"), (20, "hybrid_0")]:
        z = np.load(ROOT / "data" / f"latent_{steps}.npz")
        co = np.zeros_like(true) if steps == 0 else coarse
        scale = study.scale(p)
        y = study.pack((true - co) / scale[:, None]).astype(np.float64)
        mu, basis = z["mean"].astype(np.float64), z["basis"].astype(np.float64)
        coeff = (y - mu) @ basis
        oracle = study.unpack(coeff @ basis.T + mu) * scale[:, None] + co
        prediction = examples[tag]
        oracle_error = study.rel(oracle, true)
        actual_error = study.rel(prediction, true)
        coefficient_error = study.rel(prediction, oracle) * (np.linalg.norm(oracle, axis=1) / np.linalg.norm(true, axis=1))
        indices = np.argsort(actual_error)[-8:][::-1]
        decomposition[tag] = {"oracle_error": study.stats(oracle_error), "actual_error": study.stats(actual_error),
                              "coefficient_prediction_error_normalized_by_true_field": study.stats(coefficient_error),
                              "orthogonal_decomposition_max_absolute_squared_gap": float(np.max(abs(actual_error ** 2 - oracle_error ** 2 - coefficient_error ** 2))),
                              "top8": [{"index": int(i), "params": p[i].tolist(), "actual_error": float(actual_error[i]),
                                        "oracle_error": float(oracle_error[i]), "truncation_fraction_squared": float(oracle_error[i] ** 2 / actual_error[i] ** 2)} for i in indices]}
    diagnostics = {"dataset": "384 held-out test_new samples (seed 7101), existing examples.npz",
                   "normalization": "Frequency statistics normalize each field's own spectral energy; error decomposition normalizes by true output L2 norm.",
                   "true_output_spectrum": spectrum_summary(true), "coarse20_spectrum": spectrum_summary(coarse),
                   "residual20_spectrum": spectrum_summary(residual),
                   "residual20_relative_magnitude": study.stats(study.rel(coarse, true)),
                   "pod_error_decomposition": decomposition,
                   "limits": ["This diagnostic measures temporal spectral content, not smoothness as a function of parameters.",
                              "Spectral broadening alone does not establish why MLP training failed or prove residual learning is intrinsically harder.",
                              "No claim about causal mechanism follows without matched optimization/representation experiments."]}
    output = {"original_conv": conv_spec, "pod_networks": pod_specs, "LUT": lut,
              "inverse_optimizer_checks": inverse_checks, "hybrid_diagnostics": diagnostics}
    destination = RES / "v5_ml_checks.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", destination)
    print(json.dumps({"conv_config": config, "conv_parameters": conv_spec["total_trainable_parameters"],
                      "POD_parameters": {k: v["trainable_parameters"] for k, v in pod_specs.items()},
                      "LUT_method": lut["actual_default_method"],
                      "spectral_rms_means": {k: diagnostics[k]["rms_frequency_index"]["mean"] for k in ["true_output_spectrum", "coarse20_spectrum", "residual20_spectrum"]},
                      "failed_lbfgs_count": len(failures),
                      "failed_lbfgs_projected_mapping_max": max(r["projected_gradient_mapping_inf"] for r in failures)}, indent=2))


if __name__ == "__main__":
    main()
