"""Local physical-sign and boundary-slope checks; preserve all older results."""
import json
from pathlib import Path
import numpy as np
import study
from v3_compression import profile_values, INPUT_RMS

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    compression = json.loads((RES/"v3_compression.json").read_text(encoding="utf-8"))
    local = []
    for design in compression["rows"]:
        if design["method"] != "ssfm100_nm4":
            continue
        a, c, xi = design["estimated_params"]
        records = []
        for h in [.005, .001]:
            p = np.array([[a, c, xi], [a, c-h, xi], [a, c-2*h, xi]])
            vals = profile_values(study.solve(p, 4000))
            records.append({"h": h, "params": p.tolist(),
                            "objective": vals["objective"].tolist(),
                            "rms": vals["rms"].tolist(),
                            "backward_dJ_dC": float((3*vals["objective"][0]-
                                  4*vals["objective"][1]+vals["objective"][2])/(2*h))})
        local.append({"A": a, "fixed_xi": xi, "C_boundary": c,
                      "checks": records,
                      "interpretation": "negative one-sided slope at this design supports an active upper constraint locally; not a global monotonicity or optimality proof"})

    eps = 1e-4
    short = []
    for a in [1., 1.2, 1.5, 1.8]:
        for c in [-.5, 0., .5]:
            p = np.array([[a, c, -eps], [a, c, eps]])
            rms = profile_values(study.solve(p, 100))["rms"]
            numeric = float((rms[1]-rms[0])/(2*eps))
            exact = -c*INPUT_RMS
            short.append({"A": a, "C": c, "xi_plus_minus": eps,
                          "rms_plus_minus": rms.tolist(),
                          "d_sigma_d_xi_numeric": numeric,
                          "d_sigma_d_xi_analytic": exact,
                          "absolute_error": abs(numeric-exact)})
    p = np.array([[1., c, xi] for c in [0., .5] for xi in [.5, 1., 2., 4.]])
    shape = [{"params": pp.tolist(), "rms": float(s),
              "rms_relative_change_from_input": float(s/INPUT_RMS-1)}
             for pp, s in zip(p, profile_values(study.solve(p, 4000))["rms"])]

    # An analytic linear-dispersion counterexample to universal chirp monotonicity.
    # This is a separate limiting case, not a new nonlinear compression result.
    xi = 4.
    cc = np.array([0., .25, .5])
    pure = []
    for c in cc:
        u0 = study.sech_pulse(study.TAU, 1., c)
        u = np.fft.ifft(np.fft.fft(u0)*np.exp(-.5j*study.OMG**2*xi))
        numerical = float(profile_values(u)["rms"][0])
        formula = float(np.sqrt(INPUT_RMS**2*(1-c*xi)**2+xi**2/3))
        pure.append({"C": float(c), "xi": xi, "rms_fft": numerical,
                     "rms_analytic": formula, "absolute_error": abs(numerical-formula)})
    output = {
        "equation": "i*u_xi + 0.5*u_tautau + abs(u)^2*u = 0",
        "initial": "A*sech(tau)*exp(-i*C*tau^2/2)",
        "mapping": {"LD": "T0^2/abs(beta2)", "Ps": "abs(beta2)/(gamma*T0^2)",
                    "physical_envelope": "sqrt(Ps)*u", "Ppeak": "A^2*Ps",
                    "soliton_number": "N=sqrt(gamma*Ppeak*T0^2/abs(beta2))=A"},
        "input_rms": INPUT_RMS,
        "local_boundary_checks": local,
        "short_distance_checks": short,
        "short_distance_analytic": "d(sigma^2)/dxi at xi=0 = -2*C*sigma0^2; d sigma/dxi = -C*sigma0",
        "N1_with_and_without_chirp": shape,
        "pure_dispersion_counterexample": pure,
        "pure_dispersion_formula": "sigma^2=sigma0^2*(1-C*xi)^2+xi^2/3; fixed xi optimum C=1/xi",
        "limits": ["Local derivatives use fixed xi, not reoptimization at every C.",
                   "The original finite-domain optimization is unchanged.",
                   "Negative propagation is used only for a centered derivative in this reversible mathematical model.",
                   "The pure dispersion check deliberately removes the Kerr term and only refutes a universal sign-only claim."]}
    target = RES/"v5_physics_checks.json"
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"boundary_slopes": [{"A": r["A"], "slopes": [s["backward_dJ_dC"] for s in r["checks"]]} for r in local],
                      "max_short_derivative_error": max(r["absolute_error"] for r in short),
                      "N1_check": shape, "linear_counterexample": pure}, indent=2))


if __name__ == "__main__":
    main()
