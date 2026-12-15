"""Synthetic identifiability experiment derived from the VIBRA-BONE specification.

New, intentionally small numerical example; not the original v3.2 solver.
No physiological calibration or bone density estimation.
"""
import numpy as np

# Six virtual feature channels, four assumed latent states.
A = np.array([
    [.055, .400, .110, .130],
    [.330, .095, .055, .160],
    [.015, -.120, .580, .570],
    [.430, .060, .035, .100],
    [.000, .075, .840, .015],
    [.025, .020, .045, .780],
])
FEATURE_SD = np.array([.0010, .0009, .0060, .0015, .0090, .0020])


def infer(observations, matrix=A, noise=FEATURE_SD):
    """Weighted linear inverse of the declared observation model.

    Returns one state vector per observation row. Rejects rank deficiency
    rather than inventing a unique solution. No temporal regularisation.
    """
    y = np.asarray(observations, dtype=float)
    design = np.asarray(matrix, dtype=float)
    sd = np.asarray(noise, dtype=float)
    if (design.ndim != 2 or design.shape[1] != 4 or sd.shape != (design.shape[0],)
            or y.ndim != 2 or y.shape[1] != design.shape[0] or y.shape[0] < 1):
        raise ValueError("Inconsistent input dimensions")
    if not all(np.isfinite(v).all() for v in (y, design, sd)) or np.any(sd <= 0):
        raise ValueError("Inputs must be finite and uncertainty positive")
    weighted = design / sd[:, None]
    if np.linalg.matrix_rank(weighted) != 4:
        raise ValueError("Latent states are not identifiable under this sensor configuration")
    return np.linalg.lstsq(weighted, (y / sd).T, rcond=None)[0].T


def simulate(days=90, seed=17, *, mimic=False):
    """Return synthetic observations, truth and omitted-nuisance signature.

    In the counterexample the mechanical state is zero and an omitted
    nuisance has exactly the same signature as that state in the matrix.
    Reusing the seed makes the two observations indistinguishable.
    """
    if not isinstance(days, int) or days < 2:
        raise ValueError("At least two days required")
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, days)
    mechanical = -.025 * t
    truth = np.column_stack([
        np.zeros(days) if mimic else mechanical,
        .006 * np.sin(2 * np.pi * t),
        .014 * np.sin(4 * np.pi * t),
        .003 * t,
    ])
    nuisance = mechanical if mimic else np.zeros(days)
    observed = truth @ A.T + nuisance[:, None] * A[:, 0] + rng.normal(0, FEATURE_SD, (days, 6))
    return observed, truth


def run():
    observed, true_states = simulate()
    mimic_observed, mimic_states = simulate(mimic=True)
    estimated = infer(observed)
    mimic_estimated = infer(mimic_observed)
    assert np.allclose(observed, mimic_observed, atol=1e-15, rtol=0)
    print("SYNTHETIC ONLY — mathematical example, not physiological inference")
    print(f"Observation matrix rank: {np.linalg.matrix_rank(A)}")
    print(f"Unweighted condition number: {np.linalg.cond(A):.4f}")
    print(f"Matched-model mechanical-state MAE: {np.mean(np.abs(estimated[:,0]-true_states[:,0])):.6f}")
    print(f"Identical-signature nuisance MAE: {np.mean(np.abs(mimic_estimated[:,0]-mimic_states[:,0])):.6f}")
    print(f"Maximum observed difference between scenarios: {np.max(np.abs(observed-mimic_observed)):.3g}")
    print("Identical observations cannot distinguish these underlying causes.")


if __name__ == "__main__":
    run()
