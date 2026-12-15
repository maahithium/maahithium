# VIBRA-BONE 3.2 — longitudinal vibration-response research

November 2026 · Aerospace engineering · Signal processing · Numerical optimisation

## Research question

Could repeated vibration measurements from a wearable support a slow, baseline-relative mechanical-response index, while distinguishing modelled changes in contact, soft tissue and motor behaviour? I explored this as a software-only NASA challenge proof of concept. The implementation uses synthetic data and an assumed sensitivity matrix rather than measured anatomy or real wearable recordings.

## Engineering approach

1. Extract frequency-domain features from an illustrative motor-excitation and ringdown sequence, using windowed spectral analysis and integrated power.
2. Screen repeated trials for finite inputs, sample-rate and motion quality, duplicate identifiers and consistency; aggregate accepted trials into daily feature vectors.
3. Form personal baseline-normalised log ratios and optionally apply a declared temperature correction.
4. Estimate four assumed latent states jointly across calendar time using sparse weighted least squares, robust residual weighting and regularisation. Check whether the selected feature matrix is full rank before reporting numeric latent-state estimates.
5. Evaluate coverage, gaps, shape changes and robust slopes across complete 28-, 60-, 90- and 180-day windows. Withhold a directional result if the evidence is insufficient or inconsistent.
6. Keep an independent regional bone mineral density (BMD) scenario forecast, anchored to an external DXA baseline, separate from the vibration-response proxy.

The central inverse problem is y_d = A x_d + e_d, where x_d contains four dimensionless assumed state coordinates: mechanical response, soft tissue, contact and motor drift. The virtual default matrix has rank four and a reported unweighted condition number of approximately 3.13. The implementation uses Huber-style weighting and SciPy sparse LSMR. These are mathematical properties of the virtual model, not evidence that its states are physically observable in a person.

## Corrected numerical results

The 14 November 2026 technical specification reports 47 passing automated tests and a complete end-to-end demonstration. The corrected comparison covered 416 synthetic missions and 120 synthetic DXA site-level evaluations.

| Mission duration | Simulated runs | Paired numeric slopes | v3 MAE | v2 MAE |
|---|---:|---:|---:|---:|
| 150 days | 320 | 291 | 0.0410 | 0.0435 |
| 210 days | 96 | 86 | 0.0157 | 0.0152 |

Errors are expressed in **proxy points per 30 days**, not BMD. The paired comparison excludes 26 deliberately indistinguishable mimic runs and 13 other runs without usable paired slopes. The newer estimator has no uniform numerical advantage.

- Recognisable nuisance-only cases: 0 false directional calls in 156 selected virtual missions.
- Deliberately indistinguishable mechanical-response confound: 26 false declines in 26 cases.
- At zero simulated wearable-to-DXA coupling, none of the 24 site-level validation gates activated.

The optional learning module uses person-separated training, validation and held-out testing, comparing a ridge model with wearable inputs against an equally trained non-wearable model. Its activation decision uses validation subjects only.

## Principal limitation

An omitted nuisance with exactly the same observation signature as the mechanical-response component cannot be separated by adding samples or smoothing. The deliberate counterexample makes this identifiability limit visible. The model does not measure bone density, validated stiffness, or mineral content; the regional BMD forecast is independent of the vibration data. There is no validated hardware acquisition layer, clinical accuracy claim or medical deployment.

## Implementation and evidence

Python, NumPy, pandas, SciPy and scikit-learn. The original modules described in the specification are multisensor.py, longitudinal.py, mission_pipeline.py and longitudinal_dxa_calibration.py.

Source of the reported results: *VIBRA-BONE 3.2 Technical Specification*, 14 November 2026, especially sections 5–8 and 10–11. I have retained the original technical documents; the corrected code archive was located but its raw bytes were unavailable during this portfolio update. Consequently, the published numerical results are documented project evidence, not a fresh independent rerun. The full implementation is not represented as public source here.

A separate [runnable identifiability experiment](vibra-identifiability/) implements a weighted inverse of the documented virtual matrix and constructs indistinguishable synthetic histories. It is a new companion, not the original v3.2 implementation.
