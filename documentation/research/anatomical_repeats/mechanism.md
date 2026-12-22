# Mechanism diagnostic after primary results

22 December 2026 UTC. We have seen both primary panels. The T1 plus QSM center error increased from 0.902 to 1.250 mm. With an exact manual starting region, joint adjustment moved the center 1.204 mm. The primary tests stand unchanged. This explanatory exercise is exploratory, without a new validation claim.

## Simulated intervention

Test whether the method mistakes heterogeneous neighboring diffusion responses for a misplaced boundary. Use the identical 100 cases, both sides and visits, all three signal states, main T1 plus QSM and exact manual starts. Keep the same acquisition parameters, windows, residual perturbations and noise, including the T1 window in noise indexing. Reproduce the original observations. Cross two switches in the renderer only.

- Retain the curved tract response or replace it by the neighboring non-tract tissue response on the same side of the local intensity split.
- Retain the ±6% variation in tensor eigenvalues or remove it from all compartments. Keep the distribution of fractions and tissue orientations unchanged.

Require exact baseline reproduction of the registered full condition before interpreting contrasts. Summarize joint and unadjusted separation by median person-level center error, fraction error and response to neighbor-only change. Report paired joint losses in the original condition minus each simplified condition with descriptive 95% bootstrap intervals as in the main plan. A clear fall in displacement when removing the tract would implicate this particular unmodeled spatial variation under simulation. It cannot identify tissue types in human scans.

## Real observations

Use the same fixed visits and recalculate the two spatial updates per side. Check the stored joint results. Count the proportions reaching each cap (translation 1.25 mm and size 10%, within 1e−10) and the median norm of the difference between the two translation estimates over all observed side-visits. Count near-zero (≤0.00001) and near-one (≥0.99999) fitted fractions. No exclusions or retuning. Cap counts and agreement of folds cannot establish direction or correctness in people.
