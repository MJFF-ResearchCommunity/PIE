# Preflight correction to repeat control precision

22 December 2026 UTC. The initial scan run stopped at the first panel's control digest before writing a result file, computing the human summary or starting the simulation. The earlier measurements were already known. No new candidate endpoint was examined. The control check remains mandatory.

The integration converted the local median baseline from NumPy float32 to a Python float before passing it to the previous control. This changed the arithmetic of the pre-existing noise-scale calculation. A control-only check on three visits in each panel showed that the old driver reproduced the saved measurements. The conversion changed the earlier joint model's offsets by less than 10⁻⁹ mm on those visits. Preserve the original scalar type at the control call, add an exact regression check and rerun both full panels. No changes to the detection rules, candidate algorithm, outcomes, comparisons or eligibility.
