Additional exact-arithmetic audit for the simplified Werner examples
28 November 2026; documentation updated for v4, 29 November 2026

Files verify_exact_qutrit.py and verify_exact_ququart.py adapt the historical
verify_d3_k12.py and verify_d4_k7.py in the uploaded Overleaf ZIP. The rational
D and T coefficients are unchanged. Only b,c are retuned to the simplified
Werner states in the manuscript, the output fractions are checked against those
states, and tests specific to the old outputs have been removed. Both
verifiers also check symmetry of the fixed-point matrix before certification.

The tests below cover only the simplified Werner maps in Table II, not
the raw Table I parameters. The current JSONs label both map pairs in
map_parameters; the old parameter/positivity fields are archival only.
The defect coefficients and basis are unchanged.

Run with Python 3 and NumPy/SciPy, assertions enabled (no -O):
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python verify_exact_qutrit.py
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python verify_exact_ququart.py

The positivity acceptance checks use exact rational arithmetic on integer
count matrices and dyadic witnesses. Cholesky factors and approximate inverses
are numerical proposals only. Integer matrix products are split into signed
base-2^15 limbs and computed in binary64 with an explicit bound ensuring
all products and all partial sums are exact integers below 2^53. They are
then recombined using arbitrary-precision Python integers. Thus the check
assumes ordinary exact small-integer binary64 arithmetic, not a numerical
eigenvalue tolerance. Printed bounds are decimal approximations to exact
rational comparisons. The bounds refer to dyadically rescaled matrices.

Fresh v4 runs took about 35 and 25 seconds, with peak RSS about 2.36
and 2.59 GiB respectively. Allow several GB of RAM for these optional
checks; the streamlined verifier is much smaller. The fresh execution
logs v4_exact_d3.log and v4_exact_d4.log are in THIS directory in both
the standalone archive and the full Overleaf package (also duplicated
in audit_runs/ in the full package for convenient reference).
The historical_logs/ folder contains the old audit.log and ququart.log
(prior JSON layout), and higher_dimensions.log (old streamlined d=5,6,7
run, including dephasing tests by default). They are provenance only.

This supplements rather than replaces the original archive. It does not
independently reconstruct every representation-theoretic step or establish
the analytical all-copy theorem; those are separate mathematical arguments.
The canonical examples follow by the existing separable-addition argument.
Theorem 1 of the revised manuscript gives a private-bit formulation of
zero distillable key from the same finite conditions. The operational
implication combines Faisal Lemma 5 and OpenAI Theorem 5.3. These scripts
do not test that analytical theorem.
