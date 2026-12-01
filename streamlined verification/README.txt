NPT entanglement with zero distillable key in local dimensions three through seven
Essential verification files for the research note (v4)

START HERE
==========
Requires Python 3.10+ with NumPy and SciPy. From this directory:

    python -m pip install numpy scipy
    python verify.py 3

This checks the main two-qutrit result and its non-Werner partner.
To check all five dimensions and the ten states in the manuscript, run:

    python verify.py

You may also select dimensions, e.g. python verify.py 4 5 6 7.
Run with assertions enabled (do not use python -O). No optimization
software or MATLAB is needed. The wrapper runs checks sequentially, limiting BLAS threads to two by
default (override with environment variable NPT_THREADS). A fresh v4 run
of all five dimensions with --eigenvalues took about 35 seconds and used
about 462 MiB peak RSS on our Linux environment. Resource use may vary by
platform and library; the separate exact audits used about 2.36 GiB
(d=3) and 2.59 GiB (d=4), so allow several GB for those optional runs.

WHAT IS CHECKED
===============
For each dimension the local-map construction and a rational certificate
are checked. Writing D=J-Q, the four conditions are tested via
DU=0, D+UU^dagger > 0, 2J-D > 0, and (J-D)^Gamma_in > 0 on the
relevant reduced blocks; the remaining blocks follow analytically.
The note explains why these reductions suffice and why the four
conditions imply the four-effect coherence bound for all copy numbers
(Faisal, arXiv:2611.34921v1). Theorem 1 of the revised manuscript shows
that this bound also excludes private-bit distillation, regardless of
shield size. The zero-key conclusion follows by combining Faisal Lemma 5
with OpenAI Theorem 5.3 (September 27, 2026); the note also gives the
private-bit formulation and a sharper classical key gap.
For the current run logs, see audit_runs/ in the complete Overleaf archive.
The verifier checks the finite matrix conditions and exact state formulas,
not either analytical theorem. No additional numerical key-distillation
test or new certificate is required. The non-Werner examples use
Proposition 1 of the manuscript (closure of the certificate class), not
an assumption that zero distillable key is convex.

The exact rational Werner output is checked, as are the positive
separable additions that give the simpler Werner and canonical states
in the manuscript. In d=3,4 the script also checks the simpler Werner outputs
directly with the retuned maps. The canonical states in the manuscript follow
from the convexity and separable-noise argument in the note; they do not
need independent Q matrices or separate positivity calculations.

ONLY FOUR PYTHON FILES
======================
verify.py                 One entry point and rational state formulas.
verify_improvement.py     d=3,4: exact occupation counts and kernel,
                          positivity with rational roundoff bounds.
verify_tensor_square.py   d=5,6: exact integer Gram-form checks.
verify_faisal_d7.py       d=7: exact integer congruence checks.

The JSON files contain rational certificate coefficients. The NPZ file
contains integer congruence witnesses for d=7. See CERTIFICATE_FORMATS.txt
for the indexing conventions. The main entry point has been simplified
to remove legacy and redundant checks.

ARITHMETIC QUALIFICATION
========================
For d=3,4 the positivity tests use standard IEEE binary64 arithmetic
(round-to-nearest, no overflow or significant underflow) with explicit
rational error bounds. Standard GEMM must satisfy the componentwise bound
|fl(AB)-AB| <= gamma_n |A| |B| with gamma_n = n*u/(1-n*u), u = 2^-53,
and n the inner dimension (not a fast/approximate multiplication scheme
without this bound). The acceptance criterion is a strictly positive
margin after formation and factorization errors are subtracted. See
verify_improvement.py for the bounds. The d=5,6,7 certificate acceptance
uses integer arithmetic. None accepts a negative eigenvalue on the
basis of a numerical tolerance.

OPTIONAL CHECKS (not needed for the manuscript)
=======================================
The full historical verification archive retains the earlier d=3,4
integer verifiers, the separate d=7 dephasing perturbation example,
MATLAB sanity checks, data-format details, and other audit scripts.
In the full Overleaf archive, the additional integer-residual checks of
the simplified d=3,4 Werner examples are in ../exact_d3_d4_audit/; see
its README. They are also distributed as a separate optional archive. These are useful for scrutiny but are not part
of the required run. This lean package does not supersede or delete
that material. The historical d=5,6 dephasing tests are now opt-in:

    python verify.py 5 6 --dephasing

These are not needed for the canonical states in the paper. Optional
numerical estimates of minimum eigenvalues (not used for acceptance):

    python verify.py 3 4 --eigenvalues

The exact_d3_d4_audit folder certifies the simple-output maps, not the raw
Table I maps. For d=3,4 the two current parameter records and their exact
state coefficients are in map_parameters in each JSON; old data are
explicitly labeled historical. The rational pairing/defect coefficients
are unchanged. The historical folder retains the original files verbatim.

Generative AI assisted with the search and verification code. The
mathematical implication and symmetry reductions should be checked
against the note and Faisal's proof.
