Independent verification of Faisal's certificate and the qutrit extension
======================================================================
Attribution: Islam Faisal, Bound Entanglement with Negative Partial Transpose
Exists, arXiv:2611.34921v1 (2026). The general certificate and its operational
implication are Faisal's method. The qutrit example uses different, rectangular
local maps. This is research audit material, not peer review or a claim of
independent discovery of the original method.

Reproduction: Python 3, NumPy, SciPy, C++17 compiler. Run with assertions enabled
(no Python -O or C++ -DNDEBUG), on an ordinary little-endian IEEE binary64
machine, from optional_audit/ in the extracted archive:

  OPENBLAS_NUM_THREADS=1 python audit_faisal_all_blocks.py
  python prepare.py
  g++ -O3 -std=c++17 direct_counts.cpp -o direct_counts
  ./direct_counts
  OPENBLAS_NUM_THREADS=3 python audit_qutrit.py

The original d=8 test constructs the published Q from its 24 coefficients,
checks the exact anchor, verifies weight-block support, and tests every one of
708 blocks separately in each of the three PSD tests. It does not require the
permutation equivalence of those blocks.

The d=3 test starts with the rational diagram coefficients in the JSON file,
not the optimizer, the first verifier or the old count-matrix caches. The
core basis is indexed by occupations a,b and output labels x,y. We work in
weight (1,1,0) of Sym^12(Ubar) tensor Sym^12(U) tensor U tensor U. Each diagram
is a partial transpose of a permutation and hence intertwines this
representation. Every irrep of this representation has integral dominant
highest weight with sum 2. Such a highest weight dominates (1,1,0): its
largest coordinate is at least 1 and its smallest coordinate is at most 0.
A common determinant shift reduces the assertion that the balanced weight
occurs to the usual dominance/Kostka criterion for polynomial U(3) irreps.
Therefore this weight meets every irreducible type; positivity on it implies
positivity on the full representation, including multiplicity spaces. The
anchor is an intertwiner from U tensor U, and its weight space is spanned by
the two vectors with output 01 and 10. Thus its kernel can also be checked on
this weight. This is the same theoretical reduction as in the first verifier;
the independent implementation does not constitute a full unreduced matrix test.

For each entry, the C++ program fixes the output labels, removes paired input
indices forced by those labels, and enumerates colour counts on a 2x2 graph
of residual input bundles. Multinomial products give exact multiplicities.
The input transpose is evaluated by direct index exchange, rather than by
looking up transformed diagram coefficients. The Python script reconstructs J
from the occupation-number matrix elements of the physical one-particle
partial trace, checks the kernel, constructs the three positivity tests, and
contracts the local maps directly to recover the output. The C++ integer
bounds are checked in prepare.py. The PSD witness algorithm uses rounded
Cholesky proposals, verified via exact integer limbs and rational norm bounds.
Each binary64 dot product in that verification is exact because its integer
products and all intermediate sums have magnitude below 2^53. The acceptance
condition is a strictly positive rational margin, not a numerical eigenvalue.
The two implementations share the mathematical weight reduction and residual
positivity principle, but not the matrix-construction implementation. The
complete rational data and original documentation are also supplied.

The general operational implication has been reviewed analytically. In
particular C+S, C-S CP, S completely copositive, and agreement on the anchor
imply the same properties for every tensor power. The reversed block
positivity for decompositions u=v+w follows by applying S composed with
transpose to the transpose of a positive rank-one block matrix, replacing
its anchor blocks by C, adding the CP difference on the remaining diagonal,
and taking a block congruence. The local CP product structure is essential
for the simultaneous congruence normalization of the two pulled-back Alice
effects. This establishes the four-effect inequality. Even without the
sharper tensor amplification in Faisal's Lemma 5, the weaker inequality
bounds Bell coherence by sqrt(s r)+r, where s is the equal-bit population
and r the unequal-bit population. Positivity also gives Bell fidelity <= s.
A normalized output with s>0.9 has fidelity <= 1-s/2+sqrt(s(1-s)) <= 0.85;
otherwise fidelity <=0.9. Thus no separable filtering protocol on arbitrarily
many copies can approach a Bell pair. All these arguments apply to rectangular
local CP maps. No assumption of an NPT output is used in the implication.

The included audit_fresh.log and faisal_audit.log are results of actual runs.
This audit finds no gap in the argument. It is not external peer review;
independent scrutiny of the mathematical reduction and the code remains welcome.

Additional analytical audit: elementary balanced-weight lemma
------------------------------------------------------------
A convenient proof avoids any decomposition into irreducibles or Kostka
multiplicities. Let H be a finite-dimensional unitary representation of U(d)
whose torus weights are integral and all sum to 2. Every nonzero invariant
subspace W contains a nonzero torus-weight vector v. Let its weight be w.
If w_i-w_j>=2, the complexified Lie algebra generators E_ij,E_ji obey
E_ij^dagger=E_ji and [E_ij,E_ji]=E_ii-E_jj. Hence

  ||E_ji v||^2 - ||E_ij v||^2 = (w_i-w_j)||v||^2 > 0.

Thus E_ji v is a nonzero vector in W of weight w-e_i+e_j. This strictly
reduces the integer sum of squares of the weights. Repeat until all weights
differ by at most one. Since their sum is 2 (d>=3), the resulting weight is a
permutation of (1,1,0,...,0). A permutation unitary puts it in that order.
Apply this to a negative eigenspace of an invariant Hermitian matrix, which
is itself invariant. If the matrix is PSD on the balanced weight, there
can be no negative eigenspace anywhere. The same reasoning applies to
strict positivity, and to the image of an intertwiner for checking its
vanishing: if nonzero, its image contains a balanced-weight vector, whose
preimage may be chosen on the same weight by torus projection.

The flag reindexing and input transpose
---------------------------------------
Use physical flag order 00,01,10,11. Let P swap the two core input spaces
and let sigma denote conjugation by the output swap. Reindex matched sector
11 by P, but not sector 00. Then J on the two matched sectors is
 diag(Jc, sigma(Jc)), and D has blocks [D0,T; T^dag,sigma(D0)].
In physical coordinates Q's upper right block is -T P; the lower left is
-P T^dag. Partial transpose on ALL inputs (including BOTH flags) exchanges
these off-diagonal blocks. Reindex sector 00 by P after the partial
transpose; this gives upper right -P (T^dag)^{Gamma_in} P, as used by the
independent verifier. The upper-left block is P (Jc-D0)^{Gamma_in} P and
the lower-right block its output-swapped counterpart. The unmatched
flag sectors have Q=0 and D=J>0 before transpose. They make no contribution
to Q after input transpose. This justifies the matched-block tests without
assuming that the input transpose acts separately on each reindexed block.

Fresh audit: the C++ count generator was rebuilt and run on the supplied
JSON. Its binary result SHA-256 was
 e776ed96156c4294ede9fab245c75a7d692c28548a1ab67fc441f7ca0b58e813
The exact tests were rerun after adding explicit integer-range checks on
the coefficients and floating-point proposals before integer conversion.
See audit_fresh.log. The d=4 original exact verifier was also rerun (log
included), as were the d=5,6,7 original exact verifiers. For d=5,6 an
additional direct physical-basis floating-point cross-check passed (log
included; it is not the exact arithmetic acceptance test). No second
independent exact reconstruction of d=4,5,6,7 is claimed here.
