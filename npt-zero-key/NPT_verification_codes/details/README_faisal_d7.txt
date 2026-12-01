Dimension-seven Choi certificates, November 26, 2026
===================================================
The two local input spaces are C^2 (flag) tensor C^7 (core).
Use the unnormalized maximally entangled vector Omega_14.
Define L(X) = Tr(X) I - (31/50) X^T and M(X) = Tr(X) I + (48/25) X.
The first local map sends input flag diagonal blocks 00,11 through L,M,
and the second through M,L. Both maps discard off-diagonal flag blocks.
The output normalized state is (10375 I - 1488 F)/497959.
For the canonical variant, add (1/100000) diag(X) to L. The normalized
output is (20750025 I - 2976000 F + 48 Delta)/995919561.
Both variants use the same rational D11 and Q12 diagram coefficients.

Run (Python 3, NumPy only):
  python verify_faisal_d7.py
  python verify_faisal_d7_canonical.py

The scripts verify all four Choi conditions using exact integer arithmetic.
The NPZ files store integer congruences for the positive-definiteness checks.
The optional --generate-witnesses flag regenerates these using SciPy, but
floating-point calculations do not determine whether a certificate passes.

The JSON uses pairings of 8 indices: row and column each ordered as
Alice input, Bob input, Alice output, Bob output. A diagram entry is the
product of Kronecker deltas for its four pairs. Both coefficient lists use
the common integer denominator. On matched flag sectors 00 and 11, D=J-Q
has diagonal blocks D11 and its party-swap conjugate, and off-diagonal
blocks -Q12 and -Q12^T. On the unmatched sectors 01 and 10, Q=0.
The verification checks signed-permutation parity representatives and exact
anchor annihilation. It adds U U^T to D on matched sectors, where U contains
anchor columns, and proves the resulting matrix strictly positive by an
integer congruence with strict diagonal dominance. J+Q and Q^Gamma_in are
checked directly on matched sectors. Unmatched blocks are trivial since Q=0.
These checks establish feasibility of the algebraic conditions, not an
external independent referee assessment of the operational theorem.
