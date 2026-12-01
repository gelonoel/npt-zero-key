Improved dimension-three and dimension-four examples
=====================================================
These are extensions of Islam Faisal's Choi-certificate method,
"Bound Entanglement with Negative Partial Transpose Exists",
arXiv:2611.34921v1. The all-copy operational implication is Faisal's.

Run with Python 3, NumPy and SciPy (assertions enabled):
  python verify_improvement.py 3
  python verify_improvement.py 4

The script rebuilds the balanced-weight matrix entries using exact
integer occupation counts and the ORIGINAL rational defect coefficients.
It verifies the exact anchor condition, diagram entry bounds and direct
physical Choi identities. It tests D+UU^dagger, 2J-D, and Q input PT.
The latter two tests are repeated for two pairs of map parameters.
No optimizer or external matrices are needed. The original exact-integer
verifiers are included and can be run via verify.py --original;
those scripts do NOT check the new parameters.

The new positivity test uses binary64 arithmetic with explicit error
bounds computed as rational numbers. It assumes ordinary IEEE round-to-
nearest binary64 scalar and dot-product operations, with no overflow or
significant underflow. The exact count bound ensures each normalized
diagram entry has absolute value <=1. For each row of a balanced block,
the matrix formation error is bounded using gamma_(N+20) times the sum
of the absolute rational diagram coefficients and the block dimension,
where N is the number of diagrams and gamma_j=j*u/(1-j*u), u=2^-53.
The additional 20 operations cover coefficient conversion, products,
occupation normalization and the final combinations. Cholesky and
triangular inversion propose factors only; their residuals are bounded
using the same standard matrix-multiplication roundoff estimate.
The reported lower eigenvalue bound for the factor product must exceed
both formation and factorization error bounds. No tolerance-based
acceptance of a small negative eigenvalue is used.

The original full arbitrary-precision integer verification route for
the NEW parameters was not completed in the current environment because
of memory/time limits; the roundoff-bounded route above was executed
successfully in both dimensions. The independent original certificate
checks and the representation-theoretic balanced-weight justification
are unchanged. See the main unified note for their derivation.

Map convention: A_k(X)=Tr_{2,...,k}(V X V^dagger), where V embeds
Sym^k(C^d) in the k-fold tensor power. L(X)=Tr(X)I+c A_k(X),
M(X)=Tr(X)I+b A_k(X)^T. d=3 uses swapped correlated flags (k=12),
d=4 uses a single sector (k=7). The rational defect D is identical to
that of the original examples in both cases. Q=J-D changes.

Simpler direct Werner outputs:
  d=3: b=-1080/1109, c=11235000/754973,
       rho=(187499 I-62500 F)/1499991, min PT=-1/1499991.
  d=4: b=-889/922, c=118957500/14788603,
       rho=(33999 I-8500 F)/509984, min PT=-1/509984.
By closure under adding separable states, these imply canonical outputs:
  d=3: (374998 I-125000 F+Delta)/2999985,
       min PT=-1/2999985.
  d=4: (67998 I-17000 F+Delta)/1019972,
       min PT=-1/1019972.
Here F is swap and Delta=sum_i |ii><ii|.
These simple canonical states follow from the closure proposition,
not from new direct dephasing-perturbation tests.

Slightly deeper Werner outputs with simpler map parameters:
  d=3: b=-1080/1109, c=42010/2823,
       rho=(42534896 I-14178375 F)/340278939,
       min PT=-229/340278939.
  d=4: b=-889/922, c=6049/752,
       rho=(33800792 I-8450453 F)/507010860,
       min PT=-17/8450181.

The included improved_d3_current.log and improved_d4_current.log record
actual executions through verify.py.
No global optimization over maps or certificates has been established.
