Dimension-three and dimension-four Choi certificates
Research verification data, 26 November 2026

Attribution and scope
---------------------
The undistillability implication used here is the certificate mechanism of
Islam Faisal, "Bound Entanglement with Negative Partial Transpose Exists",
arXiv:2611.34921v1 (2026), https://arxiv.org/abs/2611.34921v1.
These constructions are extensions of Faisal's method, not a new independent
criterion for undistillability. The rational matrix conditions have been
verified; the operational implication remains subject to independent review
of Faisal's argument and its rectangular-map generalization. The canonical
family is also discussed in Tabia, Chen and Hsieh, arXiv:2608.08836.

Reproduction
------------
Python 3, NumPy, SciPy. No SDP solver or optimizer is required. Keep each
JSON certificate beside its verifier. Run in a standard IEEE binary64
NumPy/SciPy environment, with Python assertions ENABLED (do not use -O):

  python verify_d4_k7.py
  python verify_d3_k12.py

The qutrit verifier also accepts a single test index (0, 1, or 2), for
D+Kflag, 2J-D, and Q^PT respectively. The JSON files contain all rational
coefficients. The small *_pd_*.json files record exact lower/error bounds
from the verification. A rerun recomputes the dyadic Cholesky witnesses,
and does not trust the recorded bounds or use a floating-point eigenvalue
threshold for acceptance. Several GB of RAM may be needed for the sparse
integer count matrices. NumPy binary64 BLAS is used only for exact
integer-limb dot products, as explained below, besides proposing witnesses.

Local maps
----------
Let V be the normalized real occupation-basis isometry from
Sym^k(C^d), dimension r=binom(d+k-1,k), into (C^d)^tensor k. Let
A(X)=Tr_{2,...,k}(V X V^dagger). The two CP maps are

  L(X)=Tr(X) I + c A(X),
  M(X)=Tr(X) I + b A(X)^T.

The Choi matrix of A is the compression of an unnormalized maximally
entangled projector on an input tensor leg and the output. The Choi
matrix of X -> A(X)^T is the compression of a swap. Since c>0 and
-1<b<0, both local Choi matrices are positive definite.

For d=4, k=7, r=120, b=-120527/125000, c=4021553/500000.
Use the unnormalized seed Omega_r=sum_i |ii> and L tensor M.

For d=3, k=12, r=91, b=-486927/500000, c=1860069/125000.
Use two correlated input sectors, so each local input has dimension 2r=182:

  Lhat(X)=L(X00)+M(X11),
  Mhat(X)=M(X00)+L(X11).

The seed is (|00>+|11>) tensor Omega_r, i.e. Omega_{2r} in grouped order.

Set h=r/d, t0=r(k+d)/(k*d*(d+1)), a0=(h-t0)/d. The unnormalized output
of L tensor M is a I + t F, with

  a=r+h*(b+c)+b*c*a0,    t=b*c*t0.

The swapped sector contributes the same operator. Normalize by d^2*a+d*t.
The verifier independently computes h and t0 from occupation-number sums.

Exact Werner states:
  d=4: (21326837564414 I - 5331762902741 F)/319902349419660
       min PT eigenvalue = -7134885/10663411647322.
  d=3: (1509525851941 I - 503176565535 F)/12076202970864
       min PT eigenvalue = -480583/1509525371358.

Diagram conventions
-------------------
Each core has N=2k+2 tensor legs, in order A-input(k), B-input(k),
A-output, B-output. A basis diagram is a pairing of the 2N row and
column legs obtained from a permutation matrix by partial transpose
on the first k input legs. A pairing means a product of Kronecker
symbols equating its paired indices. Compress on the symmetric input
spaces. The JSON explicitly lists the pairings, in zero-based order.
Permuting legs within the symmetric groups before or after compression
has no effect. The contingency-table key in the verifier identifies
these equivalent compressed diagrams. The diagrams need not be linearly
independent; the actual matrices are reconstructed from the coefficients.

Let Jc=J_L tensor J_M (reordered into core order), K=|Omega_r><Omega_r|
tensor I. Let sigma(X) be conjugation by the output swap, and theta(X)
be partial transpose on all input legs followed by conjugation by the
swap of the two input systems. The input swap restores the common
covariance representation after input partial transpose.

For d=4, the JSON gives D=Jc-Q. Verify D K=0, D+K>0, 2Jc-D>0,
and theta(Jc-D)>0. This proves D>=0 and the four original conditions.

For d=3, reorder the core input systems in matched sector 11 by the
input swap. Both matched sectors then carry the same covariance.
In these coordinates the joint J is diag(Jc,sigma(Jc)) and the JSON
specifies the two core matrices D0 and T0 of the defect:

  Dmatched = [ D0       T0       ]
             [ T0^dag   sigma(D0)] .

D0 is Hermitian and T0^dag=sigma(T0). The kernel equation reduces to
(D0+T0)K=0; the other block equation follows by the output swap.
Kflag has K in all four matched blocks. Test Dmatched+Kflag>0 and
2Jmatched-Dmatched>0. For the input-transposed Q, reindex sector 00
by the input swap (sector 11 now already has the common covariance).
The blocks to test are:

  [ theta(Jc-D0)    -theta(T0^dag)          ]
  [ -theta(T0)       theta(sigma(Jc-D0))    ] .

The flag-sector transpose exchanges the off-diagonal blocks. This is
why the adjoint is on the upper-right block. The unmatched sectors 01,
10 have Q=0; their J blocks are tensor products of positive local Choi
matrices and the kernel equation imposes no condition there.

Balanced weight reduction
-------------------------
The compressed diagrams commute with the U(d) representation
Sym^k(Ubar) tensor Sym^k(U) tensor U tensor U. In the occupation basis,
the weight of |a,b,x,y> is -a+b+e_x+e_y and its coordinates sum to 2.
Every irreducible subrepresentation contains weight (1,1,0,...,0):
its dominant integral highest weight has sum 2 and dominates this
balanced weight. After a determinant shift to a polynomial representation,
this is the usual dominance criterion for nonzero Kostka numbers.
Consequently positivity of an invariant matrix is equivalent to positivity
on this weight space. The same holds in a direct sum of two copies of
this representation. The dimensions checked are 1304 (d=4) and
2*716=1432 (d=3). The anchor subspace carries U tensor U, whose two
irreducible summands both contain the balanced weight. Its two weight
vectors (output 01 and 10) therefore suffice for checking the kernel.

Exact verification method
-------------------------
A compressed diagram has entries equal to integer counts times the real
normalization of each row and column. A row with occupations a,b has
normalization n_i=1/sqrt(mult(a)mult(b)), where mult(a)=k!/prod a_j!.
The verifier counts the assignments to the paired indices using grouped
multinomial counts; the resulting count matrix C is an integer matrix.
The rational linear combinations are exact. Kernel equations are checked
by integer multiplication, after clearing the occupation denominators.

For positivity, replace the normalization by a dyadic diagonal scaling S
with 0<S_ii<=n_i. This is an exact invertible congruence. For the rational
matrix A=S C S (including the rational coefficients in C), round 2^t A
entrywise using integer division to get an integer matrix T. The error
in operator norm is bounded by m/2^(t+1), with m the test dimension.
A floating-point Cholesky factor and its inverse only propose rounded
dyadic matrices L and W. With E=W L-I, exact integer arithmetic verifies
||E||_1<1 and ||E||_infty<1 and gives

  lambda_min(L L^T) >= (1-||E||_1)(1-||E||_infty)
                       / (||W||_1 ||W||_infty).

The exact maximum absolute row sum of L L^T - T/2^t, plus the rounding
bound, must be strictly smaller than this lower bound. Each matrix
product is computed as a sum of signed 15-bit integer limbs. Products
and all partial sums in an individual binary64 dot product are integers
of magnitude at most m*(2^15-1)^2 < 2^53, hence exactly representable.
The limbs are recombined in arbitrary-precision Python integers.
This is an exact residual proof, not an approximate eigensolver decision.
Since n_i/S_ii>=1, the resulting positive lower bound also applies to
the physically normalized weight matrix, and therefore to the invariant
operator on its full space. D+K (or D+Kflag) and the exact kernel imply D>=0.

Non-Werner canonical examples
-----------------------------
Perturb M by delta D_dephase o A, with delta=1e-8 for d=4 and 1e-9 for d=3.
This changes the output coefficients to
  a'=a+delta*(h+c*a0), t'=t, z'=delta*c*t0,
so the state is proportional to a'I+t'F+z'Delta.
The perturbation is CP. Retain the original matched-sector defect D,
set Q'=J'-D, and in unmatched flag sectors retain Q'=0. The PT of the
matched change in J has norm at most delta*(1+c): the input PT of the
Choi matrix of L has norm <=1+c, and the dephased partial-trace Choi
matrix has input-PT norm <=1. The exact positive lower bounds in the
verifiers exceed this norm. All four conditions remain valid.

  d=4 canonical:
  (17061470093160518 I -4265410322192800 F +44237083 Delta)
  /255921880378745420,
  min PT eigenvalue = -171151373599/255921880378745420.

  d=3 canonical:
  (27171465343758253 I -9057178179630000 F +9300345 Delta)
  /217371653582835312,
  min PT eigenvalue = -34592915701/108685826791417656.

The exact data establish the four certificate conditions. The claim
of all-copy undistillability is conditional on the mathematical validity
of Faisal's general argument. Independent review of the proof,
representation-theoretic reduction, code and coefficient data is encouraged.
