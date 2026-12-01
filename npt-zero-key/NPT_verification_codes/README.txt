NPT bound entanglement in local dimensions three through seven
Supplement to the working note, 27 November 2026

START HERE
==========
The undistillability criterion and all-copy argument are due to Islam
Faisal, arXiv:2611.34921v1. This package checks the extensions in the
accompanying note. No SDP solver is required.

Requirements: Python 3.10 or later, NumPy and SciPy. From this folder:

    python -m pip install numpy scipy
    python verify.py 3

This checks the improved two-qutrit certificate (m=62500). Dimension 4
uses m=8500. The earlier exact-integer cases can be checked with:

    python verify.py --original 3 4
For all dimensions, use:

    python verify.py

For a subset, e.g.:

    python verify.py 4 5 6 7

Do not use Python -O; assertions are part of the certificate tests.
The d=3 and d=4 checks may need several GB of RAM. They reconstruct
the required integer matrices from compact JSON data; no optimizer or
count-matrix cache is needed. The d=7 checks use the supplied integer
congruence witnesses (NPZ files). Floating-point Cholesky factors are only proposals. For the improved
d=3,4 cases, exact integer counts and anchor checks are followed by
rational bounds on binary64 formation and factorization errors. See
details/README_improved_d3_d4.txt. The earlier d=3,4 and d=5,6,7 checks
use exact integer residual or elimination tests. None uses a tolerance
for accepting a negative eigenvalue. The wrapper checks the rational additions giving
the simpler states printed in the note after verifying the originals.

WHAT IS INCLUDED
================
* verify.py: single entry point. The underlying Python verifier files
  retain the original arithmetic routines rather than rewriting them.
  JSON and NPZ files contain certificate data.
* check_npt_matlab2017b.m: optional numerical consistency check without
  rational certificate data. In MATLAB R2017b, run
  out = check_npt_matlab2017b(3,100,0,8,12345);
  The optional sixth argument 'original' restores the earlier map
  parameters for d=3,4. The existing logs are for those earlier maps;
  the updated MATLAB code has not been executed in MATLAB here.
  New canonical d=3,4 checks include the separable diagonal addition
  as extra one-dimensional input sectors.
  These tests cover sampled output directions, not all copies. The
  reported logs are in details/matlab_qutrit_run.txt and
  details/matlab_d4_d7_run.txt.
* details/: data conventions and selected earlier run logs.
* optional_audit/: second reconstruction of the original qutrit matrix in Python/C++ and
  independent reconstruction of Faisal's d=8 certificate. NOT needed
  for verify.py. See its README for reproducing the separate audit.
  A C++17 compiler is needed only for this second reconstruction.

Scope: these tests check finite matrix conditions. All-copy
undistillability uses Faisal's analytical proof, with rectangular maps
as explained in the note. Independent scrutiny of the argument and
reductions is welcome. Generative AI assisted with search and code.
