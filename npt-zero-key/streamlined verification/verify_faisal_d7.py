"""Exact certificate verification for a 7x7 Werner output from 14-dimensional input seeds.
Requires NumPy only for verification. Stored integer congruences are checked
using arbitrary-precision Python integers. Optional --generate-witnesses uses SciPy
to propose congruences, but acceptance is exact. Run next to the JSON and NPZ files.
"""
from pathlib import Path
import json, itertools, numpy as np
import sys
GENERATE = "--generate-witnesses" in sys.argv
if GENERATE:
    from scipy.linalg import cholesky, solve_triangular
    witnesses = {}
else:
    witnesses = np.load(Path(__file__).with_name("faisal_d7_congruences.npz"), allow_pickle=False)

z=json.loads(Path(__file__).with_name('faisal_d7_flag_certificate.json').read_text())
d=int(z['d']); den=int(z['denominator']); pairs=z['pairings']; dc=z['D11']; tc=z['Q12']
assert d==7 and den%1250==0
assert len(pairs)==105 and len(dc)==len(tc)==105
assert sum(abs(c) for c in dc)+sum(abs(c) for c in tc)+1000*den < 2**62  # conservative bound on all int64 entry construction intermediates
assert len({tuple(sorted(tuple(sorted(p)) for p in pair)) for pair in pairs})==105
for pair in pairs: assert sorted(i for p in pair for i in p)==list(range(8))
# Core indices are (Alice input, Bob input, Alice output, Bob output).
# Both matched flags 00 and 11 share the same core indices.
def eval_diagrams(a,b,coeffs):
    xs=[a[...,i] for i in range(4)]+[b[...,i] for i in range(4)]
    out=np.zeros(np.broadcast_shapes(a.shape[:-1],b.shape[:-1]),dtype=np.int64)
    # This bound ensures that the exact sum of int64 coefficients never overflows.
    assert sum(abs(c) for c in coeffs)<2**63
    for pair,c in zip(pairs,coeffs):
        if c:
            m=True
            for i,j in pair: m=m&(xs[i]==xs[j])
            out+=c*m
    return out

def joint(a,b,which):
    # Historical code labels: L = manuscript M (transpose type),
    # M = manuscript L (ordinary type). In sector 00 code uses LM.
    # Choi L = I - (31/50)F, M = I + (48/25)Omega.
    def loc(i,o,typ):
        I=(a[...,i]==b[...,i])&(a[...,o]==b[...,o])
        if typ=='L':
            F=(a[...,i]==b[...,o])&(a[...,o]==b[...,i]);return 50*I.astype(np.int64)-31*F
        O=(a[...,i]==a[...,o])&(b[...,i]==b[...,o]);return 25*I.astype(np.int64)+48*O
    return (den//1250)*loc(0,2,which[0])*loc(1,3,which[1])

sw=[1,0,3,2]
def DD(a,b):return eval_diagrams(a,b,dc)
def TT(a,b):return eval_diagrams(a,b,tc)
def core_q(a,b,fr,fc):
    if fr==fc==0: return joint(a,b,'LM')-DD(a,b)
    if fr==fc==1: return joint(a,b,'ML')-DD(a[...,sw],b[...,sw])
    if fr==0: return TT(a,b)
    return TT(b,a)

def assert_pd(A,key):
    assert np.array_equal(A,A.T)
    # Propose inverse-Cholesky congruence. Acceptance depends only on exact integer arithmetic.
    scale=10**6
    if GENERATE:
        L=cholesky(A.astype(float)/den,lower=True)
        B=solve_triangular(L,np.eye(len(A)),lower=True)
        witnesses[key]=np.rint(B*scale).astype(np.int64)
    Bi=witnesses[key].astype(object)
    assert Bi.shape == A.shape
    C=Bi@A.astype(object)@Bi.T
    margins=[C[i,i]-sum(abs(C[i,j]) for j in range(len(C)) if j!=i) for i in range(len(C))]
    assert min(margins)>0, 'Exact congruence failed diagonal dominance'
    return float(min(margins)/(den*scale**2))

# The matrices are invariant under the same signed permutation on all core indices.
# Sign parity decomposes them into blocks; coordinate permutations identify all blocks
# of equal parity support size. Four core factors give sizes 0, 2, 4 only.
for h in [0,2,4]:
    t=np.array([v for v in itertools.product(range(d),repeat=4)
                if tuple(np.flatnonzero(np.bincount(v,minlength=d)%2))==tuple(range(h))],dtype=np.int64)
    n=len(t); a=t[:,None,:];b=t[None,:,:]
    zero=np.zeros((n,n),dtype=np.int64)
    J=np.block([[joint(a,b,'LM'),zero],[zero,joint(a,b,'ML')]])
    Q=np.block([[core_q(a,b,0,0),core_q(a,b,0,1)],[core_q(a,b,1,0),core_q(a,b,1,1)]])
    assert np.array_equal(Q,Q.T)
    D=J-Q
    # Input transpose swaps BOTH flag inputs and both core input indices,
    # but leaves both output indices unchanged.
    aa,bb=np.broadcast_arrays(a,b); a_pt=aa.copy();b_pt=bb.copy();a_pt[...,:2]=bb[...,:2];b_pt[...,:2]=aa[...,:2]
    Qpt=np.block([[core_q(a_pt,b_pt,0,0),core_q(a_pt,b_pt,1,0)],
                  [core_q(a_pt,b_pt,0,1),core_q(a_pt,b_pt,1,1)]])
    # Anchor columns: sum over core i=j and over both matched flag sectors, at fixed outputs.
    out_pairs=sorted({tuple(v[2:]) for v in t if v[0]==v[1]})
    U0=np.column_stack([(t[:,0]==t[:,1])&(t[:,2]==i)&(t[:,3]==j) for i,j in out_pairs]).astype(np.int64) if out_pairs else np.zeros((n,0),dtype=np.int64)
    U=np.concatenate([U0,U0],axis=0)
    assert np.all(D.astype(object)@U.astype(object)==0),'anchor equation failed'
    # D is PSD iff positive on anchor complement; adding U U^T verifies strict positivity there.
    K=U@U.T
    A=D+den*K
    assert max(abs(A).max(),abs(2*J-D).max(),abs(Qpt).max())<2**62
    print('parity',h,'core block',n,'anchor dimension',U.shape[1],flush=True)
    for name,H in [('D + anchor',A),('J+Q',2*J-D),('Q^Gamma_in',Qpt)]:
        print(name,'exact congruence DD margin (scaled):',assert_pd(H,f"h{h}_{name}"),flush=True)
# The unmatched 01,10 blocks have Q=0; J there is J_L tensor J_L or J_M tensor J_M, both positive.
# The local Choi matrices J_L and J_M are strictly positive by their explicit coefficients.
# Output: 2*((7-31/50+48/25) I - (31/50)*(48/25) F)
# Normalize: (10375 I - 1488 F)/(49*10375-7*1488) = (10375 I - 1488 F)/497959.
assert 10375-7*1488==-41
assert 49*10375-7*1488==497959
if GENERATE:
    np.savez_compressed(Path(__file__).with_name("faisal_d7_congruences.npz"), **witnesses)
print('PASS: all four Faisal conditions hold exactly; output NPT eigenvalue = -41/497959.')
