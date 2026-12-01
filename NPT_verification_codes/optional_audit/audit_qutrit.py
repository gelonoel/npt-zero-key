"""Independent entrywise rational audit of the qutrit certificate. Run prepare.py and direct_counts first."""
import numpy as np, itertools, math, json, scipy.linalg as la
from pathlib import Path
from fractions import Fraction as F
p=json.loads(Path('../d3_k12_flag_certificate.json').read_text());k=12;d=3;den=p['denominator'];b=F(p['b']);c=F(p['c']); assert -1<b<0<c
occ=[tuple(t.count(i) for i in range(3)) for t in itertools.combinations_with_replacement(range(3),k)]
mult={a:math.factorial(k)//math.prod(math.factorial(i) for i in a) for a in occ}
rows=[(a,b,x,y) for a,b,x,y in itertools.product(occ,occ,range(3),range(3)) if tuple(-a[i]+b[i]+(x==i)+(y==i) for i in range(3))==(1,1,0)]
m=len(rows);assert m==716
raw=np.fromfile('direct_counts.bin',dtype='<u8').reshape(m,m,4,2)
C=raw[:,:,:,0].astype(object)+raw[:,:,:,1].view('<i8').astype(object)*2**64
D,T,Dp,Tp=(C[:,:,i] for i in range(4));del raw
assert np.array_equal(D,D.T) and np.array_equal(Dp,Dp.T)
ix={r:i for i,r in enumerate(rows)};sw=np.array([ix[a,b,y,x] for a,b,x,y in rows]);assert np.array_equal(T.T,T[np.ix_(sw,sw)])
# Direct evaluation of the local Choi matrices, from the one-particle partial trace formula.
# Unnormalized occupation basis: <a,x|J_A|a',x'> = mult(a') a'_{x'}/k if a=a'-e_{x'}+e_x.
def A(a,x,z,y):
 if z[y]==0 or any(a[i]!=z[i]-(i==y)+(i==x) for i in range(3)):return 0
 v=mult[z]*z[y];assert v%k==0;return v//k
# Precompute local entries with exact common denominator, including identity term.
li=list(itertools.product(occ,range(3)));li_ix={r:i for i,r in enumerate(li)}
L=np.zeros((len(li),len(li)),dtype=np.int64);M=L.copy();cl=c.denominator;bm=b.denominator
for i,(a,x) in enumerate(li):
 for j,(z,y) in enumerate(li):
  id0=mult[a] if i==j else 0
  L[i,j]=cl*id0+c.numerator*A(a,x,z,y);M[i,j]=bm*id0+b.numerator*A(a,y,z,x)
assert np.array_equal(L,L.T) and np.array_equal(M,M.T)
newden=math.lcm(den,cl*bm);facden=newden//den;D,T,Dp,Tp=(a*facden for a in (D,T,Dp,Tp));den=newden;f=den//(cl*bm)
# Entries after input PT and input swap: row input (b',a'), column input (b,a).
J=np.empty((m,m),dtype=object);Jp=J.copy()
for i,(a,h,x,y) in enumerate(rows):
 for j,(z,g,v,w) in enumerate(rows):
  J[i,j]=int(L[li_ix[a,x],li_ix[z,v]])*int(M[li_ix[h,y],li_ix[g,w]])*f
  Jp[i,j]=int(L[li_ix[g,x],li_ix[h,v]])*int(M[li_ix[z,y],li_ix[a,w]])*f
assert np.array_equal(J,J.T) and np.array_equal(Jp,Jp.T)
# Direct anchor action, accounting for occupation normalization.
q=math.lcm(*mult.values());U=np.zeros((m,2),dtype=object)
for i,(a,h,x,y) in enumerate(rows):
 if a==h and (x,y) in [(0,1),(1,0)]:U[i,x]=q//mult[a]
assert not np.any((D+T)@U);print('Direct exact kernel and Hermiticity PASS',flush=True)
# Add the anchor projector (integer numerator in the unnormalized basis).
v=np.array([mult[a] if a==h else 0 for a,h,x,y in rows],dtype=object);xy=np.array([3*x+y for a,h,x,y in rows]);K=v[:,None]*v[None,:]*(xy[:,None]==xy[None,:])*den
# Independent scaling, chosen from integer bit length, <= physical normalization.
e=np.array([(mult[a]*mult[h]-1).bit_length()+1 for a,h,x,y in rows])//2
assert all((1<<int(2*i))>=mult[a]*mult[h] for i,(a,h,x,y) in zip(e,rows))
# Round a rational entry by exact division, then prove the rounded matrix PD.
scale=48
fac=np.array([1<<int(scale//2-i) for i in e],dtype=object)
assert scale//2>=e.max()
def round_core(A):
 B=A*fac[:,None]*fac[None,:];R=(2*B+den)//(2*den);assert max(map(abs,R.flat))<2**62;return R.astype(np.int64)
# Exact matmul via signed radix 2^20; 1432 terms < 2^51. Arbitrary precision recombination.
def exact_dot(A,B):
 base=1<<20; assert A.shape[1]*(base-1)**2<2**53
 def limbs(X):
  assert np.max(np.abs(X))<2**62
  Y=np.abs(X);s=np.sign(X);out=[]
  while Y.any():out.append(((Y%base)*s).astype(float));Y//=base
  return out
 a=limbs(A);b=limbs(B);R=np.zeros((A.shape[0],B.shape[1]),dtype=object)
 for i,x in enumerate(a):
  for j,y in enumerate(b):
   z=x@y;assert np.all(z==np.rint(z));assert np.max(np.abs(z))<=A.shape[1]*(base-1)**2
   R+=z.astype(np.int64).astype(object)*(base**(i+j))
 return R
# Factorization residual and inverse residual: independent arithmetic implementation.
def check(A,B,name):
 a=round_core(A);b=round_core(B);assert np.array_equal(a,a.T);H=np.block([[a,b],[b.T,a[np.ix_(sw,sw)]]]);n=len(H)
 L=la.cholesky(H.astype(float)/2**scale,lower=True);q=40;s=1<<q
 Xf=np.rint(L*s);assert np.all(np.isfinite(Xf)) and np.max(np.abs(Xf))<2**62;X=Xf.astype(np.int64)
 Wf=np.rint(la.solve_triangular(X.astype(float)/s,np.eye(n),lower=True)*s);assert np.all(np.isfinite(Wf)) and np.max(np.abs(Wf))<2**62;W=Wf.astype(np.int64)
 E=exact_dot(W,X);E[np.diag_indices(n)]-=s*s
 e1=max(np.abs(E).sum(0));ei=max(np.abs(E).sum(1));assert max(e1,ei)<s*s
 w1=int(np.abs(W).astype(object).sum(0).max());wi=int(np.abs(W).astype(object).sum(1).max())
 lb=F((s*s-e1)*(s*s-ei),s*s*w1*wi)
 res=exact_dot(X,X.T)-H.astype(object)*2**(2*q-scale)
 err=F(int(np.abs(res).sum(1).max()),s*s)+F(n,2**(scale+1));assert lb>err
 print(name,'exact PASS, certified margin',float(lb-err),'(lower',float(lb),'error',float(err),')',flush=True)
 return lb-err
check(D+K,T+K,'D+Kflag');check(2*J-D,-T,'2J-D');margin=check(Jp-Dp,-Tp.T,'Q input transpose')
assert F(1,10**9)*(1+c)<margin
# Independently contract the physical local maps using an ordinary trace, without the invariant formula.
# R_{xy,zw}=sum_{i,j} L(E_ij)_{xz} M(E_ij)_{yw}.
R=np.zeros((9,9),dtype=object)
for x,y,z,w in itertools.product(range(3),repeat=4):
 r=F(0)
 for a,g in itertools.product(occ,repeat=2):
  u=int(L[li_ix[a,x],li_ix[g,z]]);v=int(M[li_ix[a,y],li_ix[g,w]])
  if u and v:r+=F(u*v,cl*bm*mult[a]*mult[g])
 R[3*x+y,3*z+w]=r
norm=sum(R[i,i] for i in range(9));R=R/norm
f0=F(p['state_I']);f1=F(p['state_F']);assert all(R[3*x+y,3*z+w]==f0*(x==z and y==w)+f1*(x==w and y==z) for x,y,z,w in itertools.product(range(3),repeat=4));assert f0+3*f1==F(p['lambda_min'])<0
print('Direct physical output contraction PASS; PT eigenvalue',f0+3*f1,flush=True)
print('All independent qutrit checks PASS',flush=True)
# Directly contract the canonical perturbation, retaining the unnormalized R.
# Dephasing A keeps only diagonal physical output matrix elements.
Z=np.zeros((9,9),dtype=object)
for x,y,z in itertools.product(range(3),repeat=3):
 v=F(0)
 for a,g in itertools.product(occ,repeat=2):
  l=int(L[li_ix[a,x],li_ix[g,z]]);m=A(a,y,g,y)
  if l and m:v+=F(l*m,cl*mult[a]*mult[g]*10**9)
 Z[3*x+y,3*z+y]=v
Rcan=R*norm+Z;Rcan=Rcan/sum(Rcan[i,i] for i in range(9))
den0=217371653582835312;aa=F(27171465343758253,den0);bb=F(-9057178179630000,den0);zz=F(9300345,den0)
assert all(Rcan[3*x+y,3*z+w]==aa*(x==z and y==w)+bb*(x==w and y==z)+zz*(x==y==z==w) for x,y,z,w in itertools.product(range(3),repeat=4));assert aa+3*bb+zz<0
print('Direct canonical output contraction PASS; PT eigenvalue',aa+3*bb+zz,flush=True)
