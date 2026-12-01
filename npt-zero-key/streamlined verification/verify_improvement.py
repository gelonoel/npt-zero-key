"""Roundoff-bounded verification of improved d=3 and d=4 examples.
Original rational defect D is unchanged. Build normalized diagram matrices
from exact integer occupation counts, verify entry and anchor bounds exactly,
then use explicit binary64 forward-error bounds and rational residual bounds.
Run: OPENBLAS_NUM_THREADS=2 python verify_improvement.py 3 (or 4).
Requires numpy, scipy, standard IEEE round-to-nearest binary64 arithmetic.
No SDP solver; do not disable Python assertions. See README.
"""
import numpy as np, scipy.sparse as sp, scipy.linalg as la, itertools, math, json, sys, time
from fractions import Fraction
from collections import Counter
from pathlib import Path
from functools import reduce
ROOT=Path(__file__).resolve().parent
start=time.time();d=int(sys.argv[1]) if len(sys.argv)>1 else 3;assert d in (3,4);k={3:12,4:7}[d];N=2*k+2;r=math.comb(d+k-1,k);sizes=[k,k,1,1];group=np.repeat(np.arange(4),sizes);I=tuple(range(N));
# basis taken from candidate, but verify pairing combinatorics independently.
data=json.loads((ROOT/({3:'d3_k12_flag_certificate.json',4:'d4_k7_certificate.json'}[d])).read_text());assert (data['d'],data['k'],data['r'])==(d,k,r);basis=[tuple(map(tuple,p)) for p in data['basis']];nb=len(basis);assert nb=={3:398,4:228}[d] and all(sorted(i for edge in p for i in edge)==list(range(2*N)) for p in basis)
tA=list(range(2*N))
for i in range(k):tA[i],tA[N+i]=tA[N+i],tA[i]
def rel(p,t):return tuple(sorted(tuple(sorted((t[a],t[b]))) for a,b in p))
def diag(pi):return rel([(i,N+pi[i]) for i in range(N)],tA)
def key(p):
 mat=np.zeros((4,4),int)
 for a,b in rel(p,tA):
  assert a<N<=b;mat[group[a],group[b-N]]+=1
 return tuple(mat.ravel())
idx={key(p):i for i,p in enumerate(basis)};assert len(idx)==nb
star=[idx[key(rel(p,list(range(N,2*N))+list(range(N))))] for p in basis]
t=list(range(2*N))
for i in range(2*k):t[i],t[N+i]=t[N+i],t[i]
sw=list(range(k,2*k))+list(range(k))+list(range(2*k,N));sw=sw+[i+N for i in sw];pt=[idx[key(rel(rel(p,t),sw))] for p in basis]
assert all(star[star[i]]==i and pt[pt[i]]==i for i in range(nb))
def swap(i,j):
 a=list(I);a[i],a[j]=a[j],a[i];return a
ab=swap(0,2*k);ab[k],ab[2*k+1]=ab[2*k+1],ab[k]
jind=[idx[key(diag(pi))] for pi in [I,swap(0,2*k),swap(k,2*k+1),ab]];kind=idx[key(diag(list(range(k,2*k))+list(range(k))+[2*k,2*k+1]))]
occ=list(itertools.combinations_with_replacement(range(d),k));cnt=np.array([[a.count(i) for i in range(d)] for a in occ]);mult=np.array([math.factorial(k)//math.prod(math.factorial(int(x)) for x in a) for a in cnt],dtype=np.int64)
allids=np.array(list(itertools.product(range(r),range(r),range(d),range(d))));a,b,x,y=allids.T;w=-cnt[a]+cnt[b]+np.eye(d,dtype=int)[x]+np.eye(d,dtype=int)[y];wt=np.array([1,1]+[0]*(d-2));inds=np.where(np.all(w==wt,axis=1))[0];m=len(inds);mp=np.full(len(allids),-1);mp[inds]=np.arange(m);a,b,x,y=allids[inds].T;prod=mult[a]*mult[b];anc=[]
for x0,y0 in [(0,1),(1,0)]:
 u=np.zeros(m,np.int64);ii=np.where((a==b)&(x==x0)&(y==y0))[0];assert len(ii)==r;u[ii]=math.lcm(*map(int,mult))//mult[a[ii]];anc.append(u)
anc=np.array(anc).T
base=k+1;cp=base**np.arange(d);ocodes=cnt@cp;lut=np.full(base**d,-1,dtype=np.int32);lut[ocodes]=np.arange(r);colcodes=np.eye(d,dtype=int)@cp;clut=np.full(base**d,-1,dtype=np.int32);clut[colcodes]=np.arange(d)
choices={}
for t0 in range(1,k+1):
 cc=np.array([tuple(v.count(i) for i in range(d)) for v in itertools.combinations_with_replacement(range(d),t0)]);mm=np.array([math.factorial(t0)//math.prod(math.factorial(int(x)) for x in a) for a in cc],dtype=np.int64);choices[t0]=(cc@cp,mm)
assert int(mult.max())**4<2**63

den=data['denominator'] if d==3 else data['D_denominator']
D=[Fraction(x,den) for x in data['D_numerators']];assert len(D)==nb and all(D[i]==D[star[i]] for i in range(nb))
if d==3:
 ssw=list(range(N));ssw[-2],ssw[-1]=ssw[-1],ssw[-2];ssw=ssw+[i+N for i in ssw];sigma=[idx[key(rel(p,ssw))] for p in basis];tau=[sigma[star[i]] for i in range(nb)]
 assert all(sigma[sigma[i]]==i and tau[tau[i]]==i and sigma[pt[i]]==pt[sigma[i]] for i in range(nb))
 T=[Fraction(x,den) for x in data['T_numerators']];assert len(T)==nb and all(T[i]==T[tau[i]] for i in range(nb))
 anchorcoeff=[x+y for x,y in zip(D,T)];combinations=[D,T,[D[i] for i in pt],[T[star[i]] for i in pt]]
else:
 T=[];anchorcoeff=D;combinations=[D,[D[i] for i in pt]]
accumulators=[np.zeros((m,m)) for _ in combinations];anchor=np.zeros(anc.shape,dtype=object)
needed=set(jind+[pt[i] for i in jind]+[kind]);raw={}
for jj,p in enumerate(basis):
 edges=Counter((int(group[a%N])+4*(a>=N),int(group[b%N])+4*(b>=N)) for a,b in p)
 ed1=[(a,b,t) for (a,b),t in edges.items() if a<4<=b];ed2=[(a,b,t) for (a,b),t in edges.items() if not a<4<=b]
 def expand(z,wt,a,b,t):
  oc,mul=choices[t];l=len(oc);n0=len(wt);z=np.repeat(z,l,axis=1);oc=np.tile(oc,n0);z[a]+=oc;z[b]+=oc;return z,np.repeat(wt,l)*np.tile(mul,n0)
 z0=np.zeros((8,1),np.int32);wt0=np.ones(1,np.int64)
 for aa,bb,tt in ed1:z0,wt0=expand(z0,wt0,aa,bb,tt)
 keep=np.ones(len(wt0),bool)
 for ci,cp0 in enumerate(cp):keep &= (-(z0[0]//cp0%base)+(z0[1]//cp0%base)+(z0[2]//cp0%base)+(z0[3]//cp0%base)==wt[ci])
 z0=z0[:,keep];wt0=wt0[keep]
 for aa,bb,tt in ed2:z0,wt0=expand(z0,wt0,aa,bb,tt)
 def labels(z):return mp[((lut[z[0]]*r+lut[z[1]])*d+clut[z[2]])*d+clut[z[3]]]
 row=labels(z0[:4]);col=labels(z0[4:]);assert (row>=0).all() and (col>=0).all()
 B=sp.coo_matrix((wt0,(row,col)),shape=(m,m),dtype=np.int64).tocsr();assert (B.data>=0).all()
 co=B.tocoo();assert int(co.data.max(initial=0))**2<2**63 and int(prod.max())**2<2**63
 assert np.all(co.data**2<=prod[co.row]*prod[co.col])
 # Build the unnormalized integer-count combinations, without storing all diagrams.
 for coeff,accum in zip(combinations,accumulators):
  if coeff[jj]:accum[co.row,co.col]+=float(coeff[jj])*co.data
 # Exact integer anchor check (D, or D0+T0 for flagged case).
 v=anchorcoeff[jj]
 if v:
  assert int(co.data.max(initial=0))*int(anc.max())*r<2**63
  anchor+= (B@anc).astype(object)*int(v*den)
 if jj in needed:raw[jj]=B.toarray()
 if jj%100==0:print('exact count diagram',jj,'elapsed',round(time.time()-start,2),flush=True)

assert not np.any(anchor);print('Exact anchor, Hermiticity and diagram entry bounds PASS',flush=True)
# Compare the Choi diagrams and anchor to direct occupation-number formulas.
ia=a*d+x;ib=b*d+y;Aid=np.diag(np.repeat(mult,d));Aloc=np.zeros((r*d,r*d),np.int64);ocidx={tuple(n):i for i,n in enumerate(cnt)}
for ci,n in enumerate(cnt):
 for zi in range(d):
  if n[zi]==0:continue
  value=int(mult[ci])*int(n[zi]);assert value%k==0;value//=k
  for xi in range(d):
   nn=n.copy();nn[zi]-=1;nn[xi]+=1;ai=ocidx[tuple(nn)];Aloc[ai*d+xi,ci*d+zi]=value
Bloc=Aloc.reshape(r,d,r,d).transpose(0,3,2,1).reshape(r*d,r*d)
for ni,(L,M) in enumerate([(Aid,Aid),(Aloc,Aid),(Aid,Bloc),(Aloc,Bloc)]):
 assert np.array_equal(raw[jind[ni]],L[ia[:,None],ia[None,:]]*M[ib[:,None],ib[None,:]])
expected=(a[:,None]==b[:,None])*(a[None,:]==b[None,:])*(x[:,None]==x[None,:])*(y[:,None]==y[None,:])*mult[a][:,None]*mult[a][None,:]
assert np.array_equal(raw[kind],expected)
print('Direct physical local Choi and anchor checks PASS',flush=True)
# Normalize occupation states, using binary64. The error is bounded below.
n=1/np.sqrt(prod.astype(float))
def normmat(A):return A*n[:,None]*n[None,:]
A=[normmat(raw[i]) for i in jind];B=[normmat(raw[pt[i]]) for i in jind];K0=normmat(raw[kind]);acc=[normmat(v) for v in accumulators];del raw,accumulators
if d==3:
 outsw=mp[((a*r+b)*d+y)*d+x];assert (outsw>=0).all() and np.array_equal(outsw[outsw],np.arange(m))
 def blk(A,B):return np.block([[A,B],[B.T,A[np.ix_(outsw,outsw)]]])
 z=np.zeros_like(K0);Dfull=blk(acc[0],acc[1]);Dptfull=blk(acc[2],acc[3]);Kfull=blk(K0,K0);A=[blk(a,z) for a in A];B=[blk(a,z) for a in B]
else:
 Dfull,Dptfull=acc;Kfull=K0
F=Fraction
u=F(1,2**53)
def gamma(n):return n*u/(1-n*u)
def norm_upper(A,axis):
 assert np.isfinite(A).all();n=A.shape[axis];s=float(np.max(np.sum(np.abs(A),axis=axis)));return F(s)/(1-gamma(n))
def pd(H,err):
 n=len(H);assert np.array_equal(H,H.T) or np.max(abs(H-H.T))<1e-11
 L=la.cholesky((H+H.T)/2,lower=True,check_finite=False);W=la.solve_triangular(L,np.eye(n),lower=True,check_finite=False)
 # Cholesky and solve are merely proposals. Check the actual stored factors.
 E=W@L-np.eye(n);R=L@L.T-H
 w1=norm_upper(W,0);wi=norm_upper(W,1);l1=norm_upper(L,0);li=norm_upper(L,1)
 e1=norm_upper(E,0)/(1-u)+gamma(n)*w1*l1;ei=norm_upper(E,1)/(1-u)+gamma(n)*wi*li
 assert e1<1 and ei<1
 lb=(1-e1)*(1-ei)/(w1*wi)
 re=max(norm_upper(R,0),norm_upper(R,1))/(1-u)+gamma(n)*li*l1
 print('lower bound',float(lb),'formation error',float(err),'factor error',float(re),'margin',float(lb-err-re),flush=True);assert lb>err+re
 if "--eigenvalues" in sys.argv:
  print("Numerical minimum eigenvalue (diagnostic only):",float(la.eigvalsh((H+H.T)/2,subset_by_index=[0,0])[0]),flush=True)
 return lb-err-re

sumD=sum(abs(x) for x in D);sumT=sum(abs(x) for x in T)
print('D+anchor',flush=True);pd(Dfull+Kfull,m*gamma(nb+20)*(sumD+sumT+(2 if d==3 else 1)))
# Two rational pairs: simple map parameters (raw) and maps targeting a simple output exactly.
params={3:[('-1080/1109','42010/2823'),('-1080/1109','11235000/754973')],4:[('-889/922','6049/752'),('-889/922','118957500/14788603')]}[d]
h=F(r,d);t=F(r*(k+d),k*d*(d+1));a0=(h-t)/d
records=[data["map_parameters"][key] for key in ("raw","simple_output")]
assert [(rec["b"],rec["c"]) for rec in records]==params
for ib,(bb,cc) in enumerate(params):
 b,c=F(bb),F(cc);assert -1<b<0<c
 print('dimension',d,'b,c',b,c,'raw' if ib==0 else 'simple output',flush=True)
 jsum=1+abs(b)+abs(c)+abs(b*c)
 for name,AA,DD,fac in [('2J-D',A,Dfull,2),('Q^PT',B,Dptfull,1)]:
  bf=float(b);cf=float(c);H=fac*(AA[0]+cf*AA[1]+bf*AA[2]+bf*cf*AA[3])-DD
  # Each normalized diagram entry has magnitude <=1 (checked exactly above).
  # <=nb+20 operations per term: coefficient conversion, products, sums,
  # sqrt/reciprocal occupation normalization, and final J-D arithmetic.
  err=m*gamma(nb+20)*(sumD+sumT+fac*jsum)
  print(name,flush=True);pd(H,err)
 aa=r+h*(b+c)+b*c*a0;ff=b*c*t;tr=d*d*aa+d*ff;assert tr>0 and aa>abs(ff) and aa+d*ff<0
 assert (aa/tr,ff/tr,(aa+d*ff)/tr)==tuple(F(records[ib][key]) for key in ('state_I','state_F','lambda_min'))
 print('Exact NPT output:',aa/tr,'I +',ff/tr,'F; minimum PT:',(aa+d*ff)/tr,flush=True)
 if ib==1:
  mm={3:62500,4:8500}[d];assert -aa/ff==d-F(1,mm)
  print('Canonical follows by adding Delta/(2m) in the convention pI-F.',flush=True)
print('All tests PASS; elapsed',round(time.time()-start,2),flush=True)
