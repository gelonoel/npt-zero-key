"""Exact count matrices for Sym^7(C^4) invariant diagrams, and rationalize D on anchor."""
import numpy as np, scipy.sparse as sp, scipy.linalg as la, itertools, math, json, sys, time
from fractions import Fraction
from collections import Counter
from pathlib import Path
from functools import reduce
ROOT=Path(__file__).resolve().parent
start=time.time();d=4;k=7;N=2*k+2;r=math.comb(d+k-1,k);sizes=[k,k,1,1];group=np.repeat(np.arange(4),sizes);I=tuple(range(N));
# basis taken from candidate, but verify pairing combinatorics independently.
cert=json.loads((ROOT/'d4_k7_certificate.json').read_text());assert (cert['d'],cert['k'],cert['r'])==(d,k,r);basis=[tuple(map(tuple,p)) for p in cert['basis']];nb=len(basis);assert nb==228 and all(sorted(i for edge in p for i in edge)==list(range(2*N)) for p in basis)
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
 u=np.zeros(m,np.int64);ii=np.where((a==b)&(x==x0)&(y==y0))[0];assert len(ii)==r;u[ii]=math.factorial(k)//mult[a[ii]];anc.append(u)
anc=np.array(anc).T
base=k+1;cp=base**np.arange(d);ocodes=cnt@cp;lut=np.full(base**d,-1,dtype=np.int32);lut[ocodes]=np.arange(r);colcodes=np.eye(d,dtype=int)@cp;clut=np.full(base**d,-1,dtype=np.int32);clut[colcodes]=np.arange(d)
choices={}
for t0 in range(1,k+1):
 cc=np.array([tuple(v.count(i) for i in range(d)) for v in itertools.combinations_with_replacement(range(d),t0)]);mm=np.array([math.factorial(t0)//math.prod(math.factorial(int(x)) for x in a) for a in cc],dtype=np.int64);choices[t0]=(cc@cp,mm)
bs=[];anch=[];maxs=[]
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
 B=sp.coo_matrix((wt0,(row,col)),shape=(m,m),dtype=np.int64).tocsr();assert (B.data>=0).all();bs.append(B);anch.append((B@anc).ravel());maxs.append(int(B.data.max(initial=0)))
 if jj%50==0:print('exact basis',jj,time.time()-start,flush=True)
print('max count',max(maxs),'time',time.time()-start,flush=True)
# Reconstruct the certificate directly from its rational coefficients. No search data.
from fractions import Fraction
D=[Fraction(x,cert['D_denominator']) for x in cert['D_numerators']]
assert len(D)==nb and all(D[i]==D[star[i]] for i in range(nb))
for u in np.array(anch).T:
 assert sum(int(a)*v for a,v in zip(u,D))==0
print('Exact anchor and Hermiticity PASS',flush=True)
b=Fraction(cert['b']);c=Fraction(cert['c']);assert -1<b<0 and c>0
# Independently compute the symmetric-power output via occupation sums.
h=Fraction(sum(int(n[0]) for n in cnt),k);t0=Fraction(sum(int(n[0])*(int(n[1])+1) for n in cnt),k*k);a0=(h-t0)/d
assert h==Fraction(r,d)
aa=r+h*(b+c)+b*c*a0;tt=b*c*t0;trace=d*d*aa+d*tt
assert trace>0 and aa>abs(tt) and aa+d*tt<0
assert Fraction(cert['state_I'])==aa/trace and Fraction(cert['state_F'])==tt/trace and Fraction(cert['lambda_min'])==(aa+d*tt)/trace
J=[Fraction(0)]*nb
for i,c0 in zip(jind,[1,c,b,b*c]):J[i]=Fraction(c0)
K=[Fraction(0)]*nb;K[kind]=1
Q=[j0-d0 for j0,d0 in zip(J,D)];mats=[[d0+k0 for d0,k0 in zip(D,K)],[2*j0-d0 for j0,d0 in zip(J,D)],[Q[pt[i]] for i in range(nb)]]
assert mats==[list(map(Fraction,c0)) for c0 in cert['positivity_coeffs']]
flat=sp.vstack([B.reshape((1,m*m)) for B in bs]).tocsr();del bs
# Integer counts <= products of four occupation multiplicities (no overflow).
assert int(mult.max())**4<2**63 and int(mult.max())**4*math.factorial(k)*r<2**63
print('NPT PASS:',(aa+d*tt)/trace,flush=True)
# Powers of two diagonal congruence S, approximate normalized occupation states from below.
exps=np.array([(int(x)-1).bit_length()+1 for x in prod])//2
# Exact sum of sparse integer count matrices with potentially large rational numerators.
def scaled_counts(coeff,t=44):
 den=math.lcm(*[a.denominator for a in coeff]);ints=[int(a*den) for a in coeff];base=2**24;sgn=np.array([1 if a>=0 else -1 for a in ints],dtype=np.int64);ab=[abs(a) for a in ints];out=np.zeros(m*m,dtype=object);sh=0
 while max(ab):
  v=np.array([a%base for a in ab],dtype=np.int64)*sgn;assert int(np.sum(np.abs(v)))*int(flat.data.max())<2**63
  a=np.asarray(v@flat).reshape(-1);out+=a.astype(object)*(base**sh);ab=[a//base for a in ab];sh+=1
 C=out.reshape(m,m);assert np.array_equal(C,C.T)
 # T approximates 2^t S C/den S, with entrywise rounding error <= 1/2.
 T=np.empty((m,m),dtype=np.int64)
 for e in np.unique(exps):
  ii=np.where(exps==e)[0]
  for f in np.unique(exps):
   jj=np.where(exps==f)[0];scale=t-int(e)-int(f);assert scale>=0
   p=C[np.ix_(ii,jj)]*(2**scale);vals=(2*p+den)//(2*den)
   assert max(abs(int(a)) for a in vals.flat)<2**63;T[np.ix_(ii,jj)]=vals.astype(np.int64)
 return T
# exact multiplication of signed integer matrices in base 2^15. Each BLAS output is an
# integer with abs value <= m*(2^15-1)^2<2^53; all products and partial sums exact.
def dot_exact(A,B):
 base=2**15;na=max(1,(max(abs(int(A.min())),abs(int(A.max()))).bit_length()+14)//15);nb=max(1,(max(abs(int(B.min())),abs(int(B.max()))).bit_length()+14)//15);assert m*(base-1)**2<2**53
 def limbs(A,n):
  s=np.sign(A);a=np.abs(A);return [((a//base**i)%base*s).astype(np.float64) for i in range(n)]
 aa=limbs(A,na);bb=limbs(B,nb);out=np.zeros((A.shape[0],B.shape[1]),dtype=object)
 for i,a in enumerate(aa):
  for j,b in enumerate(bb):
   v=a@b;assert np.max(np.abs(v))<=m*(base-1)**2 and np.all(v==np.rint(v));out+=v.astype(np.int64).astype(object)*base**(i+j)
 return out

def certify_pd(T,label,q=36,t=44):
 s=2**q;ss=s*s;A=T.astype(float)/(2**t);L=la.cholesky(A,lower=True);B=np.rint(s*L).astype(np.int64);Wi=np.rint(s*la.solve_triangular(B.astype(float)/s,np.eye(m),lower=True)).astype(np.int64)
 # Verify that B/s is invertible and bound its inverse 2-norm using residual of left inverse.
 E=dot_exact(Wi,B)-ss*np.eye(m,dtype=object);n1=max(map(int,np.abs(E).sum(0)));ni=max(map(int,np.abs(E).sum(1)));assert n1<ss and ni<ss
 w1=max(map(int,np.abs(Wi).astype(object).sum(0)));wi=max(map(int,np.abs(Wi).astype(object).sum(1)))
 lb=Fraction((ss-n1)*(ss-ni),ss*w1*wi)
 # Compare exact factorization residual to certified minimum eigenvalue of B B^T/s^2.
 R=dot_exact(B,B.T)-T.astype(object)*2**(2*q-t);nr=max(map(int,np.abs(R).sum(1)));err=Fraction(nr,ss)+Fraction(m,2**(t+1));print(label,'lower',float(lb),'error',float(err),'ratio',float(err/lb),'elapsed',time.time()-start,flush=True);assert lb>err
 return {'label':label,'q':q,'t':t,'lower':str(lb),'error':str(err)}
results=[]
for coeff,label in zip(mats,['D+K','2J-D','Q^PT']):
 results.append(certify:=certify_pd(scaled_counts(coeff),label))
# Because S_i <= physical normalization, the bound also holds for the physical operator.
qmargin=Fraction(results[-1]['lower'])-Fraction(results[-1]['error']);delta=Fraction(1,10**8);assert delta*(1+c)<qmargin
ca=aa+delta*(h+c*a0);ct=tt;cz=delta*c*t0;ctra=d*d*ca+d*ct+d*cz;cl=(ca+d*ct+cz)/ctra;assert cl<0 and ca>abs(ct) and cz>0
vals=[ca/ctra,ct/ctra,cz/ctra];den=math.lcm(*[x.denominator for x in vals]);nums=[int(x*den) for x in vals];print('Canonical NPT PASS:',nums,den,'lambda=',cl,flush=True)
print('All four conditions and canonical perturbation PASS.',flush=True)
