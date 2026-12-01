"""Standalone exact verifier for flagged Sym^12(C^3). Requires NumPy and SciPy.
Run without arguments for all three positivity tests, or with index 0, 1, or 2.
Floating-point Cholesky only proposes dyadic witnesses; acceptance uses exact integers.
"""
import numpy as np, scipy.sparse as sp, scipy.linalg as la, itertools, math, json, sys, time
from fractions import Fraction
from collections import Counter
from pathlib import Path
from functools import reduce
ROOT=Path(__file__).resolve().parent
start=time.time();d=3;k=12;N=2*k+2;r=math.comb(d+k-1,k);sizes=[k,k,1,1];group=np.repeat(np.arange(4),sizes);I=tuple(range(N));
# basis taken from candidate, but verify pairing combinatorics independently.
data=json.loads((ROOT/'d3_k12_flag_certificate.json').read_text());assert (data['d'],data['k'],data['r'])==(d,k,r);basis=[tuple(map(tuple,p)) for p in data['basis']];nb=len(basis);assert nb==398 and all(sorted(i for edge in p for i in edge)==list(range(2*N)) for p in basis)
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
 B=sp.coo_matrix((wt0,(row,col)),shape=(m,m),dtype=np.int64).tocsr();assert (B.data>=0).all();bs.append(B);maxs.append(int(B.data.max(initial=0)));assert maxs[-1]*int(anc.max())*r<2**63;anch.append((B@anc).ravel())
 if jj%50==0:print('exact basis',jj,time.time()-start,flush=True)
print('max count',max(maxs),'time',time.time()-start,flush=True)
# Exact symmetry and kernel checks, independent of the numerical optimizer.
ssw=list(range(N));ssw[-2],ssw[-1]=ssw[-1],ssw[-2];ssw=ssw+[i+N for i in ssw];sigma=[idx[key(rel(p,ssw))] for p in basis];tau=[sigma[star[i]] for i in range(nb)]
assert all(sigma[sigma[i]]==i and tau[tau[i]]==i and sigma[pt[i]]==pt[sigma[i]] for i in range(nb))
D=[Fraction(x,data['denominator']) for x in data['D_numerators']];T0=[Fraction(x,data['denominator']) for x in data['T_numerators']]
assert len(D)==len(T0)==nb and all(D[i]==D[star[i]] and T0[i]==T0[tau[i]] for i in range(nb))
for u in np.array(anch).T:assert sum(int(a)*(v+w) for a,v,w in zip(u,D,T0))==0
print('Hermiticity and anchor equation PASS',flush=True)
# Independent physical checks of the four J diagrams and K in the unnormalized occupation basis.
a0i,b0i,x0i,y0i=allids[inds].T;ia=a0i*d+x0i;ib=b0i*d+y0i
Aid=np.diag(np.repeat(mult,d));Aloc=np.zeros((r*d,r*d),np.int64);ocidx={tuple(n):i for i,n in enumerate(cnt)}
for ci,n in enumerate(cnt):
 for zi in range(d):
  if n[zi]==0:continue
  v=int(mult[ci])*int(n[zi]);assert v%k==0;v//=k
  for xi in range(d):
   nn=n.copy();nn[zi]-=1;nn[xi]+=1;ai=ocidx[tuple(nn)];Aloc[ai*d+xi,ci*d+zi]=v
Bloc=Aloc.reshape(r,d,r,d).transpose(0,3,2,1).reshape(r*d,r*d)
for ni,(L,M) in enumerate([(Aid,Aid),(Aloc,Aid),(Aid,Bloc),(Aloc,Bloc)]):
 expected=L[ia[:,None],ia[None,:]]*M[ib[:,None],ib[None,:]];assert np.array_equal(bs[jind[ni]].toarray(),expected)
expected=(a0i[:,None]==b0i[:,None])*(a0i[None,:]==b0i[None,:])*(x0i[:,None]==x0i[None,:])*(y0i[:,None]==y0i[None,:])*mult[a0i][:,None]*mult[a0i][None,:]
assert np.array_equal(bs[kind].toarray(),expected)
print('Physical local Choi and anchor diagrams PASS',flush=True)
# Independent calculation of output coefficients from occupation numbers.
b=Fraction(data['b']);c=Fraction(data['c']);assert -1<b<0 and c>0
h=Fraction(sum(int(n[0]) for n in cnt),k);t0=Fraction(sum(int(n[0])*(int(n[1])+1) for n in cnt),k*k);a0=(h-t0)/d;assert h==Fraction(r,d)
aa=r+h*(b+c)+b*c*a0;tt=b*c*t0;trace=d*d*aa+d*tt;assert trace>0 and aa>abs(tt) and aa+d*tt<0
assert Fraction(data['state_I'])==aa/trace and Fraction(data['state_F'])==tt/trace and Fraction(data['lambda_min'])==(aa+d*tt)/trace
J=[Fraction(0)]*nb
for i,c0 in zip(jind,[1,c,b,b*c]):J[i]=Fraction(c0)
K=[Fraction(0)]*nb;K[kind]=1
Q=[j0-d0 for j0,d0 in zip(J,D)];mats=[([d0+k0 for d0,k0 in zip(D,K)],[t0+k0 for t0,k0 in zip(T0,K)]),([2*j0-d0 for j0,d0 in zip(J,D)],[-t0 for t0 in T0]),([Q[pt[i]] for i in range(nb)],[-T0[star[pt[i]]] for i in range(nb)])]
assert all(list(group)==[list(map(Fraction,cc)) for cc in cg] for group,cg in zip(mats,data['positivity_coeffs']))
flat=sp.vstack([B.reshape((1,m*m)) for B in bs]).tocsr();del bs
outsw=mp[((a0i*r+b0i)*d+y0i)*d+x0i];assert (outsw>=0).all() and np.array_equal(outsw[outsw],np.arange(m))
print('NPT PASS:',(aa+d*tt)/trace,flush=True)
# Powers of two diagonal congruence S, approximate normalized occupation states from below.
exps=np.array([(int(x)-1).bit_length()+1 for x in prod])//2
# Exact sum of sparse integer count matrices with potentially large rational numerators.
def scaled_counts(coeff,t=50):
 den=math.lcm(*[a.denominator for a in coeff]);ints=[int(a*den) for a in coeff];base=2**16;sgn=np.array([1 if a>=0 else -1 for a in ints],dtype=np.int64);ab=[abs(a) for a in ints];out=np.zeros(m*m,dtype=object);sh=0
 while max(ab):
  v=np.array([a%base for a in ab],dtype=np.int64)*sgn;assert int(np.sum(np.abs(v)))*int(flat.data.max())<2**63
  a=np.asarray(v@flat).reshape(-1);out+=a.astype(object)*(base**sh);ab=[a//base for a in ab];sh+=1
 C=out.reshape(m,m)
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
 base=2**15;na=max(1,(max(abs(int(A.min())),abs(int(A.max()))).bit_length()+14)//15);nb=max(1,(max(abs(int(B.min())),abs(int(B.max()))).bit_length()+14)//15);assert A.shape[1]*(base-1)**2<2**53
 def limbs(A,n):
  s=np.sign(A);a=np.abs(A);return [((a//base**i)%base*s).astype(np.float64) for i in range(n)]
 aa=limbs(A,na);bb=limbs(B,nb);out=np.zeros((A.shape[0],B.shape[1]),dtype=object)
 for i,a in enumerate(aa):
  for j,b in enumerate(bb):
   v=a@b;assert np.max(np.abs(v))<=A.shape[1]*(base-1)**2 and np.all(v==np.rint(v));out+=v.astype(np.int64).astype(object)*base**(i+j)
 return out

def certify_pd(T,label,q=41,t=50):
 m=len(T)
 s=2**q;ss=s*s;A=T.astype(float)/(2**t);L=la.cholesky(A,lower=True);B=np.rint(s*L).astype(np.int64);Wi=np.rint(s*la.solve_triangular(B.astype(float)/s,np.eye(m),lower=True)).astype(np.int64)
 # Verify that B/s is invertible and bound its inverse 2-norm using residual of left inverse.
 E=dot_exact(Wi,B)-ss*np.eye(m,dtype=object);n1=max(map(int,np.abs(E).sum(0)));ni=max(map(int,np.abs(E).sum(1)));assert n1<ss and ni<ss
 w1=max(map(int,np.abs(Wi).astype(object).sum(0)));wi=max(map(int,np.abs(Wi).astype(object).sum(1)))
 lb=Fraction((ss-n1)*(ss-ni),ss*w1*wi)
 # Compare exact factorization residual to certified minimum eigenvalue of B B^T/s^2.
 R=dot_exact(B,B.T)-T.astype(object)*2**(2*q-t);nr=max(map(int,np.abs(R).sum(1)));err=Fraction(nr,ss)+Fraction(m,2**(t+1));print(label,'lower',float(lb),'error',float(err),'ratio',float(err/lb),'elapsed',time.time()-start,flush=True);assert lb>err
 return {'label':label,'q':q,'t':t,'lower':str(lb),'error':str(err)}
# Supply a test index (0, 1, or 2) to run one test, otherwise run all three.
sel=[int(sys.argv[1])] if len(sys.argv)>1 else list(range(3));assert all(j in [0,1,2] for j in sel)
for j in sel:
 label=['D+Kflag','2J-D','Q^PT'][j];A=scaled_counts(mats[j][0]);B=scaled_counts(mats[j][1]);assert np.array_equal(A,A.T) and np.array_equal(exps,exps[outsw]);T=np.block([[A,B],[B.T,A[np.ix_(outsw,outsw)]]]);res=certify_pd(T,label);print(label,'EXACT PASS',flush=True)
 if j==2:
  qmargin=Fraction(res['lower'])-Fraction(res['error']);delta=Fraction(1,10**9);assert delta*(1+c)<qmargin
  ca=aa+delta*(h+c*a0);ct=tt;cz=delta*c*t0;ctra=d*d*ca+d*ct+d*cz;cl=(ca+d*ct+cz)/ctra;assert cl<0 and ca>abs(ct) and cz>0
  vals=[ca/ctra,ct/ctra,cz/ctra];den=math.lcm(*[v.denominator for v in vals]);nums=[int(v*den) for v in vals];print('Canonical NPT PASS:',nums,den,'lambda=',cl,flush=True)
print('Selected exact tests PASS.',flush=True)
