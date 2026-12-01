"""Exact, solver-independent verification of symmetric-square Faisal certificates.
Python 3 and NumPy only. All certificate acceptance tests use Python integers.
Basis: B_p = P D_p P, with P=(I+F01)(I+F23)/4 and D_p a permutation
of six tensor factors transposed on input legs 0,1. Choi order: A1,A2,B1,B2,Aout,Bout.
"""
import itertools, json, math, sys
from pathlib import Path
from fractions import Fraction
import numpy as np
ROOT=Path(__file__).resolve().parent

def canon(p): return tuple(sorted(tuple(sorted(q)) for q in p))
def relabel(p,t): return canon((t[a],t[b]) for a,b in p)
I=tuple(range(6)); transpose_A=list(range(12))
for k in (0,1): transpose_A[k],transpose_A[k+6]=transpose_A[k+6],transpose_A[k]
def diagram(pi):return relabel([(k,6+pi[k]) for k in I],transpose_A)
def rowcol(p,h,k):return relabel(p,list(h)+[v+6 for v in k])

def swap(i,j):
 p=list(I);p[i],p[j]=p[j],p[i];return tuple(p)
H=[I,swap(0,1),swap(2,3),(1,0,3,2,4,5)]

def compose(p,q,d):
 # Independent graph contraction, not the numerical regular representation.
 adj=[[] for _ in range(18)]
 for a,b in list(p)+[(a+6,b+6) for a,b in q]:adj[a].append(b);adj[b].append(a)
 seen=set();out=[];loops=0
 for v in range(18):
  if v in seen:continue
  s=[v];seen.add(v);ends=[]
  while s:
   a=s.pop()
   if a<6 or a>=12:ends.append(a if a<6 else a-6)
   for b in adj[a]:
    if b not in seen:seen.add(b);s.append(b)
  if not ends:loops+=1
  else:assert len(ends)==2;out.append(ends)
 return canon(out),d**loops

def diagram_trace(p,d):
 # Closing all six row/column indices counts connected components.
 adj=[set() for _ in range(6)]
 for a,b in p:adj[a%6].add(b%6);adj[b%6].add(a%6)
 seen=set();n=0
 for v in I:
  if v in seen:continue
  n+=1;s=[v];seen.add(v)
  while s:
   for a in adj[s.pop()]-seen:seen.add(a);s.append(a)
 return d**n

def algebra(d):
 diagrams={diagram(p) for p in itertools.permutations(I)};assert len(diagrams)==720
 # Lexicographic PERMUTATION order, not lexicographic diagram order.
 basis=[];idx={}
 for pi in itertools.permutations(I):
  p=diagram(pi)
  if p in idx:continue
  orbit={rowcol(p,h,k) for h in H for k in H};assert orbit<=diagrams;assert not orbit&idx.keys()
  j=len(basis);basis.append(p);idx.update({q:j for q in orbit})
 n=len(basis);assert n==58 and len(idx)==720
 def v(p):
  a=np.zeros(n,dtype=object);a[idx[p]]=1;return a
 # Multiplication constants for 4 B_i B_j; trace for 4 Tr(B_i).
 M=np.zeros((n,n,n),dtype=object);tr=np.zeros(n,dtype=object)
 for i,p in enumerate(basis):
  tr[i]=sum(diagram_trace(rowcol(p,I,h),d) for h in H)
  for j,q in enumerate(basis):
   for h in H:
    a,k=compose(rowcol(p,I,h),q,d);M[i,j,idx[a]]+=k
 star=np.array([idx[relabel(p,list(range(6,12))+list(range(6)))] for p in basis]);assert np.array_equal(star[star],np.arange(n))
 pin=list(range(12))
 for i in range(4):pin[i],pin[6+i]=pin[6+i],pin[i]
 reord=[2,3,0,1,4,5,8,9,6,7,10,11]
 pt=np.array([idx[relabel(relabel(p,pin),reord)] for p in basis]);assert np.array_equal(pt[pt],np.arange(n))
 def prod4(a,b):return np.tensordot(a,np.tensordot(b,M,axes=(0,1)),axes=(0,0))
 ident=v(diagram(I));K=v(diagram((2,3,0,1,4,5)));F=v(diagram(swap(4,5)))
 A=v(diagram(swap(0,4)));B=v(diagram(swap(2,5)));AB=prod4(A,B)//4;assert np.array_equal(prod4(A,B),4*AB)
 r=d*(d+1)//2
 assert np.array_equal(prod4(K,K),4*r*K)
 assert np.array_equal(prod4(A,A),2*(d+1)*A)
 # B's eigenvalues 1 and -1/2, via polynomial identity B^2=(B+I)/2.
 assert np.array_equal(prod4(B,B),2*(B+ident))
 G=np.array([[sum(M[star[i],j,k]*tr[k] for k in range(n)) for j in range(n)] for i in range(n)],dtype=object)
 assert np.array_equal(G,G.T)
 return basis,M,tr,star,pt,prod4,ident,K,F,A,B,AB,G

def pd(A):
 A=np.array(A,dtype=object);assert np.array_equal(A,A.T);n=len(A);prev=1
 # Fraction-free symmetric elimination. Leading principal minors are the pivots.
 for k in range(n):
  p=A[k,k];assert p>0, f'nonpositive pivot {k}: {p}'
  if k+1<n:
   num=p*A[k+1:,k+1:]-np.outer(A[k+1:,k],A[k,k+1:]);assert np.all(num%prev==0);A[k+1:,k+1:]=num//prev
  prev=p
 return n

def common(v,den):
 g=math.gcd(den,math.gcd(*map(int,v)));return v//g,den//g

def verify(file, dephasing=False):
 z=json.loads(Path(file).read_text());d=z['d'];r=d*(d+1)//2;b=Fraction(z['b']);c=Fraction(z['c']);q=z['raw_denominator'];raw=np.array(z['raw_numerators'],dtype=object)
 basis,M,tr,star,pt,prod4,I,K,F,A,B,AB,G=algebra(d);n=len(basis);assert len(raw)==n
 # raw Hermitian projection then anchor projection Pperp=(I-K/r).
 raw=raw+raw[star];p=r*I-K;D,dd=common(prod4(prod4(p,raw),p),32*q*r*r)
 assert np.array_equal(D,D[star]);assert np.array_equal(prod4(D,K),np.zeros(n,dtype=object));print('d=',d,'r=',r,'D denominator',dd,flush=True)
 # J=I+cA+bB+bc AB. Integer numerator and common positive denominator.
 jd=b.denominator*c.denominator;J=jd*I+(jd*c.numerator//c.denominator)*A+(jd*b.numerator//b.denominator)*B+(jd*b.numerator*c.numerator//(b.denominator*c.denominator))*AB
 assert 1+c*Fraction(d+1,2)>0 and 1+b>0 and 1-b/2>0
 assert np.array_equal(J,J[star]);Q,qd=common(J*dd-D*jd,jd*dd)
 # For any Hermitian element X, H_X=Tr(B_i^dagger X B_j), scaled by 64.
 # Positive definiteness of this form is equivalent to strict positivity on P's range.
 def check(X,label):
  L=np.tensordot(X,M,axes=(0,0)).T;A0=G@L;pd(A0);print(label,'PASS (exact 58x58 Gram-form Sylvester test)',flush=True)
 pd(G);check(D+dd*K,'D+K');check(2*J*dd-D*jd,'J+Q');check(Q[pt],'Q^Gamma_in')
 # Output verification by trace and swap expectation, entirely rational.
 # 4 Tr(B_i) stored in tr; J K has coefficients prod4(J,K)/4.
 trR=Fraction(int(tr@prod4(J,K)),16*jd);trFR=Fraction(int(tr@prod4(prod4(J,K),F)),64*jd)
 assert trR>0 and trFR<0
 # Werner symmetry from covariance; solve trR=d^2 a+d t, trFR=d a+d^2 t.
 aa=(d*trR-trFR)/(d*(d*d-1));tt=(d*trFR-trR)/(d*(d*d-1));assert aa+tt>0 and aa-tt>0
 a=aa/trR;f=tt/trR;lam=(aa+d*tt)/trR
 den=math.lcm(a.denominator,f.denominator);print('state = (%d I %+d F)/%d'%(a*den,f*den,den));print('min PT eigenvalue',lam,float(lam));print('PASS: all four certificate conditions and NPT exactly verified.',flush=True)
 result=dict(d=d,r=r,den=den,a=int(a*den),f=int(f*den),lambda_min=str(lam),D_denominator=dd)
 if dephasing:
  check(2000*Q[pt]-qd*I,'Q^Gamma_in - I/2000')
  # Perturb M by delta times the diagonal of the transpose-type partial-trace map.
  # The perturbation is CP and PPT (diagonal output). Norm of its Choi <= (d+1)/2.
  delta=Fraction(1,100000); norm_bound=(1+c)*Fraction(d+1,2)*delta
  assert norm_bound<Fraction(1,2000)
  ca=aa+delta*(Fraction(d+1,2)+c/4);ct=tt;cz=delta*c*Fraction(d+2,4)
  ctr=d*d*ca+d*ct+d*cz;clam=(ca+d*ct+cz)/ctr
  assert clam<0 and ca-abs(ct)>0 and cz>0
  vals=[ca/ctr,ct/ctr,cz/ctr];dn=math.lcm(*[v.denominator for v in vals]);ns=[int(v*dn) for v in vals]
  print('canonical perturbation: norm bound',norm_bound,'< 1/2000; all four conditions remain valid',flush=True)
  print('canonical state = (%d I %+d F %+d Delta)/%d'%(*ns,dn),'min PT eigenvalue',clam,flush=True)
  result.update(canonical_numerators=ns,canonical_denominator=dn,canonical_lambda_min=str(clam))
 return result

if __name__=='__main__':
 args=[a for a in sys.argv[1:] if a!='--dephasing']
 for f in args or [ROOT/'tensor_square_d6_certificate.json',ROOT/'tensor_square_d5_certificate.json']:verify(f,dephasing='--dephasing' in sys.argv)
