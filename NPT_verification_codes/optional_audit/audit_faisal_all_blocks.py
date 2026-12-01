import itertools as it
import numpy as np
import scipy.sparse as sp
from fractions import Fraction as R
from collections import defaultdict
D=8
n=D**4
ids=np.array(list(it.product(range(D),repeat=4))).T
flat=lambda x: np.ravel_multi_index(tuple(x),(D,)*4)
coeff=[88,77,16,24,24,16,380,40,-288,128,-525,760,-288,-525,884,-876,612,-756,128,760,-876,2060,-756,-172]
Q=sp.csr_matrix((n,n),dtype=np.int64)
for p,c in zip(it.permutations(range(4)),coeff):
 a=ids[list(p)].copy();b=ids.copy();a[1],b[1]=b[1].copy(),a[1].copy()
 Q+=sp.coo_matrix((np.full(n,c,dtype=np.int64),(flat(a),flat(b))),shape=(n,n)).tocsr()
assert (Q-Q.T).nnz==0
I=sp.eye(D**2,dtype=np.int64,format='csr');ij=np.array(list(it.product(range(D),repeat=2))).T
F=sp.coo_matrix((np.ones(D**2,dtype=np.int64),(np.arange(D**2),ij[1]*D+ij[0])),shape=I.shape).tocsr()
u=sp.csr_matrix((np.ones(D,dtype=np.int64),(np.arange(D)*(D+1),np.zeros(D,dtype=int))),shape=(D**2,1))
J0=sp.kron(5*I-3*F,18*I+37*u@u.T,format='csr');p=flat(ids[[0,2,1,3]]);J=40*J0[p,:][:,p]
U=sp.kron(u,I,format='csr');assert ((J-Q)@U).nnz==0
print('Exact Hermiticity and anchor PASS')
def pt(M):
 M=M.tocoo();a=ids[:,M.row].copy();b=ids[:,M.col].copy();a[:2],b[:2]=b[:2].copy(),a[:2].copy();return sp.coo_matrix((M.data,(flat(a),flat(b))),shape=M.shape).tocsr()
def psd(A):
 A=[[R(int(x)) for x in row] for row in A]
 for i in range(len(A)):
  v=A[i][i];assert v>=0
  if not v:assert all(A[i][j]==0 for j in range(i+1,len(A)));continue
  for j in range(i+1,len(A)):
   if A[i][j]==0:continue
   for k in range(j,len(A)):
    A[j][k]-=A[i][j]*A[i][k]/v
 return True
for M,sign,name in [(J+Q,[-1,1,-1,-1],'J+Q'),(J-Q,[-1,1,-1,-1],'J-Q'),(pt(Q),[1,-1,-1,-1],'Q input PT')]:
 assert (M-M.T).nnz==0
 w=sum(s*np.eye(D,dtype=int)[j] for s,j in zip(sign,ids));groups=defaultdict(list)
 for i,v in enumerate(w):groups[tuple(v)].append(i)
 coo=M.tocoo();assert np.all(w[coo.row]==w[coo.col]);rep={}
 for key,ls in groups.items():rep.setdefault(tuple(sorted(key)),ls)
 for ls in groups.values():psd(M[ls,:][:,ls].toarray())
 print(name,'PASS',len(groups),'blocks, representatives',sorted(map(len,rep.values())))
