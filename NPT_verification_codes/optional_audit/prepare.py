import json,itertools,math
from pathlib import Path
p=json.loads(Path('../d3_k12_flag_certificate.json').read_text());k=p['k'];N=2*k+2
occ=[tuple(t.count(i) for i in range(3)) for t in itertools.combinations_with_replacement(range(3),k)]
rows=[(a,b,x,y) for a,b,x,y in itertools.product(occ,occ,range(3),range(3)) if tuple(-a[i]+b[i]+(x==i)+(y==i) for i in range(3))==(1,1,0)]
def g(i):
 j=i%N;return (0 if j<k else 1 if j<2*k else 2+j-2*k)+4*(i>=N)
assert p['d']==3 and p['k']==12 and p['r']==91
assert len(p['basis'])==len(p['D_numerators'])==len(p['T_numerators'])==398
for pairing in p['basis']:
 assert sorted(i for e in pairing for i in e)==list(range(2*N))
 assert all((g(a) in (4,1,2,3)) != (g(b) in (4,1,2,3)) for a,b in pairing)
maxmult=max(math.factorial(k)//math.prod(math.factorial(i) for i in a) for a in occ)
assert maxmult**4<2**63
assert max(map(abs,p['D_numerators']+p['T_numerators']))<2**63
assert len(rows)==716 and p['denominator']>0
assert 398*maxmult**4*max(map(abs,p['D_numerators']+p['T_numerators']))<2**127
with open('input.txt','w') as f:
 print(len(rows),len(p['basis']),file=f)
 for a,b,x,y in rows:print(*a,*b,x,y,file=f)
 for d,t,pair in zip(p['D_numerators'],p['T_numerators'],p['basis']):print(d,t,len(pair),*(g(x) for e in pair for x in e),file=f)
