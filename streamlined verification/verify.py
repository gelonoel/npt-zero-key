"""One entry point for finite certificate and state checks, dimensions 3--7 (see README)."""
import argparse, os, subprocess, sys
from pathlib import Path
from fractions import Fraction as F
from math import comb
ROOT = Path(__file__).resolve().parent
PARAMS = {
    3: (12,F(-1080,1109),F(42010,2823),62500),
    4: (7,F(-889,922),F(6049,752),8500),
    5: (2,F(-6,7),F(53,20),62),
    6: (2,F(-3,4),F(13,4),45),
    7: (1,F(-31,50),F(48,25),37),
}
def simpler_states(d):
    k,b,c,m = PARAMS[d]
    r = comb(d+k-1,k); h = F(r,d)
    t0 = F(r*(k+d),k*d*(d+1)); a0 = (h-t0)/d
    a = r+h*(b+c)+b*c*a0; f = b*c*t0
    assert a > abs(f) and a+d*f < 0
    alpha = F(d)-F(1,m)-a/(-f)
    assert alpha > 0
    for label,(a,b,z) in [('Werner',(d*m-1,-m,0)),('canonical',(2*d*m-2,-2*m,1))]:
        den = d*d*a+d*b+d*z
        assert den>0 and a>abs(b) and a+d*b+z==-1
        print(f'  simplified {label}: ({a} I {b:+d} F {z:+d} Delta)/{den}; min PT = -1/{den}',flush=True)
    print('  Positive separable addition (exact):',alpha,flush=True)
def run(script,*args):
    env=os.environ.copy(); env['OPENBLAS_NUM_THREADS']=env.get('NPT_THREADS','2'); env['OMP_NUM_THREADS']=env.get('NPT_THREADS','2')
    env.pop('PYTHONOPTIMIZE',None)
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,env=env,check=True)
def main():
    if sys.flags.optimize: raise SystemExit('Do not run with -O; verification uses assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dimensions',nargs='*',type=int,help='3, 4, 5, 6, or 7 (default: all)')
    parser.add_argument('--eigenvalues',action='store_true',help='print numerical eigenvalue estimates for d=3,4 (diagnostic only)')
    parser.add_argument('--dephasing',action='store_true',help='also run historical d=5,6 dephasing test (not needed for the paper)')
    args=parser.parse_args()
    ds=args.dimensions or [3,4,5,6,7]
    if any(d not in PARAMS for d in ds): parser.error('choose dimensions 3 through 7')
    for d in dict.fromkeys(ds):
        print(f'\n=== Dimension {d}: certificate ===',flush=True)
        if d in (3,4): run('verify_improvement.py',d,*(['--eigenvalues'] if args.eigenvalues else []))
        elif d in (5,6): run('verify_tensor_square.py',ROOT/f'tensor_square_d{d}_certificate.json',*(['--dephasing'] if args.dephasing else []))
        elif d==7: run('verify_faisal_d7.py')
        print('=== Analytic mixtures used in the note ===',flush=True)
        simpler_states(d)
    print('\nPASS: all requested certificate and state checks completed. Analytical implications (not tested by this code): all-copy coherence bound, Faisal arXiv:2611.34921v1; zero distillable key, Theorem 1 of the accompanying manuscript (Faisal Lemma 5 and OpenAI Theorem 5.3); mixtures, Proposition 1.',flush=True)
if __name__=='__main__': main()
