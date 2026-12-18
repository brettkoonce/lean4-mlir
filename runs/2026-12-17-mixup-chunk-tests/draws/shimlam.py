# shim-only: mixup lambda against Beta(a,a) over several seeds (is the 0.515 mean at seed 42 a fluctuation?)
import os, sys, re, textwrap, numpy as np
from scipy import stats
ss = open(sys.argv[1]).read(); body = textwrap.dedent(ss[ss.index("    _MIX_BLK = 8"):ss.index("    def _emit(")])
a = float(re.search(r"SHIM_MIXUP_ALPHA', '([0-9.]+)'", ss).group(1)); os.environ['SHIM_MIX_CHUNK'] = '0'
tt = np.zeros((2, 1000), np.float32); tt[[0, 1], [0, 1]] = 1
for seed in (42, 7, 1234, 99):
    g = dict(np=np, sys=sys, os=os, _MIX_ON=True, _MIX_MODE='both', _MIX_A=a, _CUT_A=1.0, _IMG_SIZE=8, _SHIM_SEED=seed); exec(body, g)
    L = []
    for st in range(20000):
        if np.random.default_rng([seed, st]).random() < 0.5: continue
        L.append(float(g['_mix'](np.zeros((2, 192), np.float32), tt.copy(), st)[1][0, 0]))
    L = np.array(L); k = stats.kstest(L, stats.beta(a, a).cdf)
    print(f'seed {seed}: n {len(L)} mean {L.mean():.4f} median {np.median(L):.4f}  KS vs Beta({a},{a}) D {k.statistic:.4f} p {k.pvalue:.3f}')
