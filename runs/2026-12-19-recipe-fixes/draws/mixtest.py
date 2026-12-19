# usage: mixtest.py <jax trainer.py> <shim.py> <shim chunk rows or 0> <shim record rows> [N draws]
# Tier 1: structure of the JAX _mix_chunked at the trainer's real batch shape, and of the shim's _mix.
# Tier 2: the two paths' draw distributions (coin, mixup lambda, cutmix kept-area) against each other.
import os, sys, re, importlib.util, textwrap, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
gen, shimf, CH, REC = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
N = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
from scipy import stats
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
src = open(gen).read(); m_ts = re.search(r'^_TRAIN_SIZE = (\d+)', src, re.M); RES = int(m_ts.group(1)) if m_ts else 224; D = 3 * RES * RES; fails = []
def chk(ok, msg):
    print(('  PASS ' if ok else '  FAIL ') + msg)
    if not ok: fails.append(msg)
a_mix = float(re.search(r'def _mixup.*?beta\(key, ([0-9.]+)', src, re.S).group(1))
a_cut = float(re.search(r'def _cutmix.*?beta\(k1, ([0-9.]+)', src, re.S).group(1))
p_cut = float(re.search(r'random\(MIX_CHUNKS\) < ([0-9.]+)', src).group(1))
m_ga = re.search(r'^GRAD_ACCUM = (\d+)', src, re.M); ga = int(m_ga.group(1)) if m_ga else 1
m_ls = re.search(r'def _mixup.*?one_hot\(y, 1000\) \* \(1\.0 - ([0-9.]+)\)', src[:src.index('def _mix_chunked')], re.S); LS = float(m_ls.group(1)) if m_ls else 0.0
unsm = lambda t: (np.asarray(t, np.float64) - LS / 1000) / (1.0 - LS)   # the trainer folds smoothing into the mixed target; undo it to read lambda
C = ref.MIX_CHUNKS; MB = int((re.search(r'MICRO_BATCH = \((\d+) //', src) or re.search(r'BATCH_SIZE = \((\d+) //', src)).group(1)); B = MB * ga
print(f'JAX {os.path.basename(gen)}: BATCH_SIZE {B}, MIX_CHUNKS {C} -> {B//C} rows a chunk, GRAD_ACCUM {ga}, mixup a={a_mix}, cutmix a={a_cut}, p(cutmix)={p_cut}, label smoothing folded into the target {LS}')
chk(MB % (B // C) == 0, f'chunks tile the {MB}-row accumulation micro-batch ({MB // (B // C)} chunk(s) each)')

def structure(xm, ym, y, n, cuts, tag):
    """xm [B,D] rows were constant images of value row+1; y distinct inside a chunk."""
    B = xm.shape[0]; lams = []; ok_lab = ok_one = ok_pix = ok_mode = ok_sum = True; maskdiff = 0
    for c in range(B // n):
        s = c * n; lam_c = None
        for j in range(n):
            i, p = s + j, s + n - 1 - j
            row = ym[i]; nz = set(np.nonzero(np.abs(row) > 2e-6)[0].tolist())
            ok_sum &= abs(row.sum() - 1.0) < 1e-5
            w = row[y[i]] if i != p else 1.0
            if not (nz <= {int(y[i]), int(y[p])}): ok_lab = False
            if abs(row[y[p]] - (1.0 - w)) > 1e-5 and i != p: ok_lab = False
            if lam_c is None: lam_c = w
            ok_one &= abs(w - lam_c) < 2e-6
            own, par = np.float32(i + 1), np.float32(p + 1); px = xm[i]
            if cuts[c]:
                isown = px == own; ispar = px == par
                ok_mode &= bool(np.all(isown | ispar))
                ok_pix &= abs(isown.mean() - w) < 2e-5          # the label follows the pasted area
                if j == 0: m0 = isown
                elif j < n // 2: maskdiff += int(np.sum(isown != m0))
            else:
                want = w * own + (1 - w) * par
                ok_pix &= bool(np.allclose(px, want, rtol=2e-5, atol=1e-3)); ok_mode &= bool(np.ptp(px) < 1e-3 * max(1, want))
        lams.append(float(lam_c))
    chk(ok_sum, f'{tag}: every row of the target sums to 1')
    chk(ok_lab, f'{tag}: each row mixes only with its mirror row inside its own {n}-row chunk')
    chk(ok_one, f'{tag}: one lambda per chunk')
    chk(ok_mode, f'{tag}: each chunk is wholly Mixup or wholly CutMix as its coin says')
    chk(ok_pix and maskdiff == 0, f'{tag}: pixels match the target weights (one box per CutMix chunk)')
    if len(lams) > 1: chk(len(set(np.round(lams, 6))) > 1, f'{tag}: chunks drew different lambdas {np.round(lams, 3).tolist()}')

# ---- tier 1, JAX at the real batch shape
y = (np.arange(B) % 1000).astype(np.int32)
x = np.repeat((np.arange(B, dtype=np.float32) + 1)[:, None], D, 1)
cuts = (np.arange(C) % 2).astype(bool)
xm, ym = ref._mix_chunked(jnp.asarray(x), jnp.asarray(y), jax.random.fold_in(jax.random.PRNGKey(314159), 7), jnp.asarray(cuts))
structure(np.asarray(xm), unsm(ym), y, B // C, cuts, f'JAX [{B} rows]')
del x, xm, ym

# ---- the shim's own _mix, lifted out of _main
ss = open(shimf).read()
body = textwrap.dedent(ss[ss.index("    _MIX_BLK = 8"):ss.index("    def _emit(")])
sa_mix = float(re.search(r"SHIM_MIXUP_ALPHA', '([0-9.]+)'", ss).group(1)); sa_cut = float(re.search(r"SHIM_CUTMIX_ALPHA', '([0-9.]+)'", ss).group(1))
sp_cut = float(re.search(r"rng\.random\(\) < ([0-9.]+)", ss).group(1))
def shim_mix(chunk, seed=42):
    os.environ['SHIM_MIX_CHUNK'] = str(chunk)
    g = dict(np=np, sys=sys, os=os, _MIX_ON=True, _MIX_MODE='both', _MIX_A=sa_mix, _CUT_A=sa_cut, _IMG_SIZE=RES, _RES=RES, _TRAIN_SIZE=RES, _SHIM_SEED=seed)
    exec(body, g); return g['_mix']
print(f'shim {os.path.basename(shimf)}: {REC}-row record, drawn per {CH or REC} rows, mixup a={sa_mix}, cutmix a={sa_cut}, p(cutmix)={sp_cut}')
chk((sa_mix, sa_cut, sp_cut) == (a_mix, a_cut, p_cut), 'the two paths carry the same alphas and switch probability')
chk((CH or REC) == B // C, f'the two paths draw over the same number of rows ({CH or REC} vs {B//C})')
mix = shim_mix(CH)
def shim_coin(seed, step, c):   # the shim's first draw of a chunk, by its own seeding rule
    return bool(np.random.default_rng([seed, step] + ([c] if c else [])).random() < sp_cut)
ys = (np.arange(REC) % 1000); t = np.zeros((REC, 1000), np.float32); t[np.arange(REC), ys] = 1
n = CH or REC
for step in range(64):   # find a record whose chunks show both modes
    xs = np.repeat((np.arange(REC, dtype=np.float32) + 1)[:, None], D, 1)
    xo, to = mix(xs, t.copy(), step)
    cs = [shim_coin(42, step, c) for c in range(REC // n)]
    if REC // n == 1 or len(set(cs)) > 1: break
structure(xo, to, ys, n, cs, f'shim [{REC} rows, step {step}]')

# ---- tier 2: distributions. Both paths take the rows a chunk from the array shape, so 2-row chunks draw from the same laws.
jl = {False: [], True: []}; yb = np.arange(2 * C, dtype=np.int32); xb = jnp.zeros((2 * C, D), jnp.float32)
for st in range(N // C):
    cut = np.random.default_rng([314159, st]).random(C) < p_cut          # the trainer's own coin line
    _, ym = ref._mix_chunked(xb, jnp.asarray(yb), jax.random.fold_in(jax.random.PRNGKey(314159), st), jnp.asarray(cut))
    ym = unsm(ym)
    for c in range(C): jl[bool(cut[c])].append(float(ym[2 * c, yb[2 * c]]))
k = 2 if CH else 1; mix = shim_mix(2 if CH else 0); sl = {False: [], True: []}
ysm = np.arange(2 * k); tt = np.zeros((2 * k, 1000), np.float32); tt[np.arange(2 * k), ysm] = 1
for st in range(N // k):
    _, to = mix(np.zeros((2 * k, D), np.float32), tt.copy(), st)
    for c in range(k): sl[shim_coin(42, st, c)].append(float(to[2 * c, ysm[2 * c]]))
nj, ns = len(jl[True]) + len(jl[False]), len(sl[True]) + len(sl[False])
pj, ps = len(jl[True]) / nj, len(sl[True]) / ns
z = lambda p, n: abs(p - p_cut) / np.sqrt(p_cut * (1 - p_cut) / n)
print(f'draws: JAX {nj}, shim {ns};  CutMix share JAX {pj:.4f} (z {z(pj, nj):.2f}), shim {ps:.4f} (z {z(ps, ns):.2f})')
chk(z(pj, nj) < 3.5 and z(ps, ns) < 3.5, f'CutMix share is {p_cut} on both paths')
for cutm, name, a in ((False, 'Mixup lambda', a_mix), (True, 'CutMix kept area', a_cut)):
    J, S = np.array(jl[cutm]), np.array(sl[cutm]); ks = stats.ks_2samp(J, S)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    print(f'{name}: JAX mean {J.mean():.4f} quantiles {np.round(np.quantile(J, q), 3).tolist()} | shim mean {S.mean():.4f} quantiles {np.round(np.quantile(S, q), 3).tolist()} | KS D {ks.statistic:.4f} p {ks.pvalue:.3f}')
    chk(ks.pvalue > 0.001, f'{name}: the two paths draw from the same distribution (two-sample KS)')
    if not cutm:
        k1 = stats.kstest(J, stats.beta(a, a).cdf); k2 = stats.kstest(S, stats.beta(a, a).cdf)
        print(f'  against Beta({a},{a}): JAX D {k1.statistic:.4f} p {k1.pvalue:.3f}, shim D {k2.statistic:.4f} p {k2.pvalue:.3f}; exact 0 or 1: JAX {np.mean((J == 0) | (J == 1)):.4f}, shim {np.mean((S == 0) | (S == 1)):.4f}')
print('RESULT', 'FAIL: ' + '; '.join(fails) if fails else 'all checks pass')
