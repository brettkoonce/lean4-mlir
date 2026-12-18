import sys, re, numpy as np
mlir, binp, tag, gref = sys.argv[1:5]
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)][1:201]
th0 = np.fromfile(binp, np.float32); Gr = np.fromfile(gref, np.float32).astype(np.float64)
L = {k: np.fromfile(f'{tag}_{k}.bin', np.float32).astype(np.float64) for k in ('theta', 'm', 'v', 'G', 'ema')}
G = L['G']; rel = lambda a, b: np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)
print(f"G: |ver| {np.linalg.norm(G):.5e} |jax| {np.linalg.norm(Gr):.5e} rel {rel(G, Gr):.3e} cos {G@Gr/np.linalg.norm(G)/np.linalg.norm(Gr):.6f}")
print(f"m vs 0.05·G_ver {rel(L['m'], 0.05*G):.2e}   v vs 0.00025·G_ver² {rel(L['v'], 0.00025*G*G):.2e}")
# the reference update from the JAX gradient: grads = G/2, t = 1
g = Gr/2; mh = (0.1*g)/0.1; vh = (0.001*g*g)/0.001
off = 0; wd = np.zeros_like(Gr); rows = []
for n, s in args:
    k = int(np.prod(s)); sl = slice(off, off+k); off += k
    if len(s) > 1 and s != (197, 768): wd[sl] = 0.05
    rows.append((rel(G[sl], Gr[sl]), n, np.linalg.norm(Gr[sl]), np.linalg.norm(G[sl])))
thr = th0 - 1e-3*(mh/(np.sqrt(vh)+1e-8) + wd*th0)
dv = L['theta'] - th0; dr = thr - th0
print(f"Δθ: |ver| {np.linalg.norm(dv):.5e} |jax| {np.linalg.norm(dr):.5e} rel {rel(dv, dr):.3e} cos {dv@dr/np.linalg.norm(dv)/np.linalg.norm(dr):.6f}  sign-agree {np.mean(np.sign(dv)==np.sign(dr)):.4f}")
print(f"ema vs 0.99996·θ0+4e-5·θ'_ver: {rel(L['ema']-th0, 4e-5*dv):.2e}")
rows.sort(reverse=True); print('worst tensors by gradient rel error:'); [print(f'   {r:.3e}  {n:10s} |jax| {a:.3e} |ver| {b:.3e}') for r, n, a, b in rows[:8]]
print('median tensor rel', np.median([r[0] for r in rows]))
