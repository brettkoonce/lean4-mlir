# JAX reference: G = g1 + g2 (each the mean-loss gradient of one 512-row micro-batch), flat in .bin order.
import os, sys, importlib.util, numpy as np
gen, binp, out = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
if os.environ.get("F32"): ref.DT = jnp.float32; print("reference forward in f32")
if binp == 'INIT':
    params = ref.init_params(jax.random.PRNGKey(314159)); ref.params_to_file(params, 'init.bin'); binp = 'init.bin'
params = ref.init_params_from_file(binp)
x = np.load('x.npy'); t = np.load('t.npy'); ts = t*0.9 + 0.1/1000   # timm folds smoothing into the mixed target
MK = np.load('masks.npy'); _cur = {}
def _db(branch, drop_key, keep_prob):
    i = _cur['i']; _cur['i'] += 1
    return branch * _cur['m'][i].reshape((branch.shape[0],) + (1,) * (branch.ndim - 1))
ref._drop_branch = _db
SEL = os.environ.get("SEL", "")
f32mm = lambda a, b: a @ b
def _mhsa(x, wq, bq, wk, bk, wv, bv, wo, bo, n_heads):
    B, N, D = x.shape; hd = D // n_heads
    mproj = f32mm if SEL in ("B", "C") else ref.mm
    mscore = f32mm if SEL in ("A", "B", "C") else ref.mm
    mrest = f32mm if SEL == "C" else ref.mm
    q = (mproj(x, wq.T) + bq).reshape(B, N, n_heads, hd).transpose(0, 2, 1, 3)
    k = (mproj(x, wk.T) + bk).reshape(B, N, n_heads, hd).transpose(0, 2, 1, 3)
    v = (mrest(x, wv.T) + bv).reshape(B, N, n_heads, hd).transpose(0, 2, 1, 3)
    attn = jax.nn.softmax(mscore(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(jnp.float32(hd)), axis=-1)
    out = mrest(attn, v).transpose(0, 2, 1, 3).reshape(B, N, D)
    return mrest(out, wo.T) + bo
if SEL: ref.mhsa = _mhsa; print("SEL", SEL)
def _loss(p, a, b, m):
    _cur['i'] = 0; _cur['m'] = m
    l = ref.loss_fn(p, a, b, jax.random.PRNGKey(0)); assert _cur['i'] == 24, _cur['i']; return l
vg = jax.jit(jax.value_and_grad(_loss))
G = None; losses = []
for mb in range(2):
    g = None; l = 0.0
    for c in range(8):
        s = slice(mb*512 + c*64, mb*512 + (c+1)*64)
        lc, gc = vg(params, jnp.asarray(x[s]), jnp.asarray(ts[s]), jnp.asarray(MK[:, s]))
        l += float(lc)/8; g = gc if g is None else jax.tree.map(jnp.add, g, gc)
    g = jax.tree.map(lambda a: a/8, g); losses.append(l)
    G = g if G is None else jax.tree.map(jnp.add, G, g)
ref.params_to_file(G, out); print('jax micro-batch losses', losses)
