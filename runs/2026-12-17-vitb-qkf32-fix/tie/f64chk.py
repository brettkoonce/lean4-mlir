# Is the f32 gradient itself trustworthy at these weights?  JAX f32 vs JAX f64 on the same 64 rows.
import os, sys, importlib.util, numpy as np
os.environ['JAX_ENABLE_X64'] = '1'
gen, binp = sys.argv[1:3]
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
params = ref.init_params_from_file(binp)
x = np.load('x.npy')[:64]; t = np.load('t.npy')[:64]; ts = t*0.9 + 0.1/1000
MK = np.load('masks.npy')[:, :64]; _cur = {}
def _db(branch, drop_key, keep_prob):
    i = _cur['i']; _cur['i'] += 1
    return branch * _cur['m'][i].reshape((branch.shape[0],) + (1,) * (branch.ndim - 1)).astype(branch.dtype)
ref._drop_branch = _db
ref.mm = lambda a, b: a @ b
def _loss(p, a, b, m):
    _cur['i'] = 0; _cur['m'] = m
    return ref.loss_fn(p, a, b, jax.random.PRNGKey(0))
vg = jax.jit(jax.value_and_grad(_loss))
res = {}
for name, dt in (('f32', np.float32), ('f64', np.float64)):
    p = jax.tree.map(lambda a: jnp.asarray(np.asarray(a), dt), params)
    l, g = vg(p, jnp.asarray(x, dt), jnp.asarray(ts, dt), jnp.asarray(MK, dt))
    leaves = [np.asarray(a, np.float64) for grp in g for a in grp]
    print(name, 'loss', float(l), 'grad dtype', g[0][0].dtype); res[name] = leaves
c = lambda a, b: float(a.ravel() @ b.ravel() / np.linalg.norm(a) / np.linalg.norm(b))
names = ['wConv','bConv','cls','pos','b0_g1','b0_bt1','b0_Wq','b0_bq','b0_Wk','b0_bk','b0_Wv','b0_bv','b0_Wo','b0_bo','b0_g2','b0_bt2','b0_Wfc1','b0_bfc1','b0_Wfc2','b0_bfc2']
for i, n in enumerate(names): print('%-8s cos(f32,f64) %.6f   |f64| %.3e'%(n, c(res['f32'][i], res['f64'][i]), np.linalg.norm(res['f64'][i])))
a = np.concatenate([v.ravel() for v in res['f32']]); b = np.concatenate([v.ravel() for v in res['f64']]); print('whole cos', c(a, b))
np.save(sys.argv[3], b.astype(np.float64))
