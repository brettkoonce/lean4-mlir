# Block-by-block forward in f32 and in bf16-matmul (CPU), same weights, same rows, same drop masks.
import os, sys, importlib.util, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
gen, binp, maskf = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 8
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
params = ref.init_params_from_file(binp)
x0 = jnp.asarray(np.load('x.npy')[:N]); MK = jnp.asarray(np.load(maskf)[:, :N])
cur = {}
def _db(branch, drop_key, keep_prob):
    i = cur['i']; cur['i'] += 1
    return branch * MK[i].reshape((branch.shape[0],) + (1,) * (branch.ndim - 1))
ref._drop_branch = _db
def run(dt):
    ref.DT = dt; cur['i'] = 0; outs = []; sc = []
    x = x0.reshape(-1, 3, 224, 224)
    x = x.reshape(N, 3, 14, 16, 14, 16).transpose(0, 2, 4, 1, 3, 5).reshape(N, 196, 768)
    x = jnp.matmul(x, params[0][0].reshape(768, -1).T) + params[0][1]
    x = jnp.concatenate([jnp.broadcast_to(params[1][0], (N, 1, 768)), x], axis=1) + params[2][0]
    outs.append(x)
    for b in range(12):
        idx = 3 + 8*b
        # attention scores of this block, for the record
        g1, b1 = params[idx]; x2 = ref.layer_norm(x, g1, b1)
        q = (ref.mm(x2, params[idx+1][0].T) + params[idx+1][1]).reshape(N, 197, 12, 64).transpose(0, 2, 1, 3)
        k = (ref.mm(x2, params[idx+2][0].T) + params[idx+2][1]).reshape(N, 197, 12, 64).transpose(0, 2, 1, 3)
        s = ref.mm(q, k.transpose(0, 1, 3, 2)) / 8.0
        sc.append((float(jnp.abs(s).max()), float((s.max(-1) - jnp.sort(s, -1)[..., -2]).mean()), float(jnp.linalg.norm(q, axis=-1).mean()), float(jnp.linalg.norm(k, axis=-1).mean())))
        x = ref.transformer_block(params, x, idx, 12, jax.random.PRNGKey(0), 0.5)
        outs.append(x)
    return outs, sc
o32, s32 = run(jnp.float32); obf, sbf = run(jnp.bfloat16)
print('stage   |x| per token (mean / max)   rel err of bf16 stream   max|score|  top1-top2 gap   |q|   |k|   (scores: f32 run)')
for i, (a, b) in enumerate(zip(o32, obf)):
    tn = jnp.linalg.norm(a, axis=-1)
    extra = '' if i == 0 else '   %8.1f   %6.2f   %7.1f %7.1f' % s32[i-1]
    print(f"{'embed' if i == 0 else 'blk%2d' % (i-1)}   {float(tn.mean()):8.2f} / {float(tn.max()):8.2f}        {float(jnp.linalg.norm(a-b)/jnp.linalg.norm(a)):.4f}        {extra}")
