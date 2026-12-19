# block-0 (and every block's) max |attention score| in f32, eval forward (no drop path), 16 val rows
import os, sys, importlib.util, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
gen = sys.argv[1]; N = 16
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
xp = os.path.join(os.path.dirname(__file__), 'x.npy')
if not os.path.exists(xp):
    it = ref.build_imagenet_iter('validation', N, False, False)
    x, _ = next(iter(it)); np.save(xp, np.asarray(x))
x0 = jnp.asarray(np.load(xp)); ref.DT = jnp.float32
ref._drop_branch = lambda branch, key, keep: branch
for binp in sys.argv[2:]:
    params = ref.init_params_from_file(binp)
    x = x0.reshape(N, 3, 14, 16, 14, 16).transpose(0, 2, 4, 1, 3, 5).reshape(N, 196, 768)
    x = jnp.matmul(x, params[0][0].reshape(768, -1).T) + params[0][1]
    x = jnp.concatenate([jnp.broadcast_to(params[1][0], (N, 1, 768)), x], axis=1) + params[2][0]
    out = []
    for b in range(12):
        idx = 3 + 8*b; g1, b1 = params[idx]; x2 = ref.layer_norm(x, g1, b1)
        q = (jnp.matmul(x2, params[idx+1][0].T) + params[idx+1][1]).reshape(N, 197, 12, 64).transpose(0, 2, 1, 3)
        k = (jnp.matmul(x2, params[idx+2][0].T) + params[idx+2][1]).reshape(N, 197, 12, 64).transpose(0, 2, 1, 3)
        s = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / 8.0
        out.append(float(jnp.abs(s).max()))
        x = ref.transformer_block(params, x, idx, 12, jax.random.PRNGKey(0), 1.0)
    print(os.path.basename(binp), 'max|score| blk0 %.0f  blk1 %.0f  blk2 %.0f  max over blocks %.0f' % (out[0], out[1], out[2], max(out)), flush=True)
