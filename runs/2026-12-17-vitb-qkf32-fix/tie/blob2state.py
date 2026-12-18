# verified full blob [θ|m|v|G|ema] at an epoch boundary -> JAX trainer .state.npz (params, (m, v, t), ema)
import os, sys, importlib.util, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
gen, blob, out, step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
R = 346270624; tr = {}
with open(blob, 'rb') as f:
    for i, k in enumerate(('theta', 'm', 'v', 'G', 'ema')):
        b = f.read(R)
        if k == 'G': continue
        open('_tmp_region.bin', 'wb').write(b); tr[k] = ref.init_params_from_file('_tmp_region.bin')
os.remove('_tmp_region.bin')
state = (tr['theta'], (tr['m'], tr['v'], jnp.float32(step)), tr['ema'])
ref.save_train_state(out, state, step)
print('min v', min(float(np.min(np.asarray(a))) for g in tr['v'] for a in g), ' |theta|', float(np.sqrt(sum((np.asarray(a, np.float64)**2).sum() for g in tr['theta'] for a in g))))
