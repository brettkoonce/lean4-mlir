# JAX reference: G = g1 + g2 (each the mean-loss gradient of one 512-row micro-batch), flat in .bin order.
import os, sys, importlib.util, numpy as np
gen, binp, out = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import jax, jax.numpy as jnp
if binp == 'INIT':
    params = ref.init_params(jax.random.PRNGKey(314159)); ref.params_to_file(params, 'init.bin'); binp = 'init.bin'
params = ref.init_params_from_file(binp)
x = np.load('x.npy'); t = np.load('t.npy'); ts = t*0.9 + 0.1/1000   # timm folds smoothing into the mixed target
vg = jax.jit(jax.value_and_grad(lambda p, a, b: ref.loss_fn(p, a, b, None)))
G = None; losses = []
for mb in range(2):
    g = None; l = 0.0
    for c in range(8):
        s = slice(mb*512 + c*64, mb*512 + (c+1)*64)
        lc, gc = vg(params, jnp.asarray(x[s]), jnp.asarray(ts[s]))
        l += float(lc)/8; g = gc if g is None else jax.tree.map(jnp.add, g, gc)
    g = jax.tree.map(lambda a: a/8, g); losses.append(l)
    G = g if G is None else jax.tree.map(jnp.add, G, g)
ref.params_to_file(G, out); print('jax micro-batch losses', losses)
