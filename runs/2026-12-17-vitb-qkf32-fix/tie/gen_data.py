# One real, augmented 1024-row train batch + soft (unsmoothed) mixed targets, mixed per 512 rows.
import os, sys, numpy as np
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, sys.argv[1])
import generated_vit_tiny_imagenet_shim as shim
it = iter(shim.build_imagenet_iter('train', 1024, True, True))
x, y = next(it)
x = np.array(x, np.float32); y = np.asarray(y)
t = np.zeros((1024, 1000), np.float32); t[np.arange(1024), y] = 1
rng = np.random.default_rng(7)
for c in range(2):
    s = slice(c*512, (c+1)*512); lam = np.float32(rng.beta(0.8, 0.8))
    x[s] = lam*x[s] + (1-lam)*x[s][::-1]; t[s] = lam*t[s] + (1-lam)*t[s][::-1]
np.save('x.npy', x); np.save('t.npy', t); print('ok', x.shape, x.mean(), x.std(), t.sum(1)[:3])
