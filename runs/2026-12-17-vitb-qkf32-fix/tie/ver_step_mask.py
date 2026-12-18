# Verified render, 4 replicas: micro-batch 1 (accumulate: lr 0, aup 0, akeep 0), micro-batch 2 (apply at lr 1e-3).
import os, sys, re, importlib.util, numpy as np
repo, mlir, binp, tag = sys.argv[1:5]
spec = importlib.util.spec_from_file_location('ds', repo + '/scripts/probes/bf16_device_step.py'); ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
g2 = ds._load_gate2(); ctxs = g2._lazy(); jax = ctxs[0]; jex = ctxs[1]
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
R = 4
exe = ds.compile_replicated(mlir, g2, ctxs, R)
devs = jex.backend.get_backend().local_devices()[:R]; rep = NamedSharding(Mesh(np.array(devs), ('d',)), P())
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)]
names = [n for n, _ in args]; P_ = names[1:201]; shp = dict(args)
assert names[201:401] == [p + 'm' for p in P_] and names[601:801] == [p + 'a' for p in P_] and names[801:1001] == [p + 'e' for p in P_]
theta = np.fromfile(binp, np.float32); off = 0; th = {}
for p in P_:
    n = int(np.prod(shp[p])); th[p] = theta[off:off+n].reshape(shp[p]); off += n
assert off == theta.size, (off, theta.size)
x = np.load('x.npy'); t = np.load('t.npy'); MK = np.load('masks.npy')
def same(a): return jax.make_array_from_single_device_arrays(a.shape, rep, [jax.device_put(a, d) for d in devs])
def per(parts): return jax.make_array_from_single_device_arrays(parts[0].shape, rep, [jax.device_put(a, d) for a, d in zip(parts, devs)])
state = {}
for p in P_:
    state[p] = same(th[p]); state[p+'e'] = same(th[p])
    for s in 'mva': state[p+s] = same(np.zeros(shp[p], np.float32))
def run(mb, sc):
    a = []
    for n in names:
        if n == 'x': a.append(per([x[mb*512 + r*128: mb*512 + (r+1)*128] for r in range(R)]))
        elif n == 'onehot': a.append(per([t[mb*512 + r*128: mb*512 + (r+1)*128] for r in range(R)]))
        elif n in sc: a.append(same(np.float32(sc[n]).reshape(())))
        elif n.startswith('dp'): a.append(per([MK[int(n[2:]), mb*512 + r*128: mb*512 + (r+1)*128] for r in range(R)]))
        else: a.append(state[n])
    outs = exe.execute_sharded(a).disassemble_into_single_device_arrays()
    for i, n in enumerate(names[1:1001]):
        state[n] = jax.make_array_from_single_device_arrays(shp[n], rep, outs[i])
    return [float(np.asarray(o)) for o in outs[1000]], outs
l1, o1 = run(0, dict(lr=0.0, bc1=0.1, bc2=0.001, aup=0.0, akeep=0.0, emad=1.0, oemad=0.0))
flat = lambda sfx, dev=0: np.concatenate([np.asarray(state[p+sfx].addressable_shards[dev].data).ravel() for p in P_])
th1 = flat(''); print('accumulate step: per-replica loss', l1, ' max|θ1-θ0|', float(np.abs(th1 - theta).max()), ' max|m|', float(np.abs(flat('m')).max()), ' max|v|', float(np.abs(flat('v')).max()), ' max|E-θ0|', float(np.abs(flat('e') - theta).max()))
flat('a').tofile(tag + '_G1.bin')
l2, o2 = run(1, dict(lr=1e-3, bc1=0.1, bc2=0.001, aup=1.0, akeep=1.0, emad=0.99996, oemad=0.00004))
print('apply step: per-replica loss', l2)
for sfx, nm in (('', 'theta'), ('m', 'm'), ('v', 'v'), ('a', 'G'), ('e', 'ema')): flat(sfx).tofile(f'{tag}_{nm}.bin')
d = max(float(np.abs(flat('a', 0) - flat('a', r)).max()) for r in range(1, R)); print('replica spread of G', d, ' of θ', max(float(np.abs(flat('', 0) - flat('', r)).max()) for r in range(1, R)))
