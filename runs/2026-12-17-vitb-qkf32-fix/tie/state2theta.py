import sys, numpy as np
d = np.load(sys.argv[1]); out = []
for i in range(200):
    a = d[f'l{i}'].astype(np.float32)
    if a.ndim == 2 and a.shape != (197, 768): a = a.T   # dense W is stored transposed in the .bin layout
    out.append(np.ascontiguousarray(a).ravel())
a = np.concatenate(out); assert a.nbytes == 346270624, a.nbytes; a.tofile(sys.argv[2])
