import re, sys, numpy as np
mlir, ref32 = sys.argv[1:3]; others = sys.argv[3:]
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)][1:201]
T=np.fromfile(ref32,np.float32).astype(np.float64); O=[np.fromfile(f,np.float32).astype(np.float64) for f in others]
c=lambda a,b: a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-300)
off=0
for n,s in args:
    k=int(np.prod(s)); sl=slice(off,off+k); off+=k
    if off > 0 and (n in('wConv','bConv','cls','pos') or n.startswith('b0_') or n.startswith('b1_')):
        print('%-10s |f32| %.3e  '%(n,np.linalg.norm(T[sl])) + '  '.join('cos %7.4f ratio %6.3f'%(c(o[sl],T[sl]),np.linalg.norm(o[sl])/np.linalg.norm(T[sl])) for o in O))
