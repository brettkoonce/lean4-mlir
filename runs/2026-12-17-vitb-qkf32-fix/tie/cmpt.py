import re, sys, numpy as np
mlir, tag = sys.argv[1:3]
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)][1:201]
L={k:np.fromfile(f'{tag}_{f}.bin',np.float32).astype(np.float64) for k,f in (('ver','G'),('jbf','Gref'),('j32','Gref32'))}
c=lambda a,b: a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-300)
off=0; rows=[]
for n,s in args:
    k=int(np.prod(s)); sl=slice(off,off+k); off+=k
    a,b,t=L['ver'][sl],L['jbf'][sl],L['j32'][sl]
    rows.append((c(a,t),n,s,c(b,t),np.linalg.norm(a)/np.linalg.norm(t),np.linalg.norm(b)/np.linalg.norm(t),np.linalg.norm(t)))
print('worst 25 tensors by cos(ver,jax32):  name shape cos(ver,j32) cos(jbf,j32) |ver|/|j32| |jbf|/|j32| |j32|')
for r in sorted(rows)[:25]: print('%-14s %-16s %.5f  %.5f  %.4f  %.4f  %.3e'%(r[1],str(r[2]),r[0],r[3],r[4],r[5],r[6]))
print('worst norm ratio:', sorted((abs(np.log(r[4])),r[1],r[4]) for r in rows)[-5:])
