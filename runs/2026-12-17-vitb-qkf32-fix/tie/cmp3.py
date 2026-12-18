import re, sys, numpy as np
mlir, tag = sys.argv[1:3]
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)][1:201]
L={k:np.fromfile(f'{tag}_{f}.bin',np.float32).astype(np.float64) for k,f in (('ver','G'),('jbf','Gref'),('j32','Gref32'))}
c=lambda a,b: a@b/np.linalg.norm(a)/np.linalg.norm(b)
print(tag,'whole gradient cos:  ver~jax32 %.5f   jaxbf16~jax32 %.5f   ver~jaxbf16 %.5f'%(c(L['ver'],L['j32']),c(L['jbf'],L['j32']),c(L['ver'],L['jbf'])))
off=0; blk={}
for n,s in args:
    k=int(np.prod(s)); sl=slice(off,off+k); off+=k
    if n.endswith('bk'): continue
    mm=re.match(r'b(\d+)_',n); key=int(mm.group(1)) if mm else (-1 if n in('wConv','bConv','cls','pos') else 12)
    blk.setdefault(key,[]).append(sl)
print('block   cos(ver,jax32)  cos(jaxbf16,jax32)  |ver|/|j32|  |jbf|/|j32|  |j32|')
for key in sorted(blk):
    cat=lambda v: np.concatenate([v[s] for s in blk[key]])
    a,b,t=cat(L['ver']),cat(L['jbf']),cat(L['j32'])
    print(f"{'embed' if key<0 else 'head' if key==12 else key!s:6}  {c(a,t):.5f}         {c(b,t):.5f}           {np.linalg.norm(a)/np.linalg.norm(t):.3f}        {np.linalg.norm(b)/np.linalg.norm(t):.3f}        {np.linalg.norm(t):.3f}")
