import re, sys, numpy as np
mlir, ref32 = sys.argv[1:3]; others = sys.argv[3:]
sig = re.search(r"func\.func\s+(?:public\s+)?@[\w.]+\((.*?)\)\s*->", open(mlir).read(), re.S).group(1)
args = [(n, tuple(int(d) for d in s.split('x') if d)) for n, s in re.findall(r'%(\w+): tensor<([0-9x]*)f32>', sig)][1:201]
T=np.fromfile(ref32,np.float32).astype(np.float64); O=[np.fromfile(f,np.float32).astype(np.float64) for f in others]
c=lambda a,b: a@b/np.linalg.norm(a)/np.linalg.norm(b)
off=0; blk={}
for n,s in args:
    k=int(np.prod(s)); sl=slice(off,off+k); off+=k
    if n.endswith('bk'): continue
    mm=re.match(r'b(\d+)_',n); key=int(mm.group(1)) if mm else (-1 if n in('wConv','bConv','cls','pos') else 12)
    blk.setdefault(key,[]).append(sl)
print('cos vs f32:  whole  ' + '  '.join('%8.4f'%c(o,T) for o in O), '   <-', ' '.join(others))
for key in sorted(blk):
    cat=lambda v: np.concatenate([v[s] for s in blk[key]])
    print(f"{'embed' if key<0 else 'head' if key==12 else key!s:6}             "+'  '.join('%8.4f'%c(cat(o),cat(T)) for o in O))
