import os, sys, importlib.util, numpy as np
os.environ['JAX_PLATFORMS']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
gen=sys.argv[1]; files=sys.argv[2:]
spec=importlib.util.spec_from_file_location('ref',gen); ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
P=[ref.init_params_from_file(f) for f in files]
names=['patchW','patchb','cls','pos']
sub=['ln1.g','ln1.b','q.W','q.b','k.W','k.b','v.W','v.b','o.W','o.b','ln2.g','ln2.b','fc1.W','fc1.b','fc2.W','fc2.b']
flat=[[np.asarray(t) for grp in p for t in grp] for p in P]
print(len(flat[0]),'tensors')
def nm(i):
    if i<4: return names[i]
    j=i-4
    if j<192: return 'b%d.%s'%(j//16,sub[j%16])
    return ['lnf.g','lnf.b','head.W','head.b'][j-192]
show=set(range(4))|set(range(4,4+32))|set(range(4+16*5,4+16*6))|set(range(4+16*11,200))
for i in range(len(flat[0])):
    if i in show: print('%-10s %-14s'%(nm(i),str(flat[0][i].shape)),'  '.join('%9.3f'%np.linalg.norm(f[i]) for f in flat), '  |max| '+'  '.join('%8.3f'%np.abs(f[i]).max() for f in flat))
print('total', '  '.join('%9.2f'%np.sqrt(sum((t.astype(np.float64)**2).sum() for t in f)) for f in flat))
