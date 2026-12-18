# Experiment only: move just the query/key/score path to f32 — the Wq/Wk projections, q·kᵀ, and their backward dots.
import re, sys, collections
src, dst = sys.argv[1:3]
L = open(src).read().split('\n')
conv = re.compile(r'^(\s*)%(\w+) = stablehlo\.convert %(\w+) : \((tensor<[^>]*>)\) -> (tensor<[^>]*>)\s*$')
dot = re.compile(r'^(\s*)%(\w+) = stablehlo\.dot_general %(\w+), %(\w+), (.*) : \((tensor<[^>]*>), (tensor<[^>]*>)\) -> (tensor<[^>]*>)\s*$')
gen = re.compile(r'^\s*%(\w+) = "?stablehlo\.(\w+)"?\(?(.*)$')
defs = {}; uses = collections.defaultdict(list); c0125 = set()
for i, l in enumerate(L):
    m = gen.match(l)
    if not m: continue
    r, op, rest = m.groups(); ops = re.findall(r'%(\w+)', rest.split(' : ')[0])
    defs[r] = (op, ops, i)
    for o in ops: uses[o].append(r)
    if op == 'constant' and 'dense<0.125>' in l: c0125.add(r)
PASS = {'convert', 'reshape', 'transpose'}
def back(v):   # walk up through shape-only ops
    while v in defs and defs[v][0] in PASS: v = defs[v][1][0]
    return v
def fwd_hits(v, pred, through, depth=0):
    for u in uses.get(v, []):
        op, ops, _ = defs[u]
        if pred(u, op, ops): return True
        if op in through and depth < 12 and fwd_hits(u, pred, through, depth + 1): return True
    return False
is_scale = lambda u, op, ops: op == 'multiply' and any(o in c0125 for o in ops)
target = {}
for i, l in enumerate(L):
    m = dot.match(l)
    if not m or 'bf16' not in l: continue
    ind, r, a, b, attrs, ta, tb, tr = m.groups(); why = None
    srcs = [back(a), back(b)]
    if any(re.fullmatch(r'b\d+_W[qk]', s) for s in srcs): why = 'proj'
    elif '197x64x' in ta and '64x197x' in tb and fwd_hits(r, is_scale, PASS): why = 'score'
    elif any(s in defs and is_scale(s, defs[s][0], defs[s][1]) for s in srcs): why = 'dscore'
    elif tr.endswith('768x768xf32>') and fwd_hits(r, lambda u, op, ops: bool(re.fullmatch(r'arsumb\d+_W[qk]', u)), PASS | {'add', 'all_reduce'}): why = 'wgrad'
    if why: target[i] = why
up = {}
for l in L:
    m = conv.match(l)
    if m and m.group(4).endswith('f32>') and m.group(5).endswith('bf16>'): up[m.group(2)] = m.group(3)
f32of = {}; out = []; F = lambda t: t.replace('bf16', 'f32')
for i, l in enumerate(L):
    if i in target:
        ind, r, a, b, attrs, ta, tb, tr = dot.match(l).groups()
        assert a in up and b in up, l
        out.append(f'{ind}%{r}_f32 = stablehlo.dot_general %{up[a]}, %{up[b]}, {attrs} : ({F(ta)}, {F(tb)}) -> {F(tr)}')
        out.append(f'{ind}%{r} = stablehlo.convert %{r}_f32 : ({F(tr)}) -> {tr}'); f32of[r] = r + '_f32'; continue
    m = conv.match(l)
    if m and m.group(3) in f32of and m.group(4).endswith('bf16>') and m.group(5).endswith('f32>'):
        out.append(f'{m.group(1)}%{m.group(2)} = stablehlo.convert %{f32of[m.group(3)]} : ({m.group(5)}) -> {m.group(5)}'); continue
    out.append(l)
open(dst, 'w').write('\n'.join(out)); print(collections.Counter(target.values()), 'of', sum(1 for l in L if dot.match(l)), 'dots')
