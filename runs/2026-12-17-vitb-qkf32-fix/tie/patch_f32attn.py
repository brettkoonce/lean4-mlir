# Experiment only: rewrite every attention-side dot_general of the render (any dot with no 3072 / 1000 dim,
# i.e. everything but the MLP and the classifier head) to compute in f32 from the f32 sources.
import re, sys
src, dst = sys.argv[1:3]
L = open(src).read().split('\n')
conv = re.compile(r'^(\s*)%(\w+) = stablehlo\.convert %(\w+) : \((tensor<[^>]*>)\) -> (tensor<[^>]*>)\s*$')
dot = re.compile(r'^(\s*)%(\w+) = stablehlo\.dot_general %(\w+), %(\w+), (.*) : \((tensor<[^>]*>), (tensor<[^>]*>)\) -> (tensor<[^>]*>)\s*$')
up = {}   # bf16 value -> f32 source it was converted from
for l in L:
    m = conv.match(l)
    if m and m.group(4).endswith('f32>') and m.group(5).endswith('bf16>'): up[m.group(2)] = m.group(3)
f32of = {}; out = []; n = 0; nfall = 0; skipped = 0
for l in L:
    m = dot.match(l)
    if m and 'bf16' in l:
        ind, r, a, b, attrs, ta, tb, tr = m.groups()
        if re.search(r'[<x](3072|1000)x', l): skipped += 1; out.append(l); continue
        ops = []
        for v, t in ((a, ta), (b, tb)):
            if v in up: ops.append(up[v])
            elif v in f32of: ops.append(f32of[v])
            else:
                nfall += 1; out.append(f'{ind}%{v}_w{n} = stablehlo.convert %{v} : ({t}) -> {t.replace("bf16","f32")}'); ops.append(f'{v}_w{n}')
        F = lambda t: t.replace('bf16', 'f32')
        out.append(f'{ind}%{r}_f32 = stablehlo.dot_general %{ops[0]}, %{ops[1]}, {attrs} : ({F(ta)}, {F(tb)}) -> {F(tr)}')
        out.append(f'{ind}%{r} = stablehlo.convert %{r}_f32 : ({F(tr)}) -> {tr}')
        f32of[r] = r + '_f32'; n += 1; continue
    m = conv.match(l)
    if m and m.group(3) in f32of and m.group(4).endswith('bf16>') and m.group(5).endswith('f32>'):
        out.append(f'{m.group(1)}%{m.group(2)} = stablehlo.convert %{f32of[m.group(3)]} : ({m.group(5)}) -> {m.group(5)}'); continue
    out.append(l)
open(dst, 'w').write('\n'.join(out))
print(f'{n} dots moved to f32, {skipped} left bf16 (MLP/head), {nfall} operands had no f32 source (round-tripped)')
# residual bf16 uses of moved results
txt = '\n'.join(out); left = sum(len(re.findall(r'%' + r + r'\b(?!_f32)', txt)) - 1 for r in f32of)
print('remaining direct bf16 uses of moved results:', left)
