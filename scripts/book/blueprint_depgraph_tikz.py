"""Dependency graphs as TikZ at the head of every theorems section, from
blueprint/src/content.tex:

    python3 scripts/book/blueprint_depgraph_tikz.py        # writes blueprint/src/figures/depgraph/*.tex

Re-run after `scripts/book/blueprint_uses.py --fix` changes an edge or a statement moves;
the files are committed (the layout needs graphviz via pygraphviz, which CI does not
have). One figure per chapter (per section when a chapter's
statements span several; a section may be cut once more at named nodes), from
blueprint/src/content.tex — the print twin of templates/dep_graph.html. Within a
figure: its statements and the edges between them; a dependency outside the figure
is a dashed portal naming where it lives ("ch 4", "above", "below"); a statement used
by four or more chapters (pdiv, hasvjp) is drawn once, in chapter 1; one that feeds four or more nodes of
a figure from outside it, and the imports of a node that has four or more, are left to the
statement's own \\uses line rather than drawn (the web graph has them all); one inside
the figure that feeds eight or more of its boxes keeps its box, tagged with the count,
and drops its arrows (pdiv in chapter 1 fed 22 of 24). Graphviz
lays each figure out (pygraphviz); positions and splines are copied into TikZ with
the node sizes dot was given, so labels are set in the book's font and every node
is a \\hyperref to its statement."""
import re, sys
from collections import defaultdict
import pygraphviz as pgv

AMBIENT = 4
ENVS = ("theorem", "lemma", "definition", "axiom")
# A section too deep for one page, or too wide to read, is cut at these nodes: the
# nodes and everything downstream of them (within the section) become the second
# figure. A cut applies to the one section that holds its nodes; the attention proofs
# split at multi-head attention, the BatchNorm chapter between the normalization
# lemmas with the certificates that stand on them and the CIFAR step ties, which
# stand on chapter 3 (as one figure the two clusters set each other's scale, 5.2 pt).
CUTS = [["ax:mhsaHasVJPMat"],
        ["thm:cifar_fold", "thm:cifar_loss_grad", "thm:cifar_bn_fold", "thm:cifar8_step_tie",
         "thm:cifar8_step_tieG", "thm:cifar8bbn_step_tie", "thm:cifar8_sgd_descends",
         "thm:optimizer_tails_faithful"]]
# Chapters whose statements sit in more than one section (the layer's VJP, then the train
# step after the MLIR) and still get one figure, at the head of the first.
ONE_FIGURE = {'MNIST: linear classifier', 'MNIST: 1D MLP', 'MNIST: 2D CNN', 'ResNet-34', 'MobileNetV2',
              'EfficientNet', 'ConvNeXt'}
BASE = 7.0          # label font size at scale 1, points (portals 5.5)
HUB = 8             # a source feeding this many boxes of its own figure keeps its box, drops its arrows

def parse(tex):
    chapters, nodes, edges = [], {}, []
    ch, sec, num, nums = -1, '', 0, {}
    stated = ''      # the section of the chapter's last statement
    tok = re.compile(r'\\chapter(\*?)\{([^}]*)\}|\\(?:sub)?section\*?\{([^}]*)\}|\\begin\{(%s)\}(.*?)\\end\{\4\}|\\appendix' % '|'.join(ENVS), re.S)
    for m in tok.finditer(tex):
        if m.group(0) == '\\appendix': num = -1000; continue
        if m.group(2) is not None:
            chapters.append(m.group(2)); ch = len(chapters) - 1; sec = stated = ''
            if not m.group(1): num += 1; nums[ch] = num if num > 0 else None
            continue
        if m.group(3) is not None:
            # "The train step" comes after the MLIR section and continues the figure of the
            # statements before it, whatever section they were in.
            if chapters and chapters[ch] not in ONE_FIGURE: sec = stated if m.group(3) == 'The train step' else m.group(3)
            continue
        body = m.group(5)
        lab = re.search(r'\\label\{([^}]*)\}', body); ln = re.search(r'\\lean\{([^}]*)\}', body)
        if not lab or not ln or ln.group(1).strip().startswith('Layer.'): continue
        nodes[lab.group(1)] = dict(ch=ch, sec=sec, env=m.group(4)); stated = sec
        for u in re.findall(r'\\uses\{([^}]*)\}', body, re.S):
            for d in u.replace('\n', ' ').split(','):
                d = d.strip()
                if d: edges.append((d, lab.group(1)))
    return chapters, nums, nodes, [e for e in edges if e[0] in nodes and e[1] in nodes]

def units(nodes, edges):
    """Figure units in document order: (chapter, section-or-'', part, [node labels])."""
    secs = defaultdict(list)
    for l in nodes:
        if nodes[l]['sec'] not in secs[nodes[l]['ch']]: secs[nodes[l]['ch']].append(nodes[l]['sec'])
    out = []
    for ch in sorted(secs):
        for s in secs[ch]:
            sec = s if len(secs[ch]) > 1 else ''
            mine = [l for l in nodes if nodes[l]['ch'] == ch and nodes[l]['sec'] == s]
            cut = next((c for c in CUTS if set(c) <= set(mine)), None)
            if cut:
                down = set(cut); grew = True
                while grew:
                    grew = False
                    for a, b in edges:
                        if a in down and b in mine and b not in down: down.add(b); grew = True
                out.append((ch, sec, 1, [l for l in mine if l not in down]))
                out.append((ch, sec, 2, [l for l in mine if l in down]))
            else: out.append((ch, sec, 0, mine))
    return out

def esc(s): return s.replace('_', '\\_').replace('&', '\\&')

def wrap(label, limit=20):
    """A long name becomes two lines, split at the underscore nearest its middle."""
    if len(label) <= limit or '_' not in label: return [label]
    cut = min((i for i, c in enumerate(label) if c == '_'), key=lambda i: abs(i - len(label) // 2))
    return [label[:cut + 1], label[cut + 1:]]

def figure(chapters, nums, nodes, edges, unit, allunits, rankdir='TB', textwidth_pt=460.0, textheight_pt=640.0):
    ch, sec, part, mine = unit
    mineset = set(mine)
    order = [u[:3] for u in allunits]
    unit_of = {l: u[:3] for u in allunits for l in u[3]}
    here = (ch, sec, part)
    reach = defaultdict(set)
    for a, b in edges:
        if nodes[a]['ch'] != nodes[b]['ch']: reach[a].add(nodes[b]['ch'])
    ambient = {a for a in reach if len(reach[a]) >= AMBIENT}
    def where(a):
        if nodes[a]['ch'] != ch: return 'ch %s' % nums.get(nodes[a]['ch'], '?')
        return 'above' if order.index(unit_of[a]) < order.index(here) else 'below'
    kept, uses, imports, hidden = [], defaultdict(set), defaultdict(set), defaultdict(set)
    for a, b in edges:
        if b in mineset and a in mineset: kept.append((a, b))
        elif b in mineset and a not in ambient: uses[a].add(b); imports[b].add(a)
        elif b in mineset: hidden[b].add(a)
    # Listed under the figure instead of drawn: a source feeding AMBIENT or more nodes here
    # (it would be a hub), and the imports of a node that has AMBIENT or more of them (they
    # would be a cloud around one node). Everything else is a portal.
    listed = sorted(a for a in uses if len(uses[a]) >= AMBIENT)
    heavy = {b: sorted(a for a in imports[b] if a not in listed) for b in imports if len(imports[b]) >= AMBIENT}
    portal_edges = [(a, b) for a, b in edges if b in mineset and a in uses and a not in listed and b not in heavy]
    portals = {a for a, b in portal_edges}
    # A statement whose every source is hidden by the rules above (ambient, listed or heavy)
    # would float. It hangs from the figure's one shared box instead, which names the chapters
    # its sources live in: the whole-net certificates of a chapter each stand on the same layer
    # VJPs from earlier chapters, and that is the fact to draw, not nine islands.
    for b in heavy: hidden[b] |= imports[b]
    for a in listed:
        for b in uses[a]: hidden[b].add(a)
    drawn_in = {b for a, b in kept} | {b for a, b in portal_edges}
    islands = [b for b in mine if b not in drawn_in and hidden[b] and not any(a == b for a, _ in kept)]
    shared = sorted(set().union(*(hidden[b] for b in islands))) if islands else []
    shared_where = sorted({where(a) for a in shared}, key=lambda w: (w[:2] != 'ch', w))
    shared_label = ', '.join(w for w in shared_where).replace(', ch ', ', ')
    outdeg = defaultdict(int)
    for a, b in kept: outdeg[a] += 1
    # A source feeding HUB or more boxes of its own figure (pdiv in chapter 1) would be a
    # fan of arrows across everything else: its box stays, tagged with the count, and the
    # arrows go — no edge at all, so a child with no other parent here sits in the first rank
    # beside the hub, and the ranks are shaped by the arrows that are drawn.
    hubs = {a: outdeg[a] for a in outdeg if outdeg[a] >= HUB}
    G = pgv.AGraph(directed=True, strict=True, rankdir=rankdir, ranksep=0.45, nodesep=0.2, splines='true')
    G.node_attr.update(fontsize=1)   # sizes are fixed below; dot's own label metrics are unused
    def box(label, fs, lines=1):   # what TikZ will draw (rectangles; a rounded one costs nothing extra)
        return dict(fixedsize='true', width=(len(label) * 0.6 * fs + 6) / 72.0, height=(fs * 1.25 * lines + 4) / 72.0)
    hubtag = lambda l: '$\\to$ %d boxes here' % hubs[l]
    for l in mine:
        ls = wrap(l.split(':', 1)[1])
        if l in hubs: ls = ls + [hubtag(l)]
        G.add_node(l, shape='box', **box(max(ls, key=len), BASE, lines=len(ls)))
    for a in sorted(portals):
        G.add_node('portal|' + a, shape='box', **box(max(a.split(':', 1)[1], where(a), key=len), 5.5, lines=2))
    if shared: G.add_node('shared', shape='box', **box(max('%d statements of' % len(shared), shared_label, key=len), 5.5, lines=2))
    fan = defaultdict(int)
    for a, b in kept:   # unflatten: a source with many children spreads them over up to four ranks,
        if a in hubs: continue
        if outdeg[a] >= 5:   # so a top-down figure is a few nodes wide instead of one rank of fourteen
            depth = min(4, (outdeg[a] + 3) // 4)
            G.add_edge(a, b, minlen=1 + fan[a] % depth); fan[a] += 1
        else: G.add_edge(a, b)
    for a, b in portal_edges: G.add_edge('portal|' + a, b, style='dashed')
    for b in islands: G.add_edge('shared', b, style='dashed')
    G.layout('dot')
    pts = []
    for n in G.nodes():
        x, y = map(float, n.attr['pos'].split(',')); w, h = float(n.attr['width']) * 72, float(n.attr['height']) * 72
        pts += [(x - w / 2, y - h / 2), (x + w / 2, y + h / 2)]
    for e in G.edges():
        for p in e.attr['pos'].split():
            x, y = map(float, p.split(',')[-2:]); pts.append((x, y))
    x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts); x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
    s_up = min(1.0, textwidth_pt / (x1 - x0), textheight_pt / (y1 - y0))
    s_rot = min(1.0, textheight_pt / (x1 - x0), textwidth_pt / (y1 - y0))
    rotate = s_rot > 1.5 * s_up
    s = s_rot if rotate else s_up
    P = lambda p: '(%.1fpt,%.1fpt)' % ((float(p.split(',')[-2]) - x0) * s, (float(p.split(',')[-1]) - y0) * s)
    fs = lambda base: '\\fontsize{%.2f}{%.2f}\\selectfont' % (base * s, base * 1.2 * s)
    out = ['\\begin{tikzpicture}[x=1pt,y=1pt, every node/.style={inner sep=%.2fpt, font=%s\\ttfamily}]' % (1.5 * s, fs(BASE))]
    for n in G.nodes():
        name = n.get_name(); w, h = float(n.attr['width']) * 72 * s, float(n.attr['height']) * 72 * s
        if name == 'shared':
            out.append('  \\node[draw=gray!70, dashed, rounded corners=2pt, minimum width=%.1fpt, minimum height=%.1fpt, text=gray!60!black, align=center, font=%s\\ttfamily] at %s {%d statements of\\\\%s};'
                       % (w, h, fs(5.5), P(n.attr['pos']), len(shared), esc(shared_label)))
            continue
        if name.startswith('portal|'):
            src = name[7:]
            out.append('  \\node[draw=gray!70, dashed, rounded corners=2pt, minimum width=%.1fpt, minimum height=%.1fpt, text=gray!60!black, align=center, font=%s\\ttfamily] at %s {\\hyperref[%s]{%s}\\\\(%s)};'
                       % (w, h, fs(5.5), P(n.attr['pos']), src, esc(src.split(':', 1)[1]), esc(where(src))))
        else:   # definitions square-cornered, theorems rounded — the web graph's box/ellipse split
            shape = 'rectangle' if nodes[name]['env'] == 'definition' else 'rectangle, rounded corners=%.1fpt' % (4 * s)
            # one \hyperref per line: a line break inside the link text breaks TikZ's align
            label = '\\\\'.join('\\hyperref[%s]{%s}' % (name, esc(x)) for x in wrap(name.split(':', 1)[1]))
            if name in hubs: label += '\\\\{\\color{gray!60!black}%s\\ttfamily %s}' % (fs(5.5), hubtag(name))
            out.append('  \\node[draw=green!50!black, fill=green!15, %s, align=center, minimum width=%.1fpt, minimum height=%.1fpt%s] at %s {%s};'
                       % (shape, w, h, ', double' if name in ambient else '', P(n.attr['pos']), label))
    for e in G.edges():
        p = e.attr['pos'].split(); end = p.pop(0)[2:] if p[0].startswith('e,') else None
        segs = [P(p[0])] + ['.. controls %s and %s .. %s' % (P(p[i]), P(p[i + 1]), P(p[i + 2])) for i in range(1, len(p) - 2, 3)]
        style = 'dashed, gray!60' if e.attr.get('style') == 'dashed' else 'black!70'
        out.append('  \\draw[->, >=stealth, %s, line width=%.2fpt] %s%s;' % (style, 0.4 * max(s, 0.6), ' '.join(segs), (' -- ' + P(end)) if end else ''))
    out.append('\\end{tikzpicture}')
    body = '\n'.join(out)
    if rotate: body = '\\rotatebox{-90}{%\n' + body + '}'
    W, H = ((y1 - y0) * s, (x1 - x0) * s) if rotate else ((x1 - x0) * s, (y1 - y0) * s)
    return body, W, H, (listed, heavy, islands, shared, hubs), BASE * s


# The chapter-1 map: the ViT chapter's matrix-level machinery is its own box, because
# chapters 8 and 9 stand on it and the box belongs where it is used, not where it is proved.
SPLIT = {'Matrix-level machinery': 'sec:matrix_machinery'}
# The two statements that restate a per-example backward for a batch (the matrix VJP
# record and its row-wise lifting): every whole-network certificate passes through them,
# so drawn they would make the machinery look like a second foundation. The two book-scale
# figures (spines, book) leave their edges out; the per-chapter figures keep them.
ROWLIFT = {'def:hasvjpmat', 'thm:rowwiseHasVJPMat'}
ROWS = [[1], [2], [3], [4], [5], [6, 8], [5.5], [9, 10], [11]]   # the chapter-map rows, by chapter number; 5.5 is the machinery box
EVERY = 6     # a chapter cited by this many later units is drawn double-bordered, its arrows omitted

def book(chapters, nums, nodes, edges, tex, textwidth_pt=460.0, textheight_pt=380.0):
    """The whole book at the scale of chapters, from the same \\uses lines: one box per
    chapter, an arrow from A to B when B's statements cite A's, wider the more they
    cite (1 to 80). An arrow that runs against the chapter order is dashed: a
    statement proved later than it is first used."""
    chlab = {m.group(1): m.group(2) for m in re.finditer(r'\\chapter\{([^}]*)\}\s*\\label\{([^}]*)\}', tex)}
    def unit(l):
        n = nodes[l]
        return ('sec', n['sec']) if n['sec'] in SPLIT else ('ch', n['ch'])
    size, count = defaultdict(int), defaultdict(int)
    for l in nodes: size[unit(l)] += 1
    for a, b in edges:
        ua, ub = unit(a), unit(b)
        if ua != ub: count[(ua, ub)] += 1
    def order(u): return nums.get(u[1]) if u[0] == 'ch' else 5.5      # the machinery reads between 5 and 6
    def lines(u):
        if u[0] == 'ch': return ['Ch %s  %s' % (nums.get(u[1]), chapters[u[1]]), '%d statements' % size[u]]
        return ['\\S11.2.1  %s' % u[1], '%d statements' % size[u]]
    def ref(u): return chlab[chapters[u[1]]] if u[0] == 'ch' else SPLIT[u[1]]
    us = sorted(size, key=order)
    name = {u: 'u%d' % i for i, u in enumerate(us)}
    # Rows follow the reading order, and a row holds two units only when neither cites
    # the other (ResNet-34 and MobileNetV2, EfficientNet and ConvNeXt); the machinery box
    # has a row of its own, one above chapter 8, where it is first used once the row lifts
    # are set aside (beside chapter 5 and 6 it squeezed the figure to a 4.9 pt font).
    # Chapters 2, 3 and 4 each cite the one before, so they stack as a spine down the
    # middle. Dot places within a row and routes the arrows; the rows themselves are pinned.
    rows = ROWS
    G = pgv.AGraph(directed=True, strict=False, rankdir='TB', ranksep=0.5, nodesep=0.25, splines='true')
    G.node_attr.update(fontsize=1)
    def box(label, fs, n=1): return dict(fixedsize='true', width=(len(label) * 0.62 * fs + 10) / 72.0, height=(fs * 1.25 * n + 5) / 72.0)
    for u in us: G.add_node(name[u], shape='box', **box(max(lines(u), key=len), BASE, 2))
    byorder = {order(u): u for u in us}
    for r in rows: G.add_subgraph([name[byorder[o]] for o in r], rank='same')
    for r0, r1 in zip(rows, rows[1:]):      # an invisible chain pins the rows top to bottom
        G.add_edge(name[byorder[r0[0]]], name[byorder[r1[0]]], style='invis', weight=100)
    for r in rows:                          # and row-mates keep the reading order, left to right
        for o0, o1 in zip(r, r[1:]): G.add_edge(name[byorder[o0]], name[byorder[o1]], style='invis')
    # Arrows run down the rows except the one that does not (softmax's derivative, proved in
    # chapter 9 and used in chapter 1); that one is kept out of the ranking so the rows hold.
    # A chapter every later chapter cites (1: pdiv and the foundation rules; 3: conv2d) would
    # be a fan of arrows over the whole figure: the per-chapter convention applies, a double
    # border and no arrows, with the counts in the caption.
    ambient = {u for u in us if sum(1 for (a, b) in count if a == u) >= EVERY}
    for (a, b), c in count.items():
        if a in ambient: continue
        G.add_edge(name[a], name[b], weight=1, constraint='false' if order(a) > order(b) else 'true')
    G.layout('dot')
    pts = []
    for n in G.nodes():
        x, y = map(float, n.attr['pos'].split(',')); w, h = float(n.attr['width']) * 72, float(n.attr['height']) * 72
        pts += [(x - w / 2, y - h / 2), (x + w / 2, y + h / 2)]
    for e in G.edges():
        for q in e.attr['pos'].split():
            x, y = map(float, q.split(',')[-2:]); pts.append((x, y))
    x0, y0 = min(q[0] for q in pts), min(q[1] for q in pts); x1, y1 = max(q[0] for q in pts), max(q[1] for q in pts)
    s = min(1.0, textwidth_pt / (x1 - x0), textheight_pt / (y1 - y0))
    P = lambda q: '(%.1fpt,%.1fpt)' % ((float(q.split(',')[-2]) - x0) * s, (float(q.split(',')[-1]) - y0) * s)
    fs = lambda base: '\\fontsize{%.2f}{%.2f}\\selectfont' % (base * s, base * 1.2 * s)
    out = ['\\begin{tikzpicture}[x=1pt,y=1pt, every node/.style={inner sep=%.2fpt, font=%s}]' % (1.5 * s, fs(BASE))]
    byname = {name[u]: u for u in us}
    for n in G.nodes():
        u = byname[n.get_name()]; w, h = float(n.attr['width']) * 72 * s, float(n.attr['height']) * 72 * s
        l1, l2 = lines(u)
        out.append('  \\node[draw=green!50!black, fill=green!15, rectangle, rounded corners=%.1fpt, align=center, minimum width=%.1fpt, minimum height=%.1fpt%s] at %s {\\hyperref[%s]{\\textbf{%s}}\\\\\\hyperref[%s]{%s}};'
                   % (4 * s, w, h, ', double' if u in ambient else '', P(n.attr['pos']), ref(u), esc(l1), ref(u), esc(l2)))
    for e in G.edges():
        if e.attr.get('style') == 'invis': continue
        a, b = byname[e[0]], byname[e[1]]; c = count[(a, b)]
        p = e.attr['pos'].split(); end = start = None
        while p and p[0][:2] in ('e,', 's,'):
            q = p.pop(0)
            if q.startswith('e,'): end = q[2:]
            else: start = q[2:]
        segs = ([P(start) + ' -- '] if start else []) + [P(p[0])] + ['.. controls %s and %s .. %s' % (P(p[i]), P(p[i + 1]), P(p[i + 2])) for i in range(1, len(p) - 2, 3)]
        style = 'dashed, gray!60' if order(a) > order(b) else 'black!70'
        import math
        out.append('  \\draw[->, >=stealth, %s, line width=%.2fpt] %s%s;' % (style, (0.3 + 0.28 * math.log(c)) * max(s, 0.6), ' '.join(segs), (' -- ' + P(end)) if end else ''))
    out.append('\\end{tikzpicture}')
    cited = {u: sum(c for (a, b), c in count.items() if a == u) for u in ambient}
    return '\n'.join(out), (x1 - x0) * s, (y1 - y0) * s, BASE * s, dict(count), dict(size), {ref(u): cited[u] for u in ambient}


# Figure 1.1: the five chapter networks' whole-network certificates and what each stands
# on, chapter by chapter, from the same \uses lines. One column per chapter net, in chapter
# order — the side quests (ResNet-50, MobileNetV4) have the same kind of certificate but
# belong to their chapters, not to the map. Nodes are the blueprint labels.
SPINES = [('thm:resnet34FullHasVJP', 'ResNet-34'), ('thm:mobilenetv2FullHasVJP', 'MobileNetV2'),
          ('thm:efficientnetFullHasVJP', 'EfficientNet-B0'), ('thm:convnext_whole_back', 'ConvNeXt-T'),
          ('thm:vitTinyHasVJP_correct', 'ViT-Tiny')]

def spines(chapters, nums, nodes, edges, tex, textwidth_pt=460.0):
    """A grid, not a dot layout: one column per whole-network certificate, one row per
    chapter in text order (the ViT chapter's matrix-level machinery as its own row, just
    before the chapter), and at each crossing the number of that chapter's statements the
    certificate's proof stands on, transitively. A column's boxes are joined down to the
    certificate."""
    chlab = {m.group(1): m.group(2) for m in re.finditer(r'\\chapter\{([^}]*)\}\s*\\label\{([^}]*)\}', tex)}
    def unit(l):
        n = nodes[l]
        return ('sec', n['sec']) if n['sec'] in SPLIT else ('ch', n['ch'])
    def order(u): return nums.get(u[1]) if u[0] == 'ch' else 10.5     # rows in text order here
    def title(u): return 'Ch %s  %s' % (nums.get(u[1]), chapters[u[1]]) if u[0] == 'ch' else '\\S11.2.1  %s' % u[1]
    def ref(u): return chlab[chapters[u[1]]] if u[0] == 'ch' else SPLIT[u[1]]
    pred = defaultdict(set)
    for a, b in edges: pred[b].add(a)
    def anc(x):
        seen, st = set(), [x]
        while st:
            n = st.pop()
            for a in pred[n]:
                if a not in seen: seen.add(a); st.append(a)
        return seen
    cols = [(lab, name, anc(lab)) for lab, name in SPINES if lab in nodes]
    counts = {lab: defaultdict(int) for lab, _, _ in cols}
    for lab, _, A in cols:
        for a in A: counts[lab][unit(a)] += 1
    rows = sorted({u for c in counts.values() for u in c}, key=order)
    # geometry, in pt at scale 1: a row-header column, then one column per certificate
    fs = BASE; rowh = 16.0; colw = 68.0; headw = max(len(title(u)) for u in rows) * 0.55 * fs + 12
    left = headw + 14; top = rowh * len(rows)
    s = min(1.0, textwidth_pt / (left + colw * len(cols) + 6))
    F = lambda base: '\\fontsize{%.2f}{%.2f}\\selectfont' % (base * s, base * 1.2 * s)
    X = lambda j: (left + colw * (j + 0.5)) * s
    Y = lambda i: (top - rowh * (i + 0.5)) * s
    out = ['\\begin{tikzpicture}[x=1pt,y=1pt, every node/.style={inner sep=%.2fpt, font=%s}]' % (1.5 * s, F(fs))]
    for i, u in enumerate(rows):
        out.append('  \\node[draw=green!50!black, fill=green!15, rectangle, rounded corners=%.1fpt, anchor=east, minimum height=%.1fpt] at (%.1fpt,%.1fpt) {\\hyperref[%s]{%s}};'
                   % (3 * s, (rowh - 4) * s, headw * s, Y(i), ref(u), esc(title(u))))
    for j, (lab, name, A) in enumerate(cols):
        own = unit(lab)                       # the chapter that proves the certificate: a double circle
        hit = [i for i, u in enumerate(rows) if counts[lab].get(u) or u == own]
        ycap = Y(len(rows)) - 6 * s
        out.append('  \\draw[black!45, line width=%.2fpt] (%.1fpt,%.1fpt) -- (%.1fpt,%.1fpt);' % (0.6 * s, X(j), Y(hit[0]), X(j), ycap + 9 * s))
        for i in hit:
            n = counts[lab].get(rows[i], 0)
            out.append('  \\node[draw=green!50!black, fill=green!15, circle, minimum size=%.1fpt%s] at (%.1fpt,%.1fpt) {%s};' % ((rowh - 3) * s, ', double' if rows[i] == own else '', X(j), Y(i), n if n else ''))
        out.append('  \\node[draw=green!50!black, fill=green!15, rectangle, rounded corners=%.1fpt, align=center, minimum width=%.1fpt, minimum height=%.1fpt, font=%s, double] at (%.1fpt,%.1fpt) {\\hyperref[%s]{\\textbf{%s}}\\\\\\hyperref[%s]{%d statements}};'
                   % (3 * s, (colw - 4) * s, 2 * rowh * 0.8 * s, F(fs - 0.8), X(j), ycap, lab, esc(name), lab, len(A)))
    out.append('\\end{tikzpicture}')
    return '\n'.join(out), (left + colw * len(cols)) * s, (top + 2 * rowh) * s, fs * s, {name: (len(A), sorted(order(u) for u in counts[lab])) for lab, name, A in cols}

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('outdir', nargs='?', default='blueprint/src/figures/depgraph')
    outdir = ap.parse_args().outdir
    chapters, nums, nodes, edges = parse(open('blueprint/src/content.tex').read())
    import os; os.makedirs(outdir, exist_ok=True)
    tex = open('blueprint/src/content.tex').read()
    bedges = [e for e in edges if e[0] not in ROWLIFT and e[1] not in ROWLIFT]
    tikz, w, h, font, count, size, cited = book(chapters, nums, nodes, bedges, tex)
    stikz, sw, sh, sfont, spine_info = spines(chapters, nums, nodes, bedges, tex)
    open('%s/spines.tex' % outdir, 'w').write('\\begin{center}\n' + stikz + '\n\\end{center}\n')
    print('%-26s the chapter nets\' certificates and the chapters each stands on  %5.0f x %5.0f pt  font %.1f  %s' % ('spines', sw, sh, sfont, spine_info))
    # The caption's numbers come from here, not by hand: \depgraphCitations and one
    # \depgraphCites<Chapter> per double-bordered chapter (chap:tensor -> Tensor).
    macros = '\\gdef\\depgraphCitations{%d}\n' % sum(count.values())
    for lab, c in sorted(cited.items()):
        macros += '\\gdef\\depgraphCites%s{%d}\n' % (lab.split(':', 1)[1].title().replace('_', ''), c)
    open('%s/book.tex' % outdir, 'w').write(macros + '\\begin{center}\n' + tikz + '\n\\end{center}\n')
    print('%-26s the book at chapter scale: %d boxes, %d arrows, %d citations  %5.0f x %5.0f pt  font %.1f  double-bordered: %s' % ('book', len(size), len(count), sum(count.values()), w, h, font, cited))
    k = 0; alls = units(nodes, edges)
    slug = lambda s: re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')
    for u in alls:
        # Top-down (sources upper left, the capstone lower right) whenever it reads at 5.5 pt or
        # better; left-right only for a figure that would otherwise be too small.
        cands = {rd: figure(chapters, nums, nodes, edges, u, alls, rankdir=rd) + (rd,) for rd in ('TB', 'LR')}
        tikz, w, h, (listed, heavy, islands, shared, hubs), font, rd = cands['TB'] if cands['TB'][4] >= 5.5 else max(cands.values(), key=lambda r: r[4])
        k += 1
        fname = 'ch%s' % nums.get(u[0]) + ('_' + slug(u[1]) if u[1] else '') + ('_%d' % u[2] if u[2] else '')
        short = lambda x: '\\hyperref[%s]{\\texttt{%s}}' % (x, esc(x.split(':', 1)[1]))
        open('%s/%s.tex' % (outdir, fname), 'w').write('\\begin{center}\n' + tikz + '\n\\end{center}\n')
        print('%-26s ch %2s %-24s %-18s part %d %s %5.0f x %5.0f pt  font %.1f%s  hubs: %s  listed: %s  heavy: %s  shared: %d -> %s' % (fname, nums.get(u[0]), chapters[u[0]][:24], u[1][:18], u[2], rd, w, h, font, '  (rotated)' if tikz.startswith('\\rotatebox') else '', ', '.join('%s(%d)' % (a.split(':', 1)[1], n) for a, n in hubs.items()) or '-', ', '.join(x.split(':', 1)[1] for x in listed) or '-', ', '.join('%s(%d)' % (b.split(':',1)[1], len(v)) for b, v in heavy.items()) or '-', len(shared), ', '.join(b.split(':', 1)[1] for b in islands) or '-'))
