#!/usr/bin/env python3
"""recipe_report.py — the ImageNet recipes, source | JAX | PJRT side by side, one Markdown page a build.

For each paired ImageNet job this reads the recipe BOTH paths would train, out of the files a
run is launched from, and lays the two beside the source they replicate:

  JAX   the job conf's emitted trainer -> its `Recipe` -> the resolved `TrainConfig`
        (jax/Main*Imagenet.lean over the structure's defaults in LeanMlir/Types.lean)
  PJRT  the job conf's environment, the variant string's markers, the verified driver's
        `VerifiedConfig` and `trainAdamSched` arguments (apps/imagenette/Main*Imagenet.lean),
        the named constants of the committed train-step render (verified_mlir/), and, for the
        data pipeline, the `TrainConfig` its shim is generated from
  source scripts/gates/recipe_sources.py: hand-kept, the one column that cannot be read

A row is marked where the two paths disagree. The hand-kept departures from each source (what
kind each is: hardware, choice, unknown, open) sit under the rows read from the code, and a
departure can name the rows it accounts for. `--strict` exits 1 when a row differs between the
paths and no departure accounts for it, or when a reader finds nothing where it used to.

  scripts/gates/recipe_report.py                    # -> /tmp/recipe_report.md
  scripts/gates/recipe_report.py --out FILE --strict
  scripts/gates/recipe_report.py --net deit-ti      # one net, also printed as text

Nothing here builds Lean or needs a GPU: every reader is a text read of a committed file. A value
the reader cannot resolve is shown as written and marked, never guessed.
"""
import argparse, glob, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
read = lambda *a: open(P(*a), encoding="utf-8").read()

UNREAD = object()   # a reader that found nothing


# ───────────────────────────── Lean text readers ─────────────────────────────

def strip_comments(src):
    """Lean source without comments. A scanner, not two regexes: `-- … S/-B …` holds a `/-` that
    is not a block comment, and a string may hold either marker."""
    out, i, n = [], 0, len(src)
    while i < n:
        if src.startswith("/-", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if src.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                elif src.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        elif src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def lit(s):
    """A Lean literal as a Python value; anything else comes back as its text."""
    s = s.strip().rstrip(",").strip()
    if s in ("true", "false"):
        return s == "true"
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?", s):
        return float(s)
    if s == "none":
        return None
    m = re.fullmatch(r"some\s+(.+)", s)
    if m:
        return lit(m.group(1))
    m = re.fullmatch(r'"(.*)"', s)
    if m:
        return m.group(1)
    return s


def struct_defaults(src, name):
    """field -> default, for `structure <name> where`; fields without a default are absent."""
    m = re.search(rf"^structure {name} where\n(.*?)(?=^\S)", src, re.S | re.M)
    if not m:
        sys.exit(f"recipe_report: structure {name} not found")
    out = {}
    for f in re.finditer(r"^  (\w+)\s*:\s*[^\n:=]+?:=\s*([^\n]+)$", strip_comments(m.group(1)), re.M):
        out[f.group(1)] = lit(f.group(2))
    return out


def struct_defs(src, typ):
    """name -> (base or None, {field: value}) for every `def <name> : <typ>` in `src`."""
    src = strip_comments(src)
    out = {}
    for m in re.finditer(rf"^def (\w+) : {typ} where\n((?:  [^\n]*\n|\n(?=  ))*)", src, re.M):
        out[m.group(1)] = (None, {f.group(1): lit(f.group(2)) for f in
                                  re.finditer(r"^  (\w+)\s*:=\s*([^\n]+)$", m.group(2), re.M)})
    for m in re.finditer(rf"^def (\w+) : {typ} :=\s*\{{\s*(\w+) with(.*?)\}}", src, re.S | re.M):
        out[m.group(1)] = (m.group(2), {f.group(1): lit(f.group(2)) for f in
                                        re.finditer(r"(\w+)\s*:=\s*([^,\n}]+)", m.group(3))})
    for m in re.finditer(rf"^def (\w+) : {typ} :=\s*(\w+)\s*$", src, re.M):   # a plain alias
        out[m.group(1)] = (m.group(2), {})
    return out


def resolve(defs, defaults, name, seen=()):
    if name not in defs or name in seen:
        return None
    base, fields = defs[name]
    cfg = dict(defaults) if base is None else resolve(defs, defaults, base, seen + (name,))
    if cfg is None:
        return None
    cfg.update(fields)
    return cfg


# ───────────────────────────── the JAX side ─────────────────────────────

class Jax:
    def __init__(self):
        self.defaults = struct_defaults(read("LeanMlir", "Types.lean"), "TrainConfig")
        codegen = read("jax", "Jax", "Codegen.lean")
        m = re.search(r'\| \.lamb => "BETA1 = [^"]*?EPS = ([-0-9.e]+)', codegen)
        self.lamb_eps = float(m.group(1)) if m else UNREAD
        # the bottleneck emitter zeroes its closing BatchNorm scale whatever the flag says
        self.bottleneck_zero = bool(re.search(r'Bottleneck [^"]*"[^\n]*\(zeroGamma := true\)', codegen))
        self.defs, self.by_out, self.image_h = {}, {}, {}
        for path in sorted(glob.glob(P("jax", "Main*.lean"))):
            src = open(path, encoding="utf-8").read()
            self.defs.update(struct_defs(src, "TrainConfig"))
            m = re.search(r"^  imageH := (\d+)", strip_comments(src), re.M)
            self.image_h[os.path.relpath(path, ROOT)] = int(m.group(1)) if m else None
            for m in re.finditer(r'cfg := (\w+),\s*out := "([^"]+)"', strip_comments(src)):
                self.by_out[m.group(2)] = (m.group(1), os.path.relpath(path, ROOT))

    def cfg_for_out(self, out):
        """(config name, file, resolved TrainConfig) for an emitted trainer's filename."""
        if out not in self.by_out:
            return None
        name, path = self.by_out[out]
        return name, path, resolve(self.defs, self.defaults, name)


def conf_env(conf):
    """A job conf's resolved shell state, by sourcing it: the same read the supervisor does."""
    path = P("scripts", "jobs", conf + ".conf")
    if not os.path.exists(path):
        sys.exit(f"recipe_report: no such job conf {path}")
    script = ('. "$1" >/dev/null 2>&1; printf "%s\\0" "RECIPE=${RECIPE:-}" "EPOCHS=${EPOCHS:-}" '
              '"PY_REL=${PY_REL:-}" "EXE=${CMD[0]:-}" "ETA=${ETA:-}" "${ENV_EXTRA[@]}"')
    r = subprocess.run(["bash", "-c", script, "bash", path], cwd=ROOT, capture_output=True)
    env = {}
    for kv in r.stdout.decode("utf-8", "replace").split("\0"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k.strip()] = v.strip()
    if "RECIPE" not in env:
        sys.exit(f"recipe_report: sourcing {path} produced nothing (rc {r.returncode})")
    return env, open(path, encoding="utf-8").read()


# ───────────────────────────── the PJRT side ─────────────────────────────

def eval_expr(expr, facts):
    """A driver argument as a value. Literals, the driver's own `if c then a else b`, and names
    bound in `facts`; anything else is returned as its text, wrapped so the report marks it."""
    e = expr.strip()
    while e.startswith("(") and e.endswith(")") and e.count("(") == 1:
        e = e[1:-1].strip()
    m = re.fullmatch(r"if (.+?) then (.+?) else (.+)", e, re.S)
    if m:
        c = eval_expr(m.group(1), facts)
        if isinstance(c, bool):
            return eval_expr(m.group(2) if c else m.group(3), facts)
        return Raw(e)
    if "&&" in e:
        parts = [eval_expr(p, facts) for p in e.split("&&")]
        return all(parts) if all(isinstance(p, bool) for p in parts) else Raw(e)
    m = re.fullmatch(r"(\w+) \+ (\w+)", e)
    if m:
        a, b = eval_expr(m.group(1), facts), eval_expr(m.group(2), facts)
        return a + b if isinstance(a, int) and isinstance(b, int) else Raw(e)
    if e in facts:
        return facts[e]
    v = lit(e)
    return Raw(e) if isinstance(v, str) and not e.startswith('"') else v


class Raw(str):
    """Driver text the reader could not reduce to a value."""


def variant_markers(v):
    """The variant string's markers, as `VerifiedVariant`'s readers in Verified/Train.lean take them."""
    m = re.search(r"accdp(\d+)x", v)
    eps = re.search(r"eps(\d+)", v)
    rest = v.replace("drop", "").replace("dp", "")
    return {
        "ema": "ema" in v, "lamb": "lamb" in v, "rms": "rms" in v, "rmstf": "rmstf" in v,
        "mom": "mom" in v, "acc": "acc" in v, "accK": int(m.group(1)) if m else 1,
        "cyc": "cyc" in v, "wx": "wx" in v, "wxdw": "wxdw" in v, "clip": "clip" in v,
        "drop": "drop" in v, "do": "do" in rest, "bce": "bce" in v, "erf": "erf" in v,
        "smx": "smx" in v, "qkf32": "qkf32" in v, "bf16": "bf16" in v,
        "eps": float(eps.group(1)[0] + "." + eps.group(1)[1:]) if eps else None,
    }


def render_facts(slug, variant):
    """Named f32 scalar constants and the data operand's rows, off the committed render."""
    path = P("verified_mlir", f"{slug}_{variant}_train_step.mlir")
    if not os.path.exists(path):
        return None, os.path.relpath(path, ROOT)
    txt = open(path, encoding="utf-8").read()
    consts = {}
    for m in re.finditer(r"%([A-Za-z]\w*) = stablehlo\.constant dense<([^>]+)> : tensor<f32>", txt):
        if not re.fullmatch(r"v\d+", m.group(1)):
            consts.setdefault(m.group(1), float(m.group(2)))
    rows = re.search(r"%x: tensor<(\d+)x", txt)
    conv = re.findall(r"stablehlo\.convolution[^\n]*", txt)
    wdz = re.search(r"// ── ([^\n]*take %wdz[^\n]*?) ──", txt)
    return {"consts": consts, "rows": int(rows.group(1)) if rows else None, "wdz": wdz.group(1) if wdz else None,
            "convs": len(conv), "convs_bf16": sum("bf16" in c for c in conv),
            "has_bf16": "bf16>" in txt}, os.path.relpath(path, ROOT)


class Pjrt:
    def __init__(self):
        train = read("LeanMlir", "Verified", "Train.lean")
        self.cfg_defaults = struct_defaults(train, "VerifiedConfig")
        sig = re.search(r"def VerifiedNet\.trainAdamSched(.*?): IO Unit := do", strip_comments(train), re.S)
        self.arg_defaults = {m.group(1): lit(m.group(2)) for m in
                             re.finditer(r"\((\w+) : \w+ := ([^()]+)\)", sig.group(1))} if sig else {}
        self.exe_root = {m.group(1): m.group(2).replace(".", "/") + ".lean" for m in re.finditer(
            r"lean_exe «([^»]+)» where\s*\n\s*root := `([\w.]+)", read("lakefile.lean"))}
        nets = strip_comments(read("LeanMlir", "Verified", "NetsCore.lean"))
        self.specs = struct_defs(read("LeanMlir", "Verified", "NetsCore.lean"), "VerifiedNetSpec")
        self.spec_defaults = struct_defaults(read("LeanMlir", "Verified", "Spec.lean"), "VerifiedNetSpec")
        self.scheds = {}
        for m in re.finditer(r"^def (\w+) : RmsSchedule :=\s*\{\s*(?:(\w+) with)?(.*?)\}", nets, re.S | re.M):
            base = dict(self.scheds.get(m.group(2), {"warmup": 5, "staircase": False}))
            base.update({f.group(1): lit(f.group(2)) for f in
                         re.finditer(r"(\w+)\s*:=\s*([^,\n}]+)", m.group(3))})
            self.scheds[m.group(1)] = base
        rs = re.search(r"^structure RmsSchedule where\n(.*?)(?=^\S)", read("LeanMlir", "Verified", "NetsCore.lean"), re.S | re.M)
        if rs:
            d = {f.group(1): lit(f.group(2)) for f in
                 re.finditer(r"^  (\w+)\s*:\s*[^\n:=]+?:=\s*([^\n]+)$", strip_comments(rs.group(1)), re.M)}
            for s in self.scheds.values():
                for k, v in d.items():
                    s.setdefault(k, v)

    def read(self, env, conf_txt, slug_hint, shim_hint):
        out = {"env": env}
        exe = os.path.basename(env.get("EXE", ""))
        driver = self.exe_root.get(exe)
        out["driver"] = driver
        variant = env.get("LEAN_MLIR_VARIANT", "")
        out["variant"] = variant
        mk = variant_markers(variant)
        out["mk"] = mk
        # which render, which shim: the conf names both
        slug = slug_hint
        if not slug:
            s = sorted(set(re.findall(r"pc_render ([a-z0-9]+)", conf_txt)) |
                       set(re.findall(r"verified_mlir/([a-z0-9]+)_", conf_txt)))
            slug = s[0] if len(s) == 1 else None
        out["slug"] = slug
        out["render"], out["render_path"] = render_facts(slug, variant) if slug else (None, None)
        shims = re.findall(r"generated_[a-z0-9_]+_shim\.py", conf_txt)
        out["shim"] = shim_hint or (max(set(shims), key=shims.count) if shims else None)
        if not driver or not os.path.exists(P(driver)):
            return out
        src = strip_comments(read(driver))
        # the driver's facts: what its `let`s bind, as far as the conf's environment decides them
        recipe = env.get("LEAN_MLIR_RECIPE", "default")
        res = env.get("LEAN_MLIR_RES")
        facts = {"rms": mk["rms"], "variant": variant, "recipe": recipe,
                 "VerifiedVariant.accOn variant": mk["acc"],
                 "rsb": res == "160" or recipe in ("a1", "a2"),
                 "paperTier": recipe == "full"}
        m = re.search(r"let sched := (\w+)", src)
        if m and m.group(1) in self.scheds:
            for k, v in self.scheds[m.group(1)].items():
                facts[f"sched.{k}"] = v
        m = re.search(r"let cooldown := ([^\n]+)", src)
        facts["cooldown"] = eval_expr(m.group(1), facts) if m else 0
        defs = struct_defs(src, "VerifiedConfig")
        cfg_name = next(iter(defs), None)
        cfg = resolve(defs, self.cfg_defaults, cfg_name) if cfg_name else dict(self.cfg_defaults)
        # base LR, batch, epochs: the env override, else the driver's default
        m = re.search(r"\| none\s*=>\s*([^\n]+(?:\n\s+else [^\n]+)?)", src)
        default_lr = eval_expr(" ".join(m.group(1).split()), facts) if m else UNREAD
        out["lr"] = int(env["LEAN_MLIR_BASE_LR_U"]) * 1e-6 if "LEAN_MLIR_BASE_LR_U" in env else default_lr
        out["batch"] = int(env["LEAN_MLIR_BATCH"]) if "LEAN_MLIR_BATCH" in env else cfg.get("batchSize")
        epochs = int(env["LEAN_MLIR_EPOCHS"]) if "LEAN_MLIR_EPOCHS" in env else cfg.get("epochs")
        facts.update({"bs": out["batch"], "epochs": epochs})
        out["replicas"] = int(env.get("LEAN_MLIR_REPLICAS", "1"))
        # the call: `{ cfg with … }`, five positionals, then named arguments
        call = src[src.rfind("trainAdamSched"):]
        call = call[:call.find("\ndef ")] if "\ndef " in call else call
        w = re.search(r"\{\s*\w+ with(.*?)\}", call, re.S)
        if w:
            for f in re.finditer(r"(\w+)\s*:=\s*((?:if [^,}]+ then [^,}]+ else [^,}]+)|[^,}\n]+)", w.group(1)):
                cfg[f.group(1)] = eval_expr(" ".join(f.group(2).split()), facts)
        out["cfg"] = cfg
        # stochastic-depth rate: LEAN_MLIR_DROP_RATE_U, else the spec with this slug and this shim
        if "LEAN_MLIR_DROP_RATE_U" in env:
            out["drop_rate"] = int(env["LEAN_MLIR_DROP_RATE_U"]) * 1e-6
        else:
            hits = []
            for name in self.specs:
                sp = resolve(self.specs, self.spec_defaults, name)
                if sp and sp.get("slug") == slug and sp.get("shimScript") in (None, "", out["shim"]):
                    hits.append(sp.get("dropRate"))
            rates = {h for h in hits if isinstance(h, float)}
            out["drop_rate"] = rates.pop() if len(rates) == 1 else UNREAD
        pos = re.search(r"baseLR\s+(\S+)\s+(\S+)\s+(\(if .+? else \S+\)|\S+)\s+variant(.*)", call, re.S)
        args = dict(self.arg_defaults)
        if pos:
            args.update({"b1": lit(pos.group(1)), "b2": lit(pos.group(2)),
                         "warmupEpochs": eval_expr(pos.group(3), facts)})
            tail = pos.group(4)
            lead = re.match(r"\s*\n?\s*(\(if .+? else \S+\)|[\w.]+)\s+([\w.]+)\s*\n", tail)
            if lead and ":=" not in lead.group(0):
                args["expDecayRate"] = eval_expr(lead.group(1), facts)
                args["expDecayEpochs"] = eval_expr(lead.group(2), facts)
            for f in re.finditer(r"\((\w+) := ((?:[^()]|\([^()]*\))+)\)", tail):
                args[f.group(1)] = eval_expr(" ".join(f.group(2).split()), facts)
        out["args"] = args
        out["positional_read"] = bool(pos)
        return out


# ───────────────────────────── rows ─────────────────────────────
# Each row: (key, group, label, jax(ctx) -> value, pjrt(ctx) -> value). A value is a Python
# scalar (compared), or a (shown, compared) pair, or UNREAD. `None` on both sides drops the row.

def fmt(v):
    if v is UNREAD:
        return "not read"
    if isinstance(v, Raw):
        return str(v)
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def pair(shown, key):
    return (shown, key)


OPT = {".adam": "AdamW", ".sgd": "SGD", ".lamb": "LAMB", ".rmsprop": "RMSProp", ".lars": "LARS"}


def j_opt(c):
    o = OPT.get(str(c["optimizer"]), str(c["optimizer"]))
    if o == "SGD" and c["momentum"]:
        return pair(f"SGD, momentum {fmt(c['momentum'])}", "SGD")
    if o == "RMSProp":
        return pair(f"RMSProp{' (TF form)' if c['rmspropTf'] else ''}, decay {fmt(c['rmspropDecay'])}, "
                    f"momentum {fmt(c['momentum'])}", ("RMSProp", c["rmspropTf"], c["rmspropDecay"], c["momentum"]))
    return o


def p_opt(p):
    mk, k = p["mk"], (p["render"] or {}).get("consts", {})
    if mk["lamb"]:
        return "LAMB"
    if mk["rms"]:
        rho, mu = k.get("rho"), k.get("mu")
        return pair(f"RMSProp{' (TF form)' if mk['rmstf'] else ''}, decay {fmt(rho)}, momentum {fmt(mu)}",
                    ("RMSProp", mk["rmstf"], rho, mu))
    if mk["mom"]:
        return pair("SGD, momentum (the `mom` render)", "SGD")
    return "AdamW"


def j_batch(c):
    k = c["gradAccumSteps"]
    return pair(f"{c['batchSize'] * k}" + (f" = {k} × {c['batchSize']}" if k > 1 else ""), c["batchSize"] * k)


def p_batch(p):
    b, n, k = p.get("batch"), p.get("replicas"), p["mk"]["accK"]
    if b is None:
        return UNREAD
    rows = (p["render"] or {}).get("rows")
    note = "" if rows in (None, b) else f" ⚠ render is at {rows} rows"
    shown = f"{b * n * k} = " + (f"{k} × " if k > 1 else "") + f"{n} × {b}" + note
    return pair(shown, b * n * k if not note else shown)


def j_epochs(c):
    cd = c["cooldownEpochs"] if c["schedPerEpoch"] else 0   # the emitter's own condition
    return pair(f"{c['epochs']}" + (f" + {cd} cooldown" if cd else ""), c["epochs"] + cd)


def p_epochs(p):
    a = p.get("args", {})
    cd = a.get("cooldownEpochs", 0)
    e = int(p["env"]["LEAN_MLIR_EPOCHS"]) if "LEAN_MLIR_EPOCHS" in p["env"] else (p.get("cfg") or {}).get("epochs")
    if e is None:
        return UNREAD
    if "LEAN_MLIR_EPOCHS" not in p["env"] and isinstance(cd, int) and cd:
        e -= cd      # the driver's default already includes it
    return pair(f"{e}" + (f" + {cd} cooldown" if cd else ""), e + cd if isinstance(cd, int) else None)


def j_sched(c):
    if c["expLRDecayRate"]:
        return pair(f"×{fmt(c['expLRDecayRate'])} every {fmt(c['expLRDecayEpochs'])} epochs"
                    f"{', staircase' if c['expLRStaircase'] else ''}",
                    ("exp", c["expLRDecayRate"], c["expLRDecayEpochs"], c["expLRStaircase"]))
    return "cosine" if c["cosineDecay"] else "constant"


def p_sched(p):
    a = p.get("args")
    if a is None:
        return UNREAD
    r = a.get("expDecayRate", 0.0)
    if isinstance(r, Raw):
        return r
    if r:
        return pair(f"×{fmt(r)} every {fmt(a.get('expDecayEpochs'))} epochs"
                    f"{', staircase' if a.get('expStaircase') else ''}",
                    ("exp", r, a.get("expDecayEpochs"), a.get("expStaircase")))
    return "cosine"


def wdscope(one_d, dw):
    """`one_d`: None (all decay), "bn" (BatchNorm scale and shift exempt, biases decayed) or
    "1d" (every one-dimensional parameter exempt)."""
    ex = {None: [], "bn": ["BatchNorm scale and shift"], "1d": ["norm and bias"]}[one_d] + (["depthwise kernels"] if dw else [])
    return pair("all but " + ", ".join(ex) if ex else "every parameter", (one_d, bool(dw)))


def j_wdscope(c):
    one_d = None if not c["wdExcludeNormBias"] else ("bn" if c["wdDecayBiases"] else "1d")
    return wdscope(one_d, c["wdExcludeDepthwise"])


def p_wdscope(p):
    """Off the render's own comment where it has one: the `wx` marker is a label, and the
    EfficientNet render exempts BatchNorm without it."""
    r = p.get("render")
    if r is None:
        return UNREAD
    w = r["wdz"]
    if w is None:
        return wdscope(None, False)
    return wdscope("bn" if "wdDecayBiases" in w else "1d", "depthwise" in w)


def onoff(flag, shown_on, shown_off="off"):
    return pair(shown_on if flag else shown_off, bool(flag))


def j_precision(c):
    if not c["bf16"]:
        return pair("fp32", "fp32")
    parts = ["bf16"]
    if c["f32StemHead"]:
        parts.append("fp32 stem and head")
    return pair(", ".join(parts), "bf16")


def p_precision(p):
    return "bf16" if p["mk"]["bf16"] else "fp32"


def p_const(name):
    def f(p):
        r = p.get("render")
        if r is None:
            return UNREAD
        return r["consts"].get(name, UNREAD)
    return f


def p_arg(name, gate=None):
    def f(p):
        a = p.get("args")
        if a is None:
            return UNREAD
        if gate and not p["mk"][gate]:
            return None
        return a.get(name, UNREAD)
    return f


def p_cfg(name):
    return lambda p: (p.get("cfg") or {}).get(name, UNREAD) if p.get("cfg") is not None else UNREAD


def j_eps(c, jax):
    o = str(c["optimizer"])
    if o == ".lamb":
        return jax.lamb_eps
    return c["rmspropEps"] if o == ".rmsprop" else (None if o == ".sgd" else c["adamEps"])


def p_eps(p):
    return None if p["mk"]["mom"] else p_const("eps")(p)


def j_normeps(c, ln):
    return c["lnEps"] if ln else c["bnEps"]


def p_normeps(p, ln):
    e = p["mk"]["eps"]
    return e if e is not None else 1e-5


def data_rows(net_h):
    """Rows read off a `TrainConfig`: on the JAX side its own, on the PJRT side the shim's.
    `net_h` is the NetSpec's input side, what a config that sets no resolution trains at."""
    def evalcrop(c):
        how = ("TF EfficientNet's crop-then-resize" if c["evalCropTfEfficientNet"] else
               "TF-slim's central crop of both sides, then resize" if c["evalCropSlim"] else
               "crop the shorter side, then resize" if c["evalCropTf"] else "resize, then centre crop")
        ratio = fmt(c["testCropRatio"]) if c["testCropRatio"] else "the emitter's default ratio"
        return pair(f"{how}; {ratio}", (how, c["testCropRatio"]))

    def ra(c):
        if not c["useRandAugment"]:
            return None
        s = f"N {c['randAugmentN']}, M {fmt(c['randAugmentM'])}, σ {fmt(c['randAugmentMstd'])}"
        s += ", increasing" if c["randAugmentInc"] else ""
        s += ", with geometric ops" if c["randAugmentGeometric"] else ", colour ops only"
        return pair(s, (c["randAugmentN"], c["randAugmentM"], c["randAugmentMstd"], c["randAugmentInc"],
                        c["randAugmentGeometric"], c["randAugmentProb"]))

    def aa(c):
        if not c["useAutoAugment"]:
            return None
        return "v0, as TF" if c["autoAugmentTf"] else ("v0" if c["autoAugmentV0"] else "ImageNet policy")

    def order(c):
        if c["epochPermutation"]:
            return "a permutation of the split each epoch"
        if c["fileShuffleTf"]:
            return "files shuffled each epoch, then a record window"
        return "8,192-record window over a fixed file order"

    def crop(c):
        s = "torchvision RandomResizedCrop" if c["cropTorchvision"] else "TF sample_distorted_bounding_box"
        return pair(s + f", area ≥ {fmt(c['cropAreaMin'])}", (c["cropTorchvision"], c["cropAreaMin"]))

    def kernel(c):
        if not c["augBicubic"]:
            return "TF resize, " + str(c["trainResize"]).lstrip(".")
        return "PIL " + str(c["trainResize"]).lstrip(".")

    def erase(c):
        if not c["randomErasing"]:
            return None
        return pair(f"p {fmt(c['randomErasingProb'])}, {'per-pixel noise' if c['erasingPixel'] else 'constant fill'}",
                    (c["randomErasingProb"], c["erasingPixel"]))

    def fill(c):
        if not (c["useRandAugment"] and c["randAugmentGeometric"]):
            return None
        return "reflect" if c["augFillReflect"] else ("the dataset mean" if c["randAugmentFillMean"] else "128")

    return [
        ("train_res", "Train resolution", lambda c: c["trainRes"] or c["imgSize"] or (net_h if net_h else UNREAD)),
        ("eval_crop", "Evaluation crop", evalcrop),
        ("crop", "Train crop", crop),
        ("kernel", "Train resize", kernel),
        ("pixels", "Pixel arithmetic", lambda c: "PIL's 8-bit" if c["pilUint8"] else "unrounded floats"),
        ("order", "Train order", order),
        ("randaug", "RandAugment", ra),
        ("ra_fill", "RandAugment fill", fill),
        ("autoaug", "AutoAugment", aa),
        ("smoothing", "Label smoothing", lambda c: c["labelSmoothing"] or None),
        ("mixup", "Mixup α", lambda c: c["mixupAlpha"] if c["useMixup"] else None),
        ("cutmix", "CutMix α", lambda c: c["cutmixAlpha"] if c["useCutmix"] else None),
        ("mix_switch", "CutMix probability", lambda c: c["mixSwitchProb"] if c["useMixup"] and c["useCutmix"] else None),
        ("erasing", "Random erasing", erase),
        ("repeated", "Repeated augmentation", lambda c: c["repeatedAug"] if c["repeatedAug"] > 1 else None),
    ]


def build_rows(jc, pj, shim_cfg, ln, jax, jfile, shim_file):
    """[(key, group, label, jax value, pjrt value)]"""
    mk = pj["mk"]
    rows = []

    def add(key, group, label, jv, pv):
        rows.append((key, group, label, jv, pv))

    S = "Step"
    add("batch", S, "Batch per optimizer step", j_batch(jc), p_batch(pj))
    add("epochs", S, "Epochs", j_epochs(jc), p_epochs(pj))
    add("optimizer", S, "Optimizer", j_opt(jc), p_opt(pj))
    add("lr", S, "Peak learning rate", jc["learningRate"], pj.get("lr", UNREAD))
    add("opt_eps", S, "Optimizer ε", j_eps(jc, jax), p_eps(pj))
    add("wd", S, "Weight decay", jc["weightDecay"], p_const("wd")(pj))
    add("wd_scope", S, "Weight decay applies to", j_wdscope(jc), p_wdscope(pj))
    add("schedule", S, "Schedule", j_sched(jc), p_sched(pj))
    add("warmup", S, "Warmup epochs", jc["warmupEpochs"], p_arg("warmupEpochs")(pj))
    add("warmup_from", S, "Warmup starts at", jc["warmupLRInit"], p_arg("warmupLRInit")(pj))
    add("min_lr", S, "Learning-rate floor", jc["minLR"], p_arg("minLR")(pj))
    add("sched_per_epoch", S, "Schedule stepped once an epoch", jc["schedPerEpoch"], p_arg("schedPerEpoch")(pj))
    add("sched_lag", S, "Schedule trails by (epochs)", jc["schedLagEpochs"], p_arg("schedLagEpochs")(pj))
    add("cosine_step0", S, "Cosine runs from step 0, under the warmup", jc["cosineFromStep0"], p_arg("cosineFromStep0")(pj))
    add("clip", S, "Gradient clipping",
        onoff(jc["gradClipNorm"], f"global norm {fmt(jc['gradClipNorm'])}"), onoff(mk["clip"], "on (the `clip` render)"))
    add("loss", S, "Loss", "BCE" if str(jc["lossKind"]).endswith("bce") or jc["bceTargetThresh"] is not None else "cross-entropy",
        "BCE" if mk["bce"] else "cross-entropy")
    add("ema", S, "Weight EMA", jc["emaDecay"] if jc["useEMA"] else None, p_arg("emaDecay", "ema")(pj))
    add("ema_warmup", S, "EMA decay ramps in", jc["emaWarmup"] if jc["useEMA"] else None, p_arg("emaWarmup", "ema")(pj))
    add("scored", S, "Weights scored", ("live" if jc["evalLive"] else "EMA") if jc["useEMA"] else None,
        (("live" if pj["args"].get("scoreLive") else "EMA") if mk["ema"] else None) if pj.get("args") else UNREAD)
    pdrop = pj.get("drop_rate", UNREAD)
    add("drop_path", S, "Stochastic depth rate", jc["dropPath"] or None,
        (pdrop if pdrop is UNREAD else (pdrop or UNREAD)) if mk["drop"] else None)
    add("dropout", S, "Classifier dropout", onoff(jc["dropout"], f"rate {fmt(jc['dropout'])}"),
        onoff(mk["do"], "on (the `do` render)"))
    add("precision", S, "Precision", j_precision(jc), p_precision(pj))
    add("qk_f32", S, "Query and key path in fp32", jc["qkF32"] or None, mk["qkf32"] or None)
    if ln:
        add("norm_eps", S, "LayerNorm ε", jc["lnEps"], p_normeps(pj, True))
        add("gelu", S, "GELU", "exact" if jc["geluExact"] else "tanh approximation", "exact" if mk["erf"] else "tanh approximation")
    else:
        add("bn_decay", S, "BatchNorm running-statistics decay", jc["bnMomentum"], p_cfg("bnMomentum")(pj))
    I = "Initial weights"
    for key, label, jf, pf in (
            ("init_vit", "timm/DeiT init", "vitInit", "vitInit"),
            ("init_cnx", "ConvNeXt init", "cnxInit", "cnxInit"),
            ("init_patch_bias", "Patch-embed bias on PyTorch's default", "initPatchEmbedBiasTorch", "patchEmbedBiasTorch"),
            ("init_zero_gamma", "Closing BatchNorm scale starts at 0", "zeroGammaInit", "zeroGammaInit"),
            ("init_head_torch", "Classifier on PyTorch's Linear default", "initHeadTorchLinear", "headTorchLinear"),
            ("init_head_tf", "Classifier on TF's uniform", "initHeadTfUniform", "headTfUniform"),
            ("init_trunc", "Truncated-normal σ", "initTruncNormal", "truncNormalSigma")):
        jv = jc[jf] or None
        if key == "init_zero_gamma" and jax.bottleneck_zero and ".bottleneck" in strip_comments(read(jfile)):
            jv = pair("yes (the bottleneck emitter, whatever the flag)", True)
        add(key, I, label, jv, (p_cfg(pf)(pj) or None))
    D = "Data"
    for (key, label, f), (_, _, g) in zip(data_rows(jax.image_h.get(jfile)), data_rows(jax.image_h.get(shim_file))):
        add(key, D, label, f(jc), g(shim_cfg) if shim_cfg else UNREAD)
    # where the two paths set a data knob outside the TrainConfig
    env = pj["env"]
    if jc["useMixup"] or jc["useCutmix"]:
        step = jc["batchSize"] * jc["gradAccumSteps"]
        chunked = jc["mixChunks"] > 1 and jc["useMixup"] and jc["useCutmix"] and jc["mixSwitchProb"] > 0
        jrows = step // jc["mixChunks"] if chunked else step
        invoke = (pj.get("batch") or 0) * pj.get("replicas", 1)
        prow = int(env["SHIM_MIX_CHUNK"]) if env.get("SHIM_MIX_CHUNK", "0") != "0" else \
            pair(f"{invoke}, one driver invoke", invoke)
        add("mix_rows", D, "Rows per Mixup/CutMix draw", jrows, prow)
    if jc["repeatedAug"] > 1:
        add("ra_deal", D, "Repeated-augmentation copies dealt over (chunks)",
            jc["repeatedAugReplicas"] or None, int(env["SHIM_RA_REPLICAS"]) if "SHIM_RA_REPLICAS" in env else None)
    return rows


def canon(v):
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
        return v[1]
    return v


def shown(v):
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
        return v[0]
    return fmt(v)


def same(a, b):
    a, b = canon(a), canon(b)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-30)
    return a == b


def src_norm(text):
    """A shown value reduced to what the source comparison reads: a trailing parenthesis dropped,
    `a = b` reduced to its numeric side when exactly one side is a number, a number as a float."""
    t = re.sub(r"\s*\([^()]*\)\s*$", "", str(text).strip())
    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    sides = [num(x.strip()) for x in t.split(" = ")]
    if len(sides) == 2 and (sides[0] is None) != (sides[1] is None):
        return sides[0] if sides[0] is not None else sides[1]
    n = num(t)
    return n if n is not None else t.lower()


def vs_source(source, value, also):
    """Does a path's shown value say what the source says? Literally (after `src_norm`), or as one
    of the hand-kept readings in `also`. Anything else departs: an unrecognised value is never green."""
    if not source:
        return ""
    a, b = src_norm(source), src_norm(value)
    return "match" if same(a, b) or value in also else "departs"


# ───────────────────────────── assembling a net ─────────────────────────────

def eta_hours(text):
    """The hours a conf's own `ETA` line leads with (`~78 h`, `bf16 ~70-73 h`): the upper figure."""
    m = re.search(r"~\s*(?:[\d.]+-)?([\d.]+)\s*h\b", text)
    return float(m.group(1)) if m else None


def net_report(net, fam, jax, pjrt, env_patch=None):
    jenv, _ = conf_env(net["jax_conf"])
    penv, ptxt = conf_env(net["pjrt_conf"])
    penv.update(env_patch or {})
    problems = []
    j = jax.cfg_for_out(os.path.basename(jenv.get("PY_REL", "")))
    if not j or j[2] is None:
        sys.exit(f"recipe_report: {net['jax_conf']}: no Recipe emits {jenv.get('PY_REL')!r}")
    jname, jfile, jc = j
    pj = pjrt.read(penv, ptxt, net.get("slug"), net.get("shim"))
    if pj.get("render") is None:
        problems.append(f"PJRT render not found ({pj.get('render_path') or 'no slug in the conf'})")
    if not pj.get("positional_read"):
        problems.append(f"could not read the trainAdamSched call in {pj.get('driver')}")
    shim = None
    if pj.get("shim"):
        shim = jax.cfg_for_out(pj["shim"].replace("_shim.py", ".py"))
    if not shim or shim[2] is None:
        problems.append(f"PJRT shim {pj.get('shim')} resolves to no JAX Recipe")
    rows = build_rows(jc, pj, shim[2] if shim else None, fam.get("layernorm", False), jax, jfile,
                      shim[1] if shim else None)
    out_rows = []
    faithful = fam.get("faithful", {})
    for key, group, label, jv, pv in rows:
        if canon(jv) is None and canon(pv) is None and not isinstance(pv, tuple):
            continue
        unread = jv is UNREAD or pv is UNREAD or isinstance(canon(pv), Raw) or isinstance(pv, Raw)
        state = "unread" if unread else ("same" if same(jv, pv) else "differs")
        source = fam.get("values", {}).get(key, "")
        also = faithful.get(f"{key}@{net['id']}", faithful.get(key, []))
        jsrc = "" if jv is UNREAD else vs_source(source, shown(jv), also)
        # where the paths agree PJRT says what JAX says, however each is worded
        psrc = jsrc if state == "same" else "" if pv is UNREAD else vs_source(source, shown(pv), also)
        out_rows.append({"key": key, "group": group, "label": label, "jax": shown(jv), "pjrt": shown(pv),
                         "state": state, "source": source, "jsrc": jsrc, "psrc": psrc})
    deps = [d for d in fam.get("departures", []) if "nets" not in d or net["id"] in d["nets"]]
    explained = {k for d in deps for k in d.get("rows", [])}
    for r in out_rows:
        r["explained"] = r["key"] in explained
    if jenv.get("EPOCHS") and "epochs" in jc and str(canon(j_epochs(jc))) != jenv["EPOCHS"]:
        problems.append(f"JAX conf EPOCHS={jenv['EPOCHS']} but {jname} trains {shown(j_epochs(jc))}")
    return {
        "net": net, "fam": fam, "rows": out_rows, "departures": deps, "problems": problems,
        "eta": (eta_hours(jenv.get("ETA", "")), eta_hours(penv.get("ETA", ""))),
        "jax_from": f"{jfile} · {jname} (conf {net['jax_conf']})",
        "pjrt_from": f"{pj.get('driver')} · variant {pj.get('variant')} (conf {net['pjrt_conf']})",
        "shim_from": (f"{pj.get('shim')} = {shim[0]}" if shim else str(pj.get("shim"))),
        "render": pj.get("render_path"),
    }


# ───────────────────────────── output ─────────────────────────────

KIND_NOTE = ("hardware: forced by four 16 GB cards. choice: deliberate, or a pick between two readings of "
             "the source. unknown: the source does not say. open: not yet decided.")


def md(s):
    """A value as a Markdown table cell."""
    s = " ".join(str(s).split())
    for ch in "\\|*_<`":
        s = s.replace(ch, "&lt;" if ch == "<" else "\\" + ch)
    return s


def off_source(rep, side):
    return sum(r[side] == "departs" for r in rep["rows"])


def counts(rep):
    d = [r for r in rep["rows"] if r["state"] == "differs"]
    return (len(d), sum(not r["explained"] for r in d), sum(r["state"] == "unread" for r in rep["rows"]),
            len(rep["departures"]), sum(x["kind"] == "open" for x in rep["departures"]))


def dep_table(deps):
    o = ["| item | source | JAX | PJRT | kind |", "|---|---|---|---|---|"]
    for d in deps:
        j, pj = (d["ours"], d["ours"]) if "ours" in d else (d.get("jax", ""), d.get("pjrt", ""))
        kind = f"**{d['kind']}**" if d["kind"] == "open" else d["kind"]
        o.append(f"| {md(d['item'])} | {md(d['source'])} | {md(j)} | {md(pj)} | {kind} |")
    return o


LEGEND = ("**JAX = PJRT**: 🟢 the two paths match. 🟠 they differ and a departure accounts for it. 🔴 they differ "
          "and nothing accounts for it. ⚪ a value was not read. "
          "**JAX / PJRT vs source**: 🟢 the path says what the source says. 🟡 it departs from the source. Blank "
          "where the source column is not filled in. The source is hand-kept text: a value matches when it reads "
          "the same, or is listed as a reading of it under `faithful` in `recipe_sources.py`.")
SRC_MARK = {"match": "🟢", "departs": "🟡", "": ""}


def row_tag(x):
    if x["state"] == "unread":
        return "⚪ not read"
    if x["state"] == "differs":
        return "🟠 accounted for" if x["explained"] else "🔴 **unaccounted**"
    return "🟢"


def net_tag(r):
    """One mark a net: the worst of its rows, red too when a reader had a problem."""
    nd, nu, nr, _, _ = counts(r)
    return "🔴" if nu or r["problems"] else "⚪" if nr else "🟠" if nd else "🟢"


def rerun_table(reps, reruns):
    """Which nets owe a rerun for the recipe the tree now holds: hand-kept verdicts, the confs' own hours."""
    h = lambda x: "" if x is None else f"{x:g}"
    o = ["### Reruns", "",
         "🔴 a rerun is owed: the recipe moved after the pair landed. 🟢 the landed pair stands. Hand-kept in "
         "`recipe_sources.py` from `planning/paper_parity_reruns.md`; hours are each conf's own estimate on "
         "four RTX 4060 Ti.", "",
         "| net | rerun | JAX conf | h | PJRT conf | h | why |", "|---|:-:|---|--:|---|--:|---|"]
    tj = tp = 0.0
    for r in reps:
        n, v = r["net"], reruns.get(r["net"]["id"])
        if v is None:
            o.append(f"| {md(n['label'])} | ⚪ | | | | | no entry in `RERUNS` |")
            continue
        if v["rerun"]:
            tj += r["eta"][0] or 0
            tp += r["eta"][1] or 0
            o.append(f"| {md(n['label'])} | 🔴 | `{n['jax_conf']}` | {h(r['eta'][0])} | `{n['pjrt_conf']}` | "
                     f"{h(r['eta'][1])} | {md(v['why'])} |")
        else:
            o.append(f"| {md(n['label'])} | 🟢 | | | | | {md(v['why'])} |")
    owed = sum(bool(reruns.get(r["net"]["id"], {}).get("rerun")) for r in reps)
    o.append(f"| **{owed} of {len(reps)} nets** | | | **{tj:g}** | | **{tp:g}** | **{tj + tp:g} h both paths** |")
    return o


def render_md(reps, shared, rev, reruns):
    o = [f"## ImageNet recipes: source, JAX, PJRT (`{rev}`)", "",
         "The JAX and PJRT columns are read from the files each job launches from; the source column and the "
         "departures are hand-kept in `scripts/gates/recipe_sources.py`.", "", LEGEND, "",
         "| net | source | rows read | paths differ | unaccounted | not read | departures | open | JAX = PJRT "
         "| source rows | JAX off source | PJRT off source |",
         "|---|---|--:|--:|--:|--:|--:|--:|:-:|--:|--:|--:|"]
    for r in reps:
        nd, nu, nr, ndep, nopen = counts(r)
        nsrc, oj, op = sum(bool(x["source"]) for x in r["rows"]), off_source(r, "jsrc"), off_source(r, "psrc")
        o.append(f"| {md(r['net']['label'])} | {md(r['fam']['source_short'])} | {len(r['rows'])} | {nd} | "
                 f"{'**' + str(nu) + '**' if nu else 0} | {nr}{' ⚠' if r['problems'] else ''} | {ndep} | {nopen} | {net_tag(r)} | "
                 + (f"{nsrc} | {'🟡 ' if oj else '🟢 '}{oj} | {'🟡 ' if op else '🟢 '}{op} |" if nsrc else "0 | | |"))
    # what needs reading first: every row where the paths differ or a value was not read
    for r in reps:
        d = [x for x in r["rows"] if x["state"] != "same"]
        if not d and not r["problems"]:
            continue
        o += ["", f"### ⚠ {md(r['net']['label'])}", ""]
        o += [f"- ⚠ {md(p)}" for p in r["problems"]]
        if d:
            o += ["", "| item | JAX | PJRT | |", "|---|---|---|---|"]
            o += [f"| {md(x['label'])} | {md(x['jax'])} | {md(x['pjrt'])} | {row_tag(x)} |" for x in d]
    o += [""] + rerun_table(reps, reruns)
    o += ["", "### Departures shared by several nets", "", KIND_NOTE, ""] + dep_table(shared)
    for r in reps:
        n, f = r["net"], r["fam"]
        nd, nu, nr, ndep, nopen = counts(r)
        o += ["", f"<details><summary>{net_tag(r)} <b>{md(n['label'])}</b>: {len(r['rows'])} rows, {nd} differ, "
                  f"{ndep} departures</summary>", "",
              md(f["source"]), "",
              f"- JAX: {md(r['jax_from'])}", f"- PJRT: {md(r['pjrt_from'])}",
              f"- PJRT render: {md(r['render'])}", f"- PJRT data shim: {md(r['shim_from'])}", "",
              "| item | source | JAX | PJRT | JAX vs source | PJRT vs source | JAX = PJRT |",
              "|---|---|---|---|:-:|:-:|:-:|"]
        grp = None
        for x in r["rows"]:
            if x["group"] != grp:
                grp = x["group"]
                o.append(f"| **{md(grp)}** | | | | | | |")
            o.append(f"| {md(x['label'])} | {md(x['source'])} | {md(x['jax'])} | {md(x['pjrt'])} | "
                     f"{SRC_MARK[x['jsrc']]} | {SRC_MARK[x['psrc']]} | {row_tag(x)} |")
        o += ["", "Departures from the source:", ""]
        o += dep_table(r["departures"]) if r["departures"] else ["None recorded beyond the shared rows."]
        o += ["", "</details>"]
    return "\n".join(o) + "\n"


def selftest(data):
    """The control: change one value on one side, in memory, and the row it belongs to must turn.
    A reader that compared a value with itself, or read nothing, would pass the report and fail here."""
    by_id = {n["id"]: n for n in data["nets"]}
    cases = [  # net, which side, what to change, the row that must differ
        ("deit-ti", "jax", ("weightDecay", 0.04), "wd"),
        ("deit-ti", "jax", ("learningRate", 0.0005), "lr"),
        ("deit-ti", "jax", ("minLR", 0.0), "min_lr"),
        ("deit-ti", "jax", ("emaDecay", 0.9999), "ema"),
        ("deit-ti", "jax", ("schedLagEpochs", 0), "sched_lag"),
        ("deit-ti", "jax", ("lnEps", 1e-5), "norm_eps"),
        ("deit-ti", "jax", ("mixChunks", 2), "mix_rows"),
        ("deit-ti", "jax", ("wdExcludeNormBias", False), "wd_scope"),
        ("deit-ti", "jax", ("initPatchEmbedBiasTorch", False), "init_patch_bias"),
        ("deit-s", "jax", ("labelSmoothing", 0.2), "smoothing"),     # S streams Ti's shim
        ("deit-s", "jax", ("randAugmentM", 7.0), "randaug"),
        ("cnx-s", "jax", ("dropPath", 0.3), "drop_path"),
        ("enet-b0", "jax", ("expLRDecayRate", 0.98), "schedule"),
        ("enet-b0", "jax", ("bnMomentum", 0.9), "bn_decay"),
        ("rsb-a3", "jax", ("cooldownEpochs", 0), "epochs"),
        ("deit-ti", "pjrt", {"LEAN_MLIR_EPOCHS": "299"}, "epochs"),
        ("deit-ti", "pjrt", {"LEAN_MLIR_BATCH": "128"}, "batch"),
        ("deit-ti", "pjrt", {"SHIM_MIX_CHUNK": "128"}, "mix_rows"),
        ("deit-ti", "pjrt", {"SHIM_RA_REPLICAS": "2"}, "ra_deal"),
        ("cnx-t", "pjrt", {"LEAN_MLIR_BASE_LR_U": "2000"}, "lr"),
        ("cnx-s", "pjrt", {"LEAN_MLIR_DROP_RATE_U": "100000"}, "drop_path"),
    ]
    fails = 0
    for nid, side, change, key in cases:
        net, jax, pjrt = by_id[nid], Jax(), Pjrt()
        fam = data["families"][net["family"]]
        if side == "jax":
            jenv, _ = conf_env(net["jax_conf"])
            name = jax.by_out[os.path.basename(jenv["PY_REL"])][0]
            base, fields = jax.defs[name]
            jax.defs[name] = (base, {**fields, change[0]: change[1]})
            rep = net_report(net, fam, jax, pjrt)
        else:
            rep = net_report(net, fam, jax, pjrt, env_patch=change)
        row = next((r for r in rep["rows"] if r["key"] == key), None)
        ok = row is not None and row["state"] == "differs"
        fails += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {nid:<8} {side:<4} {change!s:<40} -> row `{key}` "
              f"{row['state'] if row else 'absent'}")
    # the source marks: a row that matches its source must depart once the value moves, on the side
    # that moved and not on the other
    net = by_id["deit-ti"]
    fam = data["families"][net["family"]]
    jax = Jax()
    jenv, _ = conf_env(net["jax_conf"])
    name = jax.by_out[os.path.basename(jenv["PY_REL"])][0]
    base, fields = jax.defs[name]
    was = {r["key"]: r for r in net_report(net, fam, Jax(), Pjrt())["rows"]}
    jax.defs[name] = (base, {**fields, "weightDecay": 0.04, "gradClipNorm": 1.0})
    now = {r["key"]: r for r in net_report(net, fam, jax, Pjrt())["rows"]}
    src_cases = [("wd", "a literal match"), ("clip", "a `faithful` reading")]
    for key, what in src_cases:
        ok = ((was[key]["jsrc"], was[key]["psrc"]) == ("match", "match")
              and (now[key]["jsrc"], now[key]["psrc"]) == ("departs", "match"))
        fails += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} deit-ti  jax  source mark on `{key}` ({what}): "
              f"{was[key]['jsrc']}/{was[key]['psrc']} -> {now[key]['jsrc']}/{now[key]['psrc']}")
    # a variant with no committed render must be reported, not read past
    net = by_id["deit-ti"]
    rep = net_report(net, data["families"][net["family"]], Jax(), Pjrt(),
                     env_patch={"LEAN_MLIR_VARIANT": "emadp256x4dropeps0000001smxerfbf16"})
    ok = any("render not found" in p for p in rep["problems"])
    fails += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} deit-ti  pjrt a variant with no render             -> reported as a reader problem")
    total = len(cases) + len(src_cases) + 1
    print(f"selftest: {total - fails} of {total} controls turned their row")
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="/tmp/recipe_report.md", help="the Markdown page to write")
    ap.add_argument("--net", help="only this net id; its rows are also printed")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on a difference between the paths that no departure accounts for, "
                         "on a value the reader could not resolve, or on a reader problem")
    ap.add_argument("--selftest", action="store_true",
                    help="the control: perturb one value a side in memory and require its row to differ")
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import recipe_sources
    data = {"nets": recipe_sources.NETS, "shared": recipe_sources.SHARED, "families": recipe_sources.FAMILIES}
    if args.selftest:
        sys.exit(1 if selftest(data) else 0)
    jax, pjrt = Jax(), Pjrt()
    nets = [n for n in data["nets"] if not args.net or n["id"] == args.net]
    if not nets:
        sys.exit(f"recipe_report: no net {args.net!r}; have {', '.join(n['id'] for n in data['nets'])}")
    reps = [net_report(n, data["families"][n["family"]], jax, pjrt) for n in nets]
    rev = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip() or "unknown"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render_md(reps, data.get("shared", []), rev, recipe_sources.RERUNS))
    for r in reps:
        if r["net"]["id"] not in recipe_sources.RERUNS:
            r["problems"].append("no entry in recipe_sources.RERUNS")
        elif recipe_sources.RERUNS[r["net"]["id"]]["rerun"] and None in r["eta"]:
            r["problems"].append("a rerun is owed and a conf's ETA names no hours")
    bad = 0
    for r in reps:
        nd, nu, nr, ndep, nopen = counts(r)
        bad += nu + nr + len(r["problems"])
        print(f"{r['net']['label']:<22} rows {len(r['rows']):>2}  differ {nd:>2}  unaccounted {nu:>2}  "
              f"not read {nr:>2}  departures {ndep:>2} ({nopen} open)" + ("  ⚠" if r["problems"] else ""))
        for p in r["problems"]:
            print(f"    ⚠ {p}")
        if args.net or nu or nr:
            for x in r["rows"]:
                if args.net or x["state"] != "same":
                    mark = {"same": " ", "differs": "≠", "unread": "?"}[x["state"]]
                    acc = " (accounted for)" if x["explained"] and x["state"] == "differs" else ""
                    print(f"    {mark} {x['label']:<44} JAX {x['jax']}  |  PJRT {x['pjrt']}{acc}")
    print(f"-> {args.out}")
    if args.strict and bad:
        print(f"recipe_report: {bad} unaccounted differences, unread values or reader problems", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
