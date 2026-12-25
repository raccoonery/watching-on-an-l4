"""Move one buffer between worlds. Reuses tap.py's setup (everything above its run loop)."""
import sys, json
sys.argv = ["graft", "graft"]
exec(open("tap.py").read().split("for w in ORDER:      # compile")[0])

N, PLAN = [0], {}
_inner = th.CachingAutotuner.run
def hooked(self, *args, **kwargs):
    i = N[0]; N[0] += 1
    r = _inner(self, *args, **kwargs)
    if i in PLAN:
        PLAN[i](self, dict(zip(self.fn.arg_names, args)))
    return r
th.CachingAutotuner.run = hooked

def run(world, plan=None):
    N[0] = 0; PLAN.clear(); PLAN.update(plan or {})
    out = go(world)[0]
    PLAN.clear()
    return out, N[0]

for w in ("none", "probe"):
    go(w); go(w)
Q_AT = {"none": (108, "out_ptr2"), "probe": (110, "out_ptr0")}
q, base = {}, {}
for w, (i, name) in Q_AT.items():
    def keep(k, a, w=w, name=name):
        q[w] = a[name].clone()
        if w == "none":
            keep.kernel = k
            torch.save({n: (v.detach().clone().cpu() if torch.is_tensor(v) else v) for n, v in a.items()}, "a108_args.pt")
            open("a108_kernel.py", "w").write(k.fn.src)
            json.dump({"cfg": {"num_warps": k.launchers[0].config.num_warps, **k.launchers[0].config.kwargs},
                       "args": list(k.fn.arg_names)}, open("a108_cfg.json", "w"), default=str)
    base[w], n = run(w, {i: keep})
    print(w, "launches", n)
torch.save({"q": {w: v.cpu() for w, v in q.items()}, "logits": base}, "graft.pt")

d = (q["none"].float() - q["probe"].float()).abs()
print(f"rotated query: {(d > 0).float().mean().item():.4%} of {d.numel()} elements differ, max |diff| {d.max().item():.5g}")

def lo(x): return [round(v, 2) for v in (x[:, yes[0]] - x[:, no[0]]).tolist()]
def put(name, src):
    return lambda k, a: a[name].copy_(src)
for label, world, donor in (("sham   none+own q ", "none", "none"), ("graft  none+probe q", "none", "probe"),
                            ("sham   probe+own q", "probe", "probe"), ("graft  probe+none q", "probe", "none")):
    i, name = Q_AT[world]
    x, _ = run(world, {i: put(name, q[donor])})
    print(f"{label}: == none bits {torch.equal(x, base['none'])}  == probe bits {torch.equal(x, base['probe'])}  yes-no {lo(x)}")
for w in ("none", "probe"):
    x, _ = run(w); print("after, untouched", w, torch.equal(x, base[w]))
