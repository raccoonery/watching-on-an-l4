"""Where do two worlds first part?  python analyze.py run1 (reads run*.json; no torch needed)"""
import json, sys

def load(tag): return json.load(open(f"{tag}.json"))["worlds"]
bits = lambda rec, side: [a["bits"] for a in rec[side]]

def first(a, b, test):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if test(x, y)), None)

def report(name, a, b):
    same = len(a) == len(b) and all(x["src"] == y["src"] and bits(x, "in") == bits(y, "in") and bits(x, "out") == bits(y, "out") for x, y in zip(a, b))
    print(f"\n== {name}: {len(a)} vs {len(b)} launches; identical={same}")
    if same: return
    tests = {"kernel code": lambda x, y: x["src"] != y["src"],
             "tuning config": lambda x, y: x["config"] != y["config"],
             "input layout (strides)": lambda x, y: [i["stride"] for i in x["in"]] != [i["stride"] for i in y["in"]],
             "input bits": lambda x, y: bits(x, "in") != bits(y, "in"),
             "output bits": lambda x, y: bits(x, "out") != bits(y, "out")}
    found = {k: first(a, b, t) for k, t in tests.items()}
    for k, i in found.items(): print(f"  first difference in {k:24s}: launch {i}")
    i = min(v for v in found.values() if v is not None)
    j = found["output bits"]
    for label, k in (("first any-difference", i), ("first differing OUTPUT bits", j)):
        if k is None: continue
        x, y = a[k], b[k]
        print(f"  --- {label}: launch {k}")
        for side, r in (("A", x), ("B", y)):
            print(f"    {side} {r['full']}  cfg={r['config']}")
            for d in ("in", "out"):
                for t in r[d]: print(f"       {t['arg']:14s} {t['dtype']:9s} {t['shape']} stride {t['stride']} {t['bits']}")

A, A2, A3 = load("run1"), load("run2"), load("run3")
report("A/A none, fresh process", A["none"]["launches"], A2["none"]["launches"])
report("A/A probe, fresh process", A["probe"]["launches"], A2["probe"]["launches"])
report("A/A none, compiled after probe", A["none"]["launches"], A3["none"]["launches"])
report("none vs probe (run1)", A["none"]["launches"], A["probe"]["launches"])
