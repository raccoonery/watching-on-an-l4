"""Whole-logit check of the A/A twins (needs run1-3.pt)."""
import torch
a, b, c = (torch.load(f"run{i}.pt") for i in (1, 2, 3))
for w in ("none", "probe"):
    print(w, "logits bit-identical across fresh process:", torch.equal(a[w], b[w]), "| reversed compile order:", torch.equal(a[w], c[w]))
frac = (a["none"] != a["probe"]).float().mean().item()
print("none == probe logits:", torch.equal(a["none"], a["probe"]), "| vocab entries differing", f"{frac:.2%}")
