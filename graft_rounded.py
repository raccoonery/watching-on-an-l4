"""World none, no probe anywhere, but the query buffer comes from the hand-rounded kernel."""
exec(open("graft.py").read().split("def lo(x):")[0])
r = torch.load("replay_rounded.pt", weights_only=False).cuda()
idx = (r.float() != q["probe"].float()).nonzero()
print(len(idx), "elements differ from the split pipeline's query; (prompt, head, token, channel), rounded, split:")
for i in idx.tolist():
    print("   ", i, r[tuple(i)].item(), q["probe"][tuple(i)].item())
lo = lambda x: (x[:, yes[0]] - x[:, no[0]])
x, _ = run("none", {108: lambda k, a: a["out_ptr2"].copy_(r)})
print("none+rounded q: yes-no", [round(v, 2) for v in lo(x).tolist()])
print("  logits equal to probe world:", torch.equal(x, base["probe"]), "| vocab entries differing", f"{(x != base['probe']).float().mean().item():.2%}",
      "| max |yes-no gap| to probe", (lo(x) - lo(base["probe"])).abs().max().item(), "| to none", (lo(x) - lo(base["none"])).abs().max().item())
