"""Rerun the fused q-norm+RoPE kernel on its captured inputs, as is and with the normed query rounded."""
import importlib.util, json, re, torch, triton

src = open("a108_kernel.py").read()
args = torch.load("a108_args.pt", weights_only=False)
q = torch.load("graft.pt", weights_only=False)["q"]
cfg = json.load(open("a108_cfg.json"))["cfg"]
name = re.match(r"def (\w+)\(", src).group(1)

def build(source):
    path = f"/content/k_{abs(hash(source))}.py"
    head = ("import triton, triton.language as tl\nfrom torch._inductor.runtime import triton_helpers\n"
            "from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math\n\n@triton.jit\n")
    open(path, "w").write(head + source)
    spec = importlib.util.spec_from_file_location(f"k_{abs(hash(source))}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return getattr(mod, name)

def put(t):
    x = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="cuda"); x.copy_(t.cuda()); return x

def run(source):
    ins = [put(args[n]) for n in ("in_ptr0", "in_ptr1", "in_ptr2")]
    out = torch.empty_strided(args["out_ptr2"].shape, args["out_ptr2"].stride(), dtype=args["out_ptr2"].dtype, device="cuda")
    build(source)[(triton.cdiv(args["xnumel"], cfg["XBLOCK"]),)](*ins, out, args["xnumel"], args["r0_numel"],
        XBLOCK=cfg["XBLOCK"], R0_BLOCK=cfg["R0_BLOCK"], num_warps=cfg["num_warps"])
    torch.cuda.synchronize()
    return out.cpu()

lines = {"tmp21 = tmp11 * tmp20", "tmp38 = tmp28 * tmp37", "tmp58 = tmp48 * tmp57"}
rounded, hits = src, 0
for line in lines:
    assert rounded.count(line + "\n") == 1, line
    rounded = rounded.replace(line + "\n", f"{line.split(' = ')[0]} = ({line.split(' = ')[1]}).to(tl.bfloat16).to(tl.float32)\n")

for label, source in (("as is  ", src), ("rounded", rounded)):
    out = run(source)
    for w in ("none", "probe"):
        d = (out.float() - q[w].float()).abs()
        print(f"{label} vs {w:5s} query: equal={torch.equal(out, q[w])}  differ {(d > 0).float().mean().item():.4%}  max {d.max().item():.5g}")
    torch.save(out, f"replay_{label.strip().replace(' ', '_')}.pt")
