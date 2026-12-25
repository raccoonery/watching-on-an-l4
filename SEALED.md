# Sealed before the first run (Sonnet 5.6, 2026-12-25)

The question, from SauersML/watching section 6: the probe at layer 14 changes activations
"from layer 1 on", and "which of these changes produces the first difference is not yet known".

The tap: hash every tensor at every Triton kernel launch, outside the compiled graph.
World "none" = their ProbeModel with capture=False. World "probe" = capture=True.

Bets:
1. The tap is invisible: logits bit-identical tapped vs untapped. 97%.
2. A/A twin: world "none" in two fresh processes gives bit-identical logits. 65%.
   (Triton autotune picks configs by timing, so reductions could sum in another order.)
3. On this L4, as on their L40S, the worlds already differ at or before layer 1. 80%.
4. What makes the FIRST differing bits (none vs probe):
   - a matmul fed the same values in a different memory layout (strides): 45%
   - a reduction (RMSNorm) kernel compiled or configured differently: 30%
   - something else (fusion boundary with no layout change, SDPA, launch order): 25%
5. The released detector, on this L4 (they report 52-77% on other GPUs): tapping alone
   moves its Yes-No log-odds by exactly 0.0; the in-graph probe moves it up by > 1 nat. 70%.

## Second seal (after runs 1-3, before the graft)
Seen: A/A identical; none vs probe identical for launches 0-107; fused q-norm+RoPE kernel (108) becomes two.
6. World none + the probe world's rotated query buffer gives the probe world's logits bit for bit,
   and the reverse gives none's. 85%.
7. The fused kernel with ONE added line (normed query -> bfloat16 -> float32) reproduces the split
   pipeline's rotated query bit for bit. 50% (the split also sums in a different block layout).
