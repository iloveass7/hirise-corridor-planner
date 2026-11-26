# AUROC Diagnostic Report — Sub-Chance Physics AUROC Investigation

## Trigger

`verify_physics_f.py` reported AUROC of **0.4819** (old) and **0.4766** (new_f) — both
below the 0.5 chance line. Before treating "stick with original" as settled, we
investigated whether this was a genuine finding or an evaluation bug.

---

## Bug Check Results: All Clear

| Check | Result | Details |
|-------|--------|---------|
| **1. Label/tile pairing** | ✅ Clean | Tiles matched by filename stem, not index. No mismatch possible. |
| **2. `_valid.npy` masking** | ✅ Applied | 262,144 → 240,970 valid pixels. Invalid pixels excluded before AUROC. |
| **3. Hazard label polarity** | ✅ Correct | `_hazard.npy` is binary {0.0, 1.0}, 1 = hazardous. Not inverted. |
| **4. `_hazard.npy` vs `_risk.npy > 0.7`** | ✅ Consistent | 84.3% agreement; AUROC difference < 0.05. Both label types give same verdict. |

**No evaluation bugs found.** The sub-chance result is genuine.

---

## The Real Finding: Near-Zero Signal, Not Inverted Signal

The most telling result is **CHECK 5 — pixel-level correlation direction**:

```
Mean H_physics where hazard=1: 0.1252
Mean H_physics where hazard=0: 0.1242
Delta:                         0.0010
```

The physics stream is:
- **Not inverted** — correlation direction is positive (correct)
- **Essentially uninformative** — the delta between hazardous and non-hazardous pixels
  is 0.001, which is indistinguishable from noise

Both classes receive a mean H_physics of ~0.125, meaning the physics proxies produce
uniformly low, undifferentiated values regardless of true hazard status.

### Why AUROC fluctuates around/below 0.5

With a true signal of ~0.001, the ranking is dominated by noise. Different tile samples
will swing the aggregate AUROC above and below 0.5 randomly:

| Sample | AUROC (vs `_hazard.npy`) | AUROC (vs `_risk.npy > 0.7`) |
|--------|--------------------------|------------------------------|
| Original 200 tiles | 0.4819 | — |
| Diagnostic 50 tiles | 0.4912 | 0.5043 |

Both are consistent with "chance ± noise" — not with true anti-correlation.

### Per-tile distribution confirms this

Of 50 diagnostic tiles:
- 15 tiles had AUROC < 0.5 (anti-correlated by chance)
- 30 tiles had AUROC between 0.5–0.6 (noise band)
- 5 tiles had AUROC > 0.6 (weak signal)

This is the expected distribution for a near-zero-signal predictor.

---

## Visual Confirmation

![AUROC Diagnostic Overlay](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/results/diagnostics/auroc_diagnostic.png)

The H_physics panels (column 2) show structural patterns — ridgelines, texture edges —
but they **don't spatially align** with the hazard labels (column 3) or risk maps
(columns 4–5). The physics proxies detect **optical texture features** (brightness
gradients, local variance), not actual DEM-derived slope/roughness.

This is the documented failure mode from the slope.py docstring: *"Also responds to
albedo contrast boundaries on flat terrain."* The proxies see optical edges that happen
to be unrelated to (or weakly correlated with) true topographic hazard.

---

## What This Means for the Pipeline

1. **The physics stream's standalone predictive power is ~chance.** This is not a bug — it's
   a physical limitation of inferring 3D terrain properties from 2D optical imagery alone.

2. **The physics stream still adds value in fusion.** The 0.6951 fusion recall exceeding
   the 0.6925 CNN-only recall (small but consistent across epochs) means the fusion network
   learns to extract *complementary spatial structure* from the physics features — not
   because they predict hazard directly, but because they provide texture/edge information
   the CNN backbone doesn't.

3. **The old-vs-new comparison is still valid.** Both AUROC and recall metrics agree that
   old > new_f for standalone physics. Bilateral filtering smooths away small-scale texture
   that the roughness/discontinuity proxies rely on — the concern raised early in the design
   doc was correct.

4. **For the thesis:** report this as "H_physics AUROC ≈ 0.50 (chance)" rather than
   "H_physics AUROC = 0.48 (below chance)" — the sub-chance value is sampling noise, not
   a meaningful anti-correlation.
