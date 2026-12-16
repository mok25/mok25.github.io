---
title: checklist for debugging small language model runs
date: 2026-10-04
summary: five quick sanity checks before burning GPU hours on a training script.
---

Most bugs in post-training loops hide silently behind plausible-looking loss curves. Before launching a full run, verify these five things on a tiny model locally:

1. **Causal label shift:** confirm `logits[:, :-1]` aligns with `input_ids[:, 1:]`.
2. **Prompt and padding masks:** verify the count of unmasked tokens equals the exact completion length $|y|$.
3. **Zero-step identity:** when $\pi_\theta = \pi_{\text{old}}$, log-ratios must equal `0.0` within floating-point tolerance.
4. **Detached targets:** confirm reference log-probs and advantage targets carry `requires_grad == False`.
5. **Single-batch overfit:** 30 gradient steps on four synthetic completions should drive the objective close to zero and push positive-advantage samples strictly up.

> A one-minute CPU unit test catches more subtle bugs than ten hours of staring at W&B plots.
