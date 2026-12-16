---
title: off-policy advantage estimation without importance ratios
date: 2026-11-29
summary: notes on separating rollout generation from policy optimization with squared advantage regression.
---

Standard online RLHF and GRPO pipelines tie inference and training tightly together: as soon as the policy drifts slightly from the rollout generator, importance-sampling ratios explode and clipping kicks in.

An appealing alternative is to regress the log-probability ratio directly onto an estimated optimal advantage $\hat{A}^\star(x, y) = r(x, y) - \hat{V}^\star(x)$:

$$\mathcal{L}(\theta) = \mathbb{E}_{x, y \sim \pi_{\text{old}}}\!\left[\left(\beta_2 \left(\ln \pi_\theta(y \mid x) - \ln \pi_{\text{old}}(y \mid x)\right) - \hat{A}^\star(x, y)\right)^2\right]$$

## why this is pleasant in practice

- **Clean phase separation:** generate rollouts offline in vLLM, save sequence log-probs and binary verifier rewards to Parquet, shut down inference, and train on a single GPU.
- **No separate reference forward pass:** $\ln \pi_{\text{old}}(y \mid x)$ is already recorded during rollout sampling.
- **No ratio clipping heuristics:** the squared residual naturally pulls $\ln \pi_\theta$ up on winning completions and down on losing ones without unstable likelihood ratios.

## minimal PyTorch loss

```python
def advantage_regression_loss(
    logp_theta: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    beta2: float = 1e-3,
) -> torch.Tensor:
    log_ratio = logp_theta - logp_old.detach()
    residual = beta2 * log_ratio - advantages.detach()
    return (residual ** 2).mean()
```

In small-scale math experiments, keeping the evaluation clean (unbiased Pass@1, Pass@5, and Pass@10 plus token entropy) matters just as much as the objective itself.
