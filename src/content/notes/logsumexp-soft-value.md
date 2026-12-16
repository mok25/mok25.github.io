---
title: logsumexp and the soft optimal value
date: 2026-11-18
summary: why the KL-regularized optimal value takes a smooth maximum over rollouts.
---

When optimizing a policy $\pi$ with a KL penalty against a reference policy $\pi_{\text{ref}}$:

$$\max_{\pi}\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta\, D_{\mathrm{KL}}\!\left(\pi(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\right)$$

the closed-form optimal value function is the log-partition function:

$$V^\star(x) = \beta \ln \mathbb{E}_{y \sim \pi_{\text{ref}}(\cdot \mid x)}\!\left[\exp\!\left(\frac{r(x, y)}{\beta}\right)\right]$$

Given $G$ Monte Carlo samples $y_1, \dots, y_G \sim \pi_{\text{ref}}(\cdot \mid x)$, replacing the expectation with the empirical mean gives a numerically stable `logsumexp` estimator:

$$\hat{V}^\star(x) = \beta \left(\operatorname{logsumexp}_{i=1}^{G}\!\left(\frac{r(x, y_i)}{\beta}\right) - \ln G\right)$$

Notice the two limiting regimes:

- As $\beta \to 0^+$, $\hat{V}^\star(x) \to \max_i r(x, y_i)$ (hard maximum over sampled rollouts).
- As $\beta \to \infty$, $\hat{V}^\star(x) \to \frac{1}{G}\sum_{i=1}^{G} r(x, y_i)$ (simple sample average).

```python
import math
import torch

def estimate_v_star(rewards: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    g = rewards.shape[-1]
    return beta * (torch.logsumexp(rewards / beta, dim=-1) - math.log(g))
```
