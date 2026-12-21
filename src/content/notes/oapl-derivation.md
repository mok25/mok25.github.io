---
title: "Deriving OAPL from First Principles: Off-Policy RL for Reasoning, Gradient Mechanics, and a Unified View of Post-Training"
date: 2026-12-20
summary: Deriving Optimal Advantage-based Policy Optimization from KL-regularized RL, comparing PPO/GRPO under off-policy lag, walking through a gradient update, and unifying LLM post-training objectives.
---

Most modern RL post-training for reasoning models—DeepSeek-R1, Open-Reasoner, and dozens of open replications—starts from **PPO** or **GRPO**. Both work, yet both fight a constant battle against a messy engineering reality: **inference and training are never truly on-policy**.

**OAPL** (*Optimal Advantage-based Policy Optimization with Lagged Inference Policy*, Ritter et al., 2026, [arXiv:2602.19362](https://arxiv.org/abs/2602.19362)) takes a cleaner route. Instead of patching policy lag with importance-sampling ratios and clipping heuristics, it derives a closed-form regression target directly from KL-regularized RL and turns policy optimization into squared error minimization.

This post walks through:
1. [The OAPL formulation (and where it comes from)](#1-the-oapl-formulation)
2. [The PPO and GRPO formulations](#2-the-ppo-and-grpo-formulations)
3. [Why use OAPL instead of GRPO: on-policy vs. off-policy RL](#3-motivation-for-oapl-instead-of-grpo-on-policy-vs-off-policy-rl)
4. [Walking through a single OAPL gradient update](#4-walking-through-an-oapl-gradient-update)
5. [How parameter choices reshape the value function, rewards, and updates](#5-how-parameter-choices-reshape-the-value-function-rewards-and-updates)
6. [When OAPL reduces to other algorithms (REINFORCE, IPO, RFT, KL anchoring)](#6-when-oapl-reduces-to-other-updates)
7. [How this generalizes across all of RL and LLM post-training](#7-generalizing-to-other-rl-and-post-training-updates)

All equations match the from-scratch PyTorch implementation in `src/oapl/loss.py`.

---

## 1. The OAPL Formulation

Start from the standard **KL-regularized RL objective** for a single prompt $x$, relative to a fixed behavior (inference) policy $\pi_{\text{vllm}}$:

$$\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta \, D_{\mathrm{KL}}\!\Big(\pi(\cdot \mid x) \,\Big\|\, \pi_{\text{vllm}}(\cdot \mid x)\Big)$$

where $r(x, y)$ is a scalar reward (for verifiable math, $r(x, y) \in \{0, 1\}$) and $\beta > 0$ controls how tightly $\pi$ is anchored to $\pi_{\text{vllm}}$.

### From KL-Regularized RL to a Closed-Form Identity

This objective has a well-known closed-form optimal policy (the **Boltzmann / Gibbs policy**):

$$\pi^\star(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{vllm}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

where the normalizing partition function is:

$$Z(x) = \sum_{y} \pi_{\text{vllm}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) = \mathbb{E}_{y \sim \pi_{\text{vllm}}(\cdot \mid x)}\!\left[\exp\!\left(\frac{r(x, y)}{\beta}\right)\right]$$

#### Why is the Boltzmann / Gibbs policy actually optimal?

We can prove **global** optimality in three lines without even invoking second derivatives, by rewriting the objective as a single KL divergence against $\pi^\star$.

Write the objective $J(\pi)$ for a fixed prompt $x$ explicitly as a sum over completions $y$:

$$J(\pi) = \sum_{y} \pi(y \mid x)\, r(x, y) - \beta \sum_{y} \pi(y \mid x) \ln \frac{\pi(y \mid x)}{\pi_{\text{vllm}}(y \mid x)}$$

Factor out $-\beta$ and fold $r(x, y) = \beta \ln \exp\!\big(r(x, y)/\beta\big)$ inside the logarithm:

$$J(\pi) = -\beta \sum_{y} \pi(y \mid x) \ln \frac{\pi(y \mid x)}{\pi_{\text{vllm}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)}$$

Now substitute the definition $\pi_{\text{vllm}}(y \mid x)\exp\!\big(r(x, y)/\beta\big) = Z(x)\,\pi^\star(y \mid x)$ and split $\ln\!\big(\frac{\pi}{Z\pi^\star}\big) = \ln\!\big(\frac{\pi}{\pi^\star}\big) - \ln Z(x)$:

$$J(\pi) = \beta \ln Z(x) \underbrace{\sum_{y} \pi(y \mid x)}_{=\,1} - \beta \sum_{y} \pi(y \mid x) \ln \frac{\pi(y \mid x)}{\pi^\star(y \mid x)} = \beta \ln Z(x) - \beta \, D_{\mathrm{KL}}\!\Big(\pi(\cdot \mid x) \,\Big\|\, \pi^\star(\cdot \mid x)\Big)$$

Look at the two terms on the right-hand side:
- **$\beta \ln Z(x)$ does not depend on $\pi$** at all—it is a fixed constant for prompt $x$.
- By **Gibbs' inequality**, $D_{\mathrm{KL}}(\pi \,\|\, \pi^\star) \ge 0$, with equality **if and only if** $\pi(y \mid x) = \pi^\star(y \mid x)$ for every completion $y$.

Since $\beta > 0$, maximizing $J(\pi)$ is identically equivalent to minimizing $D_{\mathrm{KL}}(\pi \,\|\, \pi^\star)$ down to `0`. This immediately gives us two results for free:
1. The Boltzmann / Gibbs distribution $\pi^\star$ is the **unique global maximizer** of the KL-regularized RL objective. *(Equivalently, setting the derivative of the Lagrangian $J(\pi) - \lambda(\sum_y \pi(y \mid x) - 1)$ with respect to each $\pi(y \mid x)$ to zero yields $r(x, y) - \beta\big(\ln\frac{\pi(y \mid x)}{\pi_{\text{vllm}}(y \mid x)} + 1\big) - \lambda = 0$, which solves directly to $\pi(y \mid x) \propto \pi_{\text{vllm}}(y \mid x)\exp(r(x, y)/\beta)$.)*
2. Plugging $\pi = \pi^\star$ back into $J(\pi)$ shows that $\beta \ln Z(x)$ is not an arbitrary definition—it is literally the **optimal value** $V^\star(x) \equiv \max_\pi J(\pi) = J(\pi^\star)$!

Intuitively, each unit of extra reward buys an exponential tilt $e^{r(x, y)/\beta}$ relative to the prior $\pi_{\text{vllm}}$, while the KL penalty resists collapsing all probability mass onto a single sequence (because $\ln \pi$ grows steeply negative when shifting far from $\pi_{\text{vllm}}$). As $\beta \to 0^+$, the exponential sharpens onto the argmax reward; as $\beta \to \infty$, $\pi^\star$ stays pinned to $\pi_{\text{vllm}}$.

#### The Soft Optimal Value and Advantage Identity

From the proof above, the **soft optimal value function** is $V^\star(x) = J(\pi^\star) = \beta \ln Z(x)$:

$$V^\star(x) = \beta \ln \mathbb{E}_{y \sim \pi_{\text{vllm}}(\cdot \mid x)}\!\left[\exp\!\left(\frac{r(x, y)}{\beta}\right)\right]$$

Now take $\beta \ln(\cdot)$ of both sides of the optimal policy expression and rearrange:

$$\beta \ln \frac{\pi^\star(y \mid x)}{\pi_{\text{vllm}}(y \mid x)} = r(x, y) - \beta \ln Z(x) = r(x, y) - V^\star(x) \equiv A^\star(x, y)$$

Look closely at that identity: **for every completion $y$**, the optimal policy satisfies a simple linear equation in log-probability space—the scaled log-ratio between $\pi^\star$ and $\pi_{\text{vllm}}$ equals the **optimal advantage** $A^\star(x, y)$.

### Turning the Identity into a Loss (OAPL)

We cannot compute $Z(x)$ over all possible sequences $y$, so we sample $G$ offline rollouts $y_1, \dots, y_G \sim \pi_{\text{vllm}}(\cdot \mid x)$ (e.g., $G = 8$), record their sequence log-probabilities $\ln \pi_{\text{vllm}}(y_i \mid x)$ and verifier rewards $r(x, y_i)$, and decouple the temperature into two hyperparameters $\beta_1$ and $\beta_2$:

1. **Optimal Value Estimate** (computed via `logsumexp` for numerical stability, detached):
   $$\hat{V}^\star(x) = \beta_1 \left(\operatorname{logsumexp}_{i=1}^{G}\!\left(\frac{r(x, y_i)}{\beta_1}\right) - \ln G\right)$$

2. **Optimal Advantage** (detached):
   $$\hat{A}^\star(x, y_i) = \operatorname{sg}\!\Big[r(x, y_i) - \hat{V}^\star(x)\Big]$$

3. **Squared Regression Loss**:
   $$\mathcal{L}_{\text{OAPL}}(\theta) = \mathbb{E}_{x,\; y \sim \pi_{\text{vllm}}}\!\left[\left(\beta_2 \Big(\ln \pi_\theta(y \mid x) - \operatorname{sg}\!\big[\ln \pi_{\text{vllm}}(y \mid x)\big]\Big) - \hat{A}^\star(x, y)\right)^2\right]$$

where $\operatorname{sg}[\cdot]$ denotes stop-gradient (`.detach()` in PyTorch). Notice what is *missing*: no critic network, no importance-sampling ratios, no clipping thresholds, and no live reference-model forward pass during training.

---

## 2. The PPO and GRPO Formulations

To see what OAPL is replacing, compare it against **PPO** and **GRPO**.

### PPO (Proximal Policy Optimization)

PPO maximizes a clipped importance-sampled surrogate objective at every generated token $t$:

$$\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{x, y \sim \pi_{\text{old}}}\!\left[\frac{1}{|y|} \sum_{t=1}^{|y|} \min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_t\Big)\right]$$

where the token-level **importance-sampling (IS) ratio** is:

$$\rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})}$$

and $\hat{A}_t$ is a per-token advantage estimated via Generalized Advantage Estimation (GAE) using a **separate learned value network (critic)** $V_\phi(x, y_{\le t})$, which typically doubles model VRAM and adds another optimization loop to stabilize.

### GRPO (Group Relative Policy Optimization)

GRPO (DeepSeekMath / DeepSeek-R1) eliminates the critic $V_\phi$ by sampling a group of $G$ completions $y_1, \dots, y_G \sim \pi_{\text{old}}(\cdot \mid x)$ and normalizing rewards within the group:

$$\hat{A}_i^{\text{GRPO}} = \frac{r(x, y_i) - \operatorname{mean}\!\big(r(x, y_{1:G})\big)}{\operatorname{std}\!\big(r(x, y_{1:G})\big) + \varepsilon}$$

Every token in completion $y_i$ receives the same sequence-level advantage $\hat{A}_i^{\text{GRPO}}$, plugged straight back into the PPO clipped surrogate (plus an optional explicit KL penalty to a frozen $\pi_{\text{ref}}$):

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}(\theta)\,\hat{A}_i^{\text{GRPO}},\; \operatorname{clip}\!\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_i^{\text{GRPO}}\Big)\right] + \beta\, D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$$

### Side-by-Side Comparison

| Component | PPO | GRPO | OAPL |
| :--- | :--- | :--- | :--- |
| **Baseline / Value** | Learned critic $V_\phi(x, y_{\le t})$ | Group mean $\bar{r}$ (divided by $\operatorname{std}(r)$) | Soft optimal value $\hat{V}^\star(x)$ via `logsumexp` |
| **Importance Ratio $\pi_\theta / \pi_{\text{old}}$** | Yes (per token) | Yes (per token) | **None** (works directly on $\ln \pi_\theta - \ln \pi_{\text{vllm}}$) |
| **Stability Brake** | Hard ratio clipping $\pm \epsilon$ | Hard ratio clipping $\pm \epsilon$ + KL penalty | Smooth quadratic residual ($\delta_i \to 0$) |
| **Live Ref Model in VRAM** | Usually yes (for KL) | Usually yes (for KL) | **No** ($\ln \pi_{\text{vllm}}$ is cached during rollouts) |
| **Policy Lag Tolerance** | Tight (near on-policy) | Tight (near on-policy) | **High** (hundreds of gradient steps off-policy) |

---

## 3. Motivation for OAPL Instead of GRPO: On-Policy vs. Off-Policy RL

### On-Policy vs. Off-Policy vs. Offline RL

Three terms get conflated constantly in LLM post-training, so it helps to separate them cleanly:

- **On-policy RL:** Trajectories $y$ must be sampled from the *exact* current policy $\pi_\theta$ being updated. After one gradient step, the old rollouts are stale and must be discarded.
- **Off-policy RL:** Trajectories $y$ come from a *different* (usually older or lagged) behavior policy $\pi_{\text{old}} \neq \pi_\theta$, and the update remains mathematically valid as $\pi_\theta$ moves away from $\pi_{\text{old}}$.
- **Offline RL:** An extreme special case of off-policy RL where the dataset is fixed ahead of time with **zero** new environment interaction. (Multi-round OAPL is *iteratively off-policy*: each round trains completely offline on a static Parquet file of rollouts, then syncs weights back to vLLM to collect the next round.)

### Why "On-Policy" LLM RL Is Secretly Off-Policy

In theory, GRPO and PPO assume $\pi_{\text{old}} \approx \pi_\theta$. In practice, modern LLM infrastructure breaks that assumption in three ways:

1. **Inference–Trainer Mismatch:** Fast rollout engines (vLLM, SGLang, FP8/bf16 paged attention) and training engines (PyTorch/FSDP) use different kernels and batching. Even at Step 0 with identical weights, $\ln \pi_\theta(y \mid x) \neq \ln \pi_{\text{vllm}}(y \mid x)$.
2. **Asynchronous Policy Lag:** Generating 8k–32k token reasoning traces is slow. In distributed RL, inference workers keep streaming rollouts from weights $\theta_{t - \Delta}$ while trainers step ahead to $\theta_t$, creating a lag of dozens to hundreds of gradient steps.
3. **VRAM & Throughput Economics:** Co-locating an inference engine and a PyTorch trainer forces constant weight-sync stalls or wasted memory. Being able to run Phase 1 (vLLM rollout generation → Parquet → shut down vLLM) completely separately from Phase 2 (offline PyTorch training) makes single-GPU and asynchronous multi-node pipelines dramatically simpler.

### Why GRPO Struggles Under Lag—and Why OAPL Doesn't

In GRPO/PPO, correcting for $\pi_{\text{old}} \neq \pi_\theta$ relies on the **importance ratio** $\rho(\theta) = \pi_\theta / \pi_{\text{old}} = \exp(\ln \pi_\theta - \ln \pi_{\text{old}})$.

Because $\rho$ is an **exponential**, modest drift in log-space causes ratios to explode or vanish. Clipping stops single-step explosions, but at a cost: once $\rho$ crosses $1 \pm \epsilon$, the gradient shuts off completely, throwing away training signal (or worse, leaving biased updates when clipping triggers asymmetrically on positive vs. negative traces).

OAPL sidesteps importance sampling entirely because it changes the question being asked:

- **Policy gradient (GRPO/PPO)** asks: *"Estimate $\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[r(x, y)]$ using samples from $\pi_{\text{old}}$."* That expectation *depends* on sampling from $\pi_\theta$, so you are forced to reweight by $\pi_\theta / \pi_{\text{old}}$.
- **Advantage regression (OAPL)** asks: *"Find $\pi_\theta$ such that $\beta_2 \ln\frac{\pi_\theta(y \mid x)}{\pi_{\text{vllm}}(y \mid x)} = \hat{A}^\star(x, y)$ holds pointwise on $(x, y)$."*

Because the squared residual is zero if and only if $\pi_\theta = \pi^\star$, **its global minimizer does not depend on the sampling distribution** (as long as $\pi_{\text{vllm}}$ has support over $y$). Working in log-space keeps residuals linear and well-behaved even when $\pi_\theta$ is hundreds of gradient steps ahead of $\pi_{\text{vllm}}$.

---

## 4. Walking Through an OAPL Gradient Update

> *Note: Skip this section if you're already an advanced practitioner—personally, I find walking through the algebra of a single gradient update builds far better intuition than staring at the loss function.*

Consider a batch of $B$ rollouts $\{(x_i, y_i)\}_{i=1}^B$. Define the scalar **residual** for rollout $i$:

$$\delta_i(\theta) \equiv \beta_2 \Big(\ln \pi_\theta(y_i \mid x_i) - \ln \pi_{\text{vllm}}(y_i \mid x_i)\Big) - \hat{A}^\star(x_i, y_i)$$

so the batch loss is simply MSE:

$$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \delta_i(\theta)^2$$

### Step 1: Differentiate the Squared Residual

Because both $\ln \pi_{\text{vllm}}(y_i \mid x_i)$ and $\hat{A}^\star(x_i, y_i)$ are **detached**, their derivatives with respect to $\theta$ are zero:

$$\nabla_\theta \delta_i(\theta) = \beta_2 \, \nabla_\theta \ln \pi_\theta(y_i \mid x_i)$$

*(Sanity check on why `.detach()` is mandatory: if $\ln \pi_{\text{vllm}}$ were accidentally left attached to the current model's computation graph at Step 0, then $\nabla_\theta(\ln \pi_\theta - \ln \pi_\theta) = 0$ and gradients would vanish completely!)*

By the chain rule on $\delta_i(\theta)^2$:

$$\nabla_\theta \mathcal{L}(\theta) = \frac{2\beta_2}{B} \sum_{i=1}^{B} \delta_i(\theta) \, \nabla_\theta \ln \pi_\theta(y_i \mid x_i)$$

### Step 2: Expand Sequence Log-Probabilities to Logits

An autoregressive LLM factorizes a response $y = (y_1, \dots, y_L)$ via the chain rule of probability:

$$\ln \pi_\theta(y \mid x) = \sum_{t=1}^{L} \ln \pi_\theta(y_t \mid x, y_{<t})$$

At each response token $t$, the model produces raw logits $z_t \in \mathbb{R}^V$ over vocabulary size $V$ and computes $\pi_\theta(y_t \mid x, y_{<t}) = \operatorname{softmax}(z_t)_{y_t}$:

$$\ln \pi_\theta(y_t \mid x, y_{<t}) = \ln\!\left(\frac{e^{z_{t, y_t}}}{\sum_{u=1}^{V} e^{z_{t, u}}}\right) = z_{t, y_t} - \ln \sum_{u=1}^{V} e^{z_{t, u}}$$

Differentiate with respect to any vocabulary logit $z_{t, v}$:
- The first term gives $1$ if $v = y_t$ and $0$ otherwise: $\mathbf{1}[v = y_t]$.
- The second term uses $\frac{d}{dz}\ln S = \frac{1}{S}\frac{dS}{dz}$, where only the $u = v$ term depends on $z_{t, v}$:
  $$\frac{\partial}{\partial z_{t, v}} \ln\!\left(\sum_{u=1}^{V} e^{z_{t, u}}\right) = \frac{e^{z_{t, v}}}{\sum_{u=1}^{V} e^{z_{t, u}}} = p_{t, v}$$

Subtracting gives the cleanest identity in all of language modeling:

$$\frac{\partial \ln \pi_\theta(y_t \mid x, y_{<t})}{\partial z_{t, v}} = \mathbf{1}[v = y_t] - p_{t, v}$$

### Step 3: Put It Together Under Gradient Descent

Multiplying Step 1 and Step 2 gives the exact gradient arriving at every logit $z_{i, t, v}$ (with prompt and padding tokens masked to `0`):

$$\frac{\partial \mathcal{L}}{\partial z_{i, t, v}} = \begin{cases} \dfrac{2\beta_2}{B}\,\delta_i(\theta)\,\Big(\mathbf{1}[v = y_{i, t}] - p_{i, t, v}\Big) & \text{if token } t \text{ is in response } y_i \\[8pt] 0 & \text{if token } t \text{ is prompt or pad} \end{cases}$$

Under **gradient descent** ($\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$), the sign flips, so the push on logit $z_{i, t, v}$ is proportional to:

$$-\delta_i(\theta)\,\Big(\mathbf{1}[v = y_{i, t}] - p_{i, t, v}\Big) = \Big(\hat{A}^\star_i - \beta_2 \ln\frac{\pi_\theta}{\pi_{\text{vllm}}}\Big)\Big(\mathbf{1}[v = y_{i, t}] - p_{i, t, v}\Big)$$

Now trace what actually happens to the logits:

- **Winning trace ($\hat{A}^\star_i > 0$, before reaching target):** $-\delta_i > 0$.
  - On the sampled token $v = y_{i,t}$: pushes the logit **up** by $(1 - p_{i,t,y_{i,t}})$ (big push if the model wasn't yet confident, tiny push if $p \approx 0.99$).
  - On every other token $v \neq y_{i,t}$: pulls the logit **down** in proportion to $p_{i,t,v}$ (mostly suppressing the highest-probability wrong distractors).
- **Losing trace ($\hat{A}^\star_i < 0$, before reaching target):** $-\delta_i < 0$.
  - On the sampled token $v = y_{i,t}$: pushes the logit **down**.
  - On every other token $v \neq y_{i,t}$: pushes logits **up** in proportion to $p_{i,t,v}$. This outward redistribution is the **"squeezing effect"**—it is why unregularized negative gradients can inflate garbage tokens or hurt fluency if left unchecked.
- **Self-braking:** As $\beta_2 \ln(\pi_\theta / \pi_{\text{vllm}})$ approaches $\hat{A}^\star_i$, the residual $\delta_i \to 0$ smoothly shuts off the update. If $\pi_\theta$ overshoots, $\delta_i$ flips sign and pulls it back.
- **Why token order isn't lost:** Raising the logits of tokens in `\boxed{3/5}` does *not* raise `\boxed{5/3}`, because every logit vector $z_t$ is conditioned on the exact causal prefix $(x, y_1, \dots, y_{t-1})$. Given `"... \boxed{"`, the model boosts `3` (and lowers `5`); given `"... \boxed{3/"`, it boosts `5` (and lowers `3`). When a winning and losing trace share the same valid initial steps, their opposite gradients roughly cancel on the shared prefix and concentrate signal at the divergent step where the reasoning split.

### Concrete Numerical Walkthrough

Suppose $G = 4$ rollouts for one math prompt get `rewards = [1, 1, 0, 0]`, with $\beta_1 = 1.0$ and $\beta_2 = 0.5$:

1. **Soft value:**
   $$\hat{V}^\star(x) = 1.0 \cdot \left(\ln(e^1 + e^1 + e^0 + e^0) - \ln 4\right) = \ln\!\left(\frac{e + 1}{2}\right) \approx 0.6201$$
2. **Optimal advantages:**
   - Winners ($r = 1$): $\hat{A}^\star = 1 - 0.6201 = +0.3799$
   - Losers ($r = 0$): $\hat{A}^\star = 0 - 0.6201 = -0.6201$
3. **Step 0** ($\pi_\theta = \pi_{\text{vllm}} \implies \text{log\_ratio} = 0$):
   - $\delta_{\text{win}} = -0.3799$, $\delta_{\text{lose}} = +0.6201$
   - Loss: $\mathcal{L}_0 = \operatorname{mean}((\hat{A}^\star)^2) = \frac{1}{2}(0.3799^2 + 0.6201^2) \approx 0.2644$
4. **Equilibrium target ($\delta_i = 0 \implies \text{log\_ratio} = \hat{A}^\star / \beta_2$):**
   - Winners target $\ln(\pi_\theta / \pi_{\text{vllm}}) = +0.3799 / 0.5 \approx +0.76$ ($e^{+0.76} \approx 2.14\times$ more probable).
   - Losers target $\ln(\pi_\theta / \pi_{\text{vllm}}) = -0.6201 / 0.5 \approx -1.24$ ($e^{-1.24} \approx 0.29\times$ as probable).

---

## 5. How Parameter Choices Reshape the Value Function, Rewards, and Updates

Every knob in OAPL has a crisp mathematical effect.

### 1. $\beta_1$: The Value-Function Temperature (Mean vs. Max)

$\beta_1$ appears **only** inside $\hat{V}^\star(x)$, where it smoothly interpolates between the group **mean** and the group **max**:

- **As $\beta_1 \to \infty$:** Taylor-expanding $e^{r_i / \beta_1} = 1 + \frac{r_i}{\beta_1} + O(\beta_1^{-2})$ gives:
  $$\lim_{\beta_1 \to \infty} \hat{V}^\star(x) = \frac{1}{G}\sum_{i=1}^{G} r(x, y_i) = \operatorname{mean}(r)$$
- **As $\beta_1 \to 0^+$:** The largest exponent dominates `logsumexp`:
  $$\lim_{\beta_1 \to 0^+} \hat{V}^\star(x) = \max_{i} r(x, y_i)$$

Look at how that changes the advantage balance on hard vs. easy prompts ($G = 8$, binary rewards):

| Prompt Difficulty | $\beta_1 = 0.2$ (too sharp) | $\beta_1 = 1.0$ (OAPL default) | $\beta_1 \to \infty$ (mean) |
| :--- | :--- | :--- | :--- |
| **Hard (1/8 right)** | $\hat{V}^\star \approx 0.59$ → win `+0.41`, 7 losses `-0.59` | $\hat{V}^\star \approx 0.19$ → win **`+0.81`**, 7 losses `-0.19` | $\hat{V}^\star = 0.125$ → win **`+0.875`**, 7 losses `-0.125` |
| **Easy (7/8 right)** | $\hat{V}^\star \approx 0.97$ → 7 wins `+0.03`, 1 loss `-0.97` | $\hat{V}^\star \approx 0.92$ → 7 wins `+0.08`, 1 loss **`-0.92`** | $\hat{V}^\star = 0.875$ → 7 wins `+0.125`, 1 loss **`-0.875`** |

**Why OAPL decouples $\beta_1 \neq \beta_2$:** In the idealized derivation from Section 1, a single $\beta$ governs both $V^\star_\beta(x)$ and the KL weight $\beta \ln(\pi_\theta / \pi_{\text{vllm}})$. In practice, you want a small KL brake ($\beta_2 \approx 10^{-3}$) so the policy can move meaningfully over long traces—but if you also set $\beta_1 = 10^{-3}$, then $\hat{V}^\star(x)$ collapses to $\max(r) = 1.0$ on every prompt with at least one winner! Winning traces would get $\hat{A}^\star \approx 0$ (zero positive reinforcement) and all gradient energy would go into negative squeezing. Keeping $\beta_1 = 1.0$ while setting $\beta_2 = 10^{-3}$ avoids that collapse.

### 2. $\beta_2$: The KL Brake and Sequence-Length Scaling

$\beta_2$ controls the target log-probability shift:

$$\text{target } \ln\frac{\pi_\theta(y \mid x)}{\pi_{\text{vllm}}(y \mid x)} = \frac{\hat{A}^\star(x, y)}{\beta_2}$$

- **Large $\beta_2$** (e.g., `0.1`–`0.5`): tight leash; small target shift, strong anchor to $\pi_{\text{vllm}}$.
- **Small $\beta_2$** (e.g., `1e-3`): loose leash; target shift of $\sim \pm 500$ nats, allowing substantial exploration over an offline epoch.

**A subtle practical interaction with sequence length:** Because $\ln \pi_\theta(y \mid x) = \sum_{t=1}^{L} \ln \pi_\theta(y_t \mid x, y_{<t})$ is a **sum** over all $L$ response tokens, a $\pm 500$-nat sequence budget behaves very differently at different trace lengths:
- On an **8,000-token** reasoning trace (e.g., `Qwen3-4B-Thinking`), $500$ nats is only $\sim 0.06$ nats/token—a gentle, healthy per-token nudge.
- On a **600-token** short-CoT trace, $500$ nats is $\sim 0.83$ nats/token—so $\beta_2 = 10^{-3}$ barely brakes before per-token probabilities distort, making **likelihood displacement** (even winning traces drifting negative under longer, more frequent losing traces) much easier to trigger.

### 3. Reward Scaling & Shaping

Notice that $\beta_1$ enters as $r / \beta_1$ and $\beta_2$ enters as $\hat{A}^\star / \beta_2$. If you switch from binary verifiable rewards $r \in \{0, 1\}$ to a continuous reward model on $[-5, +5]$ or $[0, 10]$, multiplying $r$ by $10$ is mathematically equivalent to shrinking both $\beta_1$ and $\beta_2$ by $10\times$. Always normalize rewards or scale $(\beta_1, \beta_2)$ proportionally to the reward range.

### 4. Prompt Filtering (0%-Pass vs. 100%-Pass Groups)

- **0%-pass prompts (`r = [0, ..., 0]`):** $\hat{V}^\star = 0 \implies \hat{A}^\star = 0$ for every rollout. There are no winning trajectories to learn from, so standard OAPL drops 0%-pass prompts before training.
- **100%-pass prompts (`r = [1, ..., 1]`):** $\hat{V}^\star = 1 \implies \hat{A}^\star = 0$ for every rollout. Unlike GRPO (where `std(r) = 0` gives zero gradient), OAPL's loss on 100%-pass prompts becomes:
  $$\mathcal{L}_{100\%}(\theta) = \beta_2^2 \Big(\ln \pi_\theta(y \mid x) - \ln \pi_{\text{vllm}}(y \mid x)\Big)^2$$
  Keeping 100%-pass prompts acts as a **zero-target KL anchor** that prevents forgetting on already-solved problems; dropping them focuses 100% of steps on partially solved frontier prompts.

---

## 6. When OAPL Reduces to Other Updates

Looking at OAPL's limiting cases reveals how tightly connected modern RL algorithms really are:

1. **Step 0 ($\pi_\theta = \pi_{\text{vllm}}$) $\implies$ Exact REINFORCE with Soft-Value Baseline**
   At initialization, $\ln(\pi_\theta / \pi_{\text{vllm}}) = 0$, so $\delta_i = -\hat{A}^\star_i$ and the descent update is:
   $$\Delta \theta \propto +2\beta_2 \, \hat{A}^\star_i \, \nabla_\theta \ln \pi_\theta(y_i \mid x_i)$$
   Take $\beta_1 \to \infty$ as well, and $\hat{V}^\star(x) \to \bar{r}$, recovering **classic REINFORCE with a group-mean baseline** (and closely matching RLOO).

2. **Small-drift regime ($\beta_2 \big|\ln\frac{\pi_\theta}{\pi_{\text{vllm}}}\big| \ll |\hat{A}^\star|$) $\implies$ Unclipped Policy Gradient (with AdamW)**
   Whenever the KL residual term is negligible compared to $\hat{A}^\star_i$, the constant factor $2\beta_2$ scales both the gradient and AdamW's second moment $\sqrt{v_t}$ identically, canceling out! In this regime OAPL behaves like an unclipped, advantage-weighted policy gradient until the log-ratio grows large enough for the quadratic brake to kick in.

3. **Pairwise Difference ($G = 2$, $r^+ = 1, r^- = 0$) $\implies$ IPO (Squared-Loss DPO)**
   Subtract the OAPL residuals of a winning rollout $y^+$ and a losing rollout $y^-$ for the same prompt $x$:
   $$\delta(y^+) - \delta(y^-) = \beta_2\!\left(\ln\frac{\pi_\theta(y^+ \mid x)}{\pi_{\text{vllm}}(y^+ \mid x)} - \ln\frac{\pi_\theta(y^- \mid x)}{\pi_{\text{vllm}}(y^- \mid x)}\right) - \big(r(x, y^+) - r(x, y^-)\big)$$
   **$\hat{V}^\star(x)$ cancels identically!** Squaring that difference gives **IPO** (*Identity Preference Optimization*, Azar et al., 2023)—the squared-loss cousin of **DPO** (which replaces the quadratic loss with a logistic/log-sigmoid loss). OAPL is effectively the **pointwise, group-sampled generalization of IPO** where $\hat{V}^\star(x)$ anchors the absolute log-ratio instead of only constraining pairwise differences.

4. **Uniform-reward groups ($r_1 = \dots = r_G$) $\implies$ Pure KL / Log-Ratio Regularization**
   Since $\hat{A}^\star_i = 0$, the objective reduces to $\beta_2^2 (\ln \pi_\theta - \ln \pi_{\text{vllm}})^2$, pulling $\pi_\theta$ directly back toward $\pi_{\text{vllm}}$ on those prompts.

5. **Dropping negative-advantage traces at Step 0 $\implies$ Advantage-Weighted RFT / STaR**
   Masking out $\hat{A}^\star_i \le 0$ leaves $\Delta \theta \propto \sum_{r_i = 1} \hat{A}^\star_i \nabla_\theta \ln \pi_\theta(y_i \mid x_i)$—Rejection-Sampling Fine-Tuning (RFT / STaR) weighted by prompt difficulty (hard prompts with 1/8 wins get higher $\hat{A}^\star$ than easy prompts with 7/8 wins).

6. **$\beta_1 \to 0^+$ with binary rewards $\implies$ Pure Negative Suppression (Unlikelihood)**
   Whenever at least one rollout succeeds, $\hat{V}^\star \to 1$, so winners get $\hat{A}^\star \to 0$ (KL-anchored) and only losing rollouts get $\hat{A}^\star \to -1$ (pushed down).

---

## 7. Generalizing to Other RL and Post-Training Updates

Step back from OAPL's specific formula and look at the gradient we derived in Section 4:

$$\Delta \theta \;\propto\; \sum_{i} \sum_{t \in \text{resp}(i)} w_{i, t} \, \nabla_\theta \ln \pi_\theta(y_{i, t} \mid x_i, y_{i, <t})$$

with the **exact same token-level logit gradient** $\nabla_{z_{i, t}} \ln \pi_\theta(y_{i, t} \mid \cdot) = \mathbf{1}[\cdot = y_{i, t}] - p_{i, t}$ underneath every single term.

Almost every LLM post-training algorithm in use today is a special case of this one equation—differing only in **(1) where the sequences $y_i$ come from** and **(2) how the scalar weight $w_{i, t}$ is computed**:

| Algorithm | Data Source for $y_i$ | Descent Weight $w_{i, t}$ | Braking Mechanism |
| :--- | :--- | :--- | :--- |
| **SFT** | Human / teacher demos $y^\star$ | $+1$ | Positive-only (no negative squeezing) |
| **RFT / STaR** | Filtered model rollouts | $\mathbf{1}[r_i = 1]$ | Drops losing traces entirely |
| **REINFORCE / RLOO** | On-policy rollouts $y_i \sim \pi_\theta$ | $\hat{A}_i$ (e.g., $r_i - \bar{r}_{-i}$) | Optional explicit KL term |
| **PPO** | Rollouts $y_i \sim \pi_{\text{old}}$ | $\hat{A}_{i, t} \cdot \rho_{i, t}(\theta)$ (critic + GAE) | Hard ratio clipping $\operatorname{clip}(\rho, 1\pm\epsilon)$ + KL |
| **GRPO** | Rollouts $y_i \sim \pi_{\text{old}}$ | $\dfrac{r_i - \bar{r}}{\operatorname{std}(r)} \cdot \rho_{i, t}(\theta)$ | Hard ratio clipping $\operatorname{clip}(\rho, 1\pm\epsilon)$ + KL |
| **DPO** | Preference pairs $(y^+, y^-)$ | $+\beta\sigma(-\Delta)$ on $y^+$; $-\beta\sigma(-\Delta)$ on $y^-$ | Sigmoid saturation as margin $\Delta$ grows |
| **IPO** | Preference pairs $(y^+, y^-)$ | $+2\beta(1 - \Delta)$ on $y^+$; $-2\beta(1 - \Delta)$ on $y^-$ | Linear self-braking to `0` at $\Delta = 1$ |
| **OAPL** | Off-policy rollouts $y_i \sim \pi_{\text{vllm}}$ | $2\beta_2\!\left(\hat{A}^\star_i - \beta_2 \ln\dfrac{\pi_\theta(y_i \mid x_i)}{\pi_{\text{vllm}}(y_i \mid x_i)}\right)$ | Linear self-braking to `0` at $\beta_2 \ln(\pi_\theta/\pi_{\text{vllm}}) = \hat{A}^\star_i$ |

### Three Design Axes That Generalize Beyond Math

Viewing all post-training through $\sum_{i, t} w_{i, t} \nabla_\theta \ln \pi_\theta(y_{i, t} \mid \cdot)$ immediately shows how to extend OAPL to new RL domains:

1. **Any reward function works without changing the math:** Verifiable math (`0/1`), unit-tested code (`0/1` or fraction of tests passed), rubrics/LLM judges, or learned reward models all plug straight into $\hat{V}^\star(x)$ as long as $\beta_1$ and $\beta_2$ are scaled to match the reward range.
2. **Sequence-level vs. token-level credit assignment:** Outcome-reward methods (OAPL, GRPO, DPO) broadcast one scalar $w_i$ across all tokens $t$ in response $y_i$. Plugging in a learned critic (PPO), a Process Reward Model (PRM), or step-level verifiers simply turns $w_i$ into a per-token weight $w_{i, t}$ on top of the exact same $\mathbf{1}[v = y_t] - p_t$ logit update.
3. **Masking generalizes cleanly to multi-turn agents (e.g., KARL):** In multi-turn tool-use or search-agent RL, a trajectory interleaves *policy tokens* (thoughts, tool calls, final answer) with *environment tokens* (search results, Python stdout, API responses). Setting `response_mask = 0` on environment tokens sets $w_{i, t} = 0$ on everything the policy didn't generate, while preserving full causal conditioning—the exact same masked `seq_logprobs` mechanism that excludes prompt and pad tokens in math RL.

---

### References
- Ritter et al. (2026), *LLMs Can Learn to Reason Via Off-Policy RL* ([arXiv:2602.19362](https://arxiv.org/abs/2602.19362))
- Shao et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300))
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347))
- Rafailov et al. (2023), *Direct Preference Optimization (DPO)* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290))
- Azar et al. (2023), *A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO)* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036))

