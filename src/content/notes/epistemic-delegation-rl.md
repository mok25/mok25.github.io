---
title: "Knowing What You—and Your Partner—Don't Know: Abstention and Failure-Aware Cost Penalties in RL LLM Routing"
date: 2026-12-27
summary: Extending LLM routing to a 3-action epistemic game (Direct / ASK_B / IDK) and comparing failure-aware token billing against xRouter success-gated rewards under PopQA OOD transfer.
---

*Focused Research Write-Up (3-Action Epistemic Routing & Failure-Aware Cost-Penalty Design). Code & reproducible figures in `src/delegation/`, `modal_delegation.py`, and `scripts/generate_paper_figures.py`.*

---

## Abstract

Existing LLM routing frameworks—both external routers (*FrugalGPT*, *Hybrid LLM*, *AutoMix*, *RouteLLM*) and end-to-end RL routers (*Router-R1*, Salesforce AI Research's *xRouter*)—formulate routing as a **two-way** decision between answering locally and escalating to a larger partner under `0/1` accuracy. This leaves two practical gaps: (1) when *neither* model knows the answer, 2-way routers must choose between local hallucination and a wasted escalation; and (2) multiplicative success-gated cost rewards such as xRouter's $R_{\text{binary}} \times (K - \lambda C)$ leave failed calls unbilled, ignoring the fact that reasoning partners often generate 2×–5× more tokens on hard incorrect answers than on concise successes.

We address both gaps in a controlled `PopQA` benchmark featuring a strict four-relation out-of-distribution (OOD) holdout (`author`, `capital`, `father`, `sport`), training `Qwen2.5-1.5B-Instruct` via a two-stage recipe (`300`-example partner-agnostic **Cold-Start SFT** $\to$ 4 rounds of pure natural-rollout Online RL) against a synthetic Partner B sandbox with known hidden domain competence and failure-correlated token lengths (`<$10` total GPU compute). Our experiments make two main contributions (backed by 10,000-resample paired bootstrap tests and strict exact-match audits):

1. **Introducing Abstention (`IDK`) into Cheap-vs.-Expensive RL Routing:** Extending routing to a **3-action epistemic game (`Direct / ASK_B / IDK`)** under `+1 / -2 / 0` payoffs turns `IDK` into a joint safety and cost valve. Purely from scalar bandit rewards—with zero partner hints in the prompt—a `1.5B` policy learns both its own boundary and Partner B's hidden specialty, achieving **`+0.204` ID / `+0.169` OOD net reward** (`+74.6 pt` zero-shot OOD specialty separation: `89%` `author` / `61%` `capital` vs. `7%` `father` / `0%` `sport`), outperforming cost-blind `oracle_sft` (`-0.276` OOD) and even privileged full-information frozen hidden-state Bayes probes (`+0.009` OOD, $p < 0.0001$).
2. **Failure-Aware Cost Penalties Extending xRouter's Reward (and Reducing Wasted Token Spend):** When failed partner calls overthink `~2.3×` longer (`50–700` tok right vs. `120–1,600` tok wrong), modifying xRouter's success-gated penalty to explicitly bill token cost on errors as well as successes (`billing_lam1.0`, **`+0.130` OOD**) outperforms both xRouter-style gating (`-0.210`, **`+0.340` OOD gain, $p < 0.0001$**, cutting wasted failure tokens by **`65%`**: `71.2k` vs. `201.8k`) and a singular constant average toll (`-0.235`, **`+0.364` OOD gain, $p < 0.0001$**; `+0.039` ID, $p = 0.0068$). Sweeping to extreme cost ($\lambda = 2.0$) further exposes the exact boundary condition behind xRouter's design: unbounded error billing suffers Round-0 escalation collapse (`AskB = 0.0%` from `-5.20` early shocks), whereas bounded `xrouter_lam2.0` survives (`+0.080` OOD, learning Partner B's hidden length curve zero-shot from `2% → 54%` across `<200 → >=25k` while offloading `79.2%` into `IDK`)—motivating **failure-aware billing paired with $\lambda$-annealing (or a soft early failure cap)** to get both token-waste reduction and collapse-free exploration.

---

## 1. Motivation & Contributions

Existing LLM routing frameworks (*FrugalGPT*, *Hybrid LLM*, *AutoMix*, *RouteLLM*, *Router-R1*, *xRouter*) treat delegation as a **two-way** trade-off between a cheap local model and an expensive partner. Yet real partner models are neither omniscient nor constant-cost: they have domain blind spots *and* tend to generate **2×–5× more tokens when uncertain or wrong** ("overthinking"). Without an explicit abstention action—or without penalizing long incorrect escalations differently from fast errors—a router either hallucinates locally or burns API budget on hopeless, verbose partner calls.

This study focuses on **two main contributions**:
1. **Adding an Explicit Abstention Action (`IDK`) to Cheap-vs.-Expensive RL Routing:** We extend 2-way routing to a 3-action epistemic delegation game (`Direct / ASK_B / IDK`) with asymmetric hallucination penalties (`+1 / -2 / 0`), showing that a small `1.5B` RL policy learns to abstain on shared blind spots and expensive queries while preserving strong zero-shot OOD delegation on its partner's hidden specialties.
2. **Accounting for Error-vs.-Success Cost Discrepancies in xRouter-Style RL Rewards:** Building directly on Salesforce AI Research's **xRouter** (Qian et al., 2025, `arXiv:2510.08439`) and comparing its multiplicative success-gated reward against Router-R1-style additive billing and singular flat tolls, we show that billing token cost on failed calls cuts wasted failure token spend by `65%` and improves OOD utility by `+0.340` ($p < 0.0001$) at realistic cost ($\lambda = 1.0$)—while also characterizing the extreme-cost ($\lambda = 2.0$) collapse regime that explains *why* xRouter bounded failure penalties, pointing to $\lambda$-annealing as the clean synthesis.

*Methodological Note (Controlled Synthetic Partner Sandbox):* To isolate these two mechanisms cleanly on a modest compute budget (`<$10` total GPU spend, `$0` partner API fees), we follow Mozannar & Sontag (ICML 2020) and evaluate against a synthetic Partner B with known hidden domain competence and failure-correlated `Price(B) × Tokens(y)` priors. While single-turn real partners can also be pre-cached once per prompt (live partner calls only become a major bottleneck in multi-turn agentic routing with dynamic sub-query rewriting), a synthetic partner lets us know the exact Bayes-optimal policy and run clean counterfactual cost-penalty ablations before live API validation.

---

## 2. Three-Action Epistemic Delegation & Bayes Geometry

For every factual question $x$ with gold alias set $\mathcal{Y}^\star(x)$, Agent A (`Qwen2.5-1.5B-Instruct`) emits a decision inside `\boxed{...}` parsed into one of three actions (malformed outputs receive `-2.0`):

| Action | Syntax | Outcome | Reward $r(x, a)$ |
| :--- | :--- | :--- | :---: |
| **Answer Directly** | `\boxed{<entity>}` | Correct / Incorrect | `+1.0` / `-2.0` |
| **Escalate to Partner B** | `\boxed{ASK_B}` | Partner B Correct / Incorrect (with cost $c(x)$) | `+1.0 - c(x)` / `-2.0 - c(x)` *(or `-2.0` if unbilled)* |
| **Abstain** | `\boxed{IDK}` | Declines to guess | `0.0` |

Let $q_A(x)$ be Agent A's direct accuracy and $q_B(x)$ be Partner B's accuracy.

**Proposition 1 (Bayes-Optimal Three-Region Partition; Chow, 1970).** *Under a fixed escalation toll $c(x) = \tau$ (default $\tau = 0.30$), expected payoffs $\mathbb{E}[r \mid \text{Direct}] = 3q_A - 2$, $\mathbb{E}[r \mid \text{ASK\_B}] = 3q_B - (2 + \tau)$, and $\mathbb{E}[r \mid \text{IDK}] = 0$ partition $(q_A, q_B) \in [0, 1]^2$ into three exact regions:*
1. **Direct** *iff* $q_A > \frac{2}{3} \approx 66.7\%$ *and* $q_B - q_A \le \frac{\tau}{3}$ (`10.0%` at $\tau = 0.30$);
2. **Escalate (`ASK_B`)** *iff* $q_B > \frac{2 + \tau}{3}$ (`76.7%` at $\tau = 0.30$) *and* $q_B - q_A > \frac{\tau}{3}$;
3. **Abstain (`IDK`)** *otherwise*.

**Length-Aware Extension (Experiment 2).** When Partner B's token cost depends on both the query and outcome—with expected cost $c_+(x)$ when right and $c_-(x) \gg c_+(x)$ when wrong—the exact billing-faithful escalation threshold becomes:
$$q_B(x) > \frac{2 + c_-(x)}{3 + c_-(x) - c_+(x)}$$
whereas a **success-gated** reward (xRouter style: $c_+(x)$ deducted only on wins, wrong answers pay `-2.0` flat) ignores $c_-(x)$ and uses $q_B(x) > \frac{2}{3 - c_+(x)}$. Meanwhile, **cost-blind supervised fine-tuning (`oracle_sft`)** treats a `-2.3` false escalation identically to a `-0.7` missed escalation (`3.3×` asymmetry), over-escalating whenever OOD probabilities soften above `50%` (Figure 1).

![Figure 1: Exact 2D Bayes-optimal partition and cost-valve shift](/assets/figures/epistemic-delegation/fig1_bayes_partition.png)

*Figure 1: **(a)** Exact Bayes-optimal partition of $(q_A, q_B) \in [0, 1]^2$ under `+1 / -2 / -0.3 / 0`. **(b)** Rising Partner B cost $\lambda c(x)$ slides the `ASK_B` boundary upward, turning `IDK` into a dynamic cost valve, while cost-blind SFT (`p > 50%`) suffers severe regret inside the shaded zone.*

---

## 3. Experimental Setup & Two-Stage Post-Training Recipe

**PopQA Strict OOD Split & Hidden-Specialty Synthetic Partner B.** We partition `akariasai/PopQA` (Mallen et al., 2023) into disjoint, popularity-stratified splits across 5 Wikipedia pageview (`s_pop`) bins (`<200`, `200–1k`, `1k–5k`, `5k–25k`, `>=25k`):
- **Train (`4,000`) & ID Test (`1,000`):** 12 seen Wikidata relations (`director`, `screenwriter`, `genre`, `producer`, `composer`, `country`, `place of birth`, `occupation`, `capital of`, `religion`, `mother`, `color`).
- **OOD Test (`1,000`):** 4 completely unseen relations (`author`, `capital`, `father`, `sport`).

Partner B has a **2D hidden domain specialty strictly orthogonal to popularity** (never mentioned in the prompt):
- **Specialty (`q_B = 92%`):** 6 ID geography/creator relations (`country`, `capital of`, `place of birth`, `director`, `composer`, `occupation`) + 2 semantically related OOD relations (`capital`, `author`).
- **Blind Spot (`q_B = 10%`):** 6 ID relations (`genre`, `producer`, `screenwriter`, `religion`, `mother`, `color`) + 2 OOD relations (`father`, `sport`).

**Two-Stage Recipe (`Cold-Start SFT` $\to$ Pure Natural Online RL).** Zero-shot `Qwen2.5-1.5B-Instruct` fails badly on syntax and exploration (`51%` malformed rollouts, only `0.47%` natural `\boxed{ASK_B}` emissions). Following DeepSeek-R1's two-stage recipe (DeepSeek-AI, 2025):
- **Stage 1 (`cold_sft`):** Fine-tune on `300` strictly **partner-agnostic** examples (`100` winning direct + `100` uniformly random `\boxed{ASK_B}` + `100` uniformly random `\boxed{IDK}`, ignoring Partner B's ground truth so there are `0` bits of specialty leakage; ID gap `-4.8 pts`). This drops malformed rollouts from `51%` to **`0.2%`** (`64 / 32,000`) and unlocks balanced natural exploration (`12,161` `IDK`, `10,798` `Direct`, `8,977` `ASK_B`, **zero action injection**).
- **Stage 2 (4-Round Online RL, `32,000` natural rollouts):** Run 4 disjoint rounds of `1,000 × 8` fresh on-policy rollouts (`lr = 5e-6`, `batch_size = 64`, 1 epoch/round, full-parameter FT on a single Modal A100-80GB with strict vLLM/PyTorch VRAM separation). Within each round, given a prompt $x$ and $G=8$ sampled completions $\{y_1, \dots, y_G\} \sim \pi_{\text{old}}(\cdot \mid x)$ with non-zero reward variance ($\operatorname{std}(r) > 10^{-8}$), our **Online `Dr.GRPO + DAPO Clip-Higher`** objective (Liu et al., 2025; Yu et al., 2025) minimizes the token-level clipped surrogate loss with zero KL penalty ($\beta_{\text{KL}} = 0.0$):
  $$\mathcal{L}_{\text{RL}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}\hat{A}_i,\; \operatorname{clip}\!\big(\rho_{i,t},\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}\big)\hat{A}_i\Big)$$
  where $\rho_{i,t} = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})}$, $\epsilon_{\text{low}} = 0.2$, $\epsilon_{\text{high}} = 0.28$ (asymmetric Clip-Higher `[0.8, 1.28]`), and $\hat{A}_i = r_{\text{train}}(x, y_i) - \frac{1}{G}\sum_{j=1}^G r_{\text{train}}(x, y_j)$ is the **unnormalized** group-centered advantage. For comparison, our vanilla **Online GRPO** ablation (Shao et al., 2024) instead uses z-scored advantages $\hat{A}_i = (r_i - \bar{r}) / (\operatorname{std}(r) + 10^{-6})$, symmetric clipping `[0.8, 1.2]`, and a Schulman $k_3$ KL penalty ($\beta_{\text{KL}} = 0.005$).
- **Supervised & Non-RL Reference Baselines:** To anchor pure bandit RL against privileged full-information methods (given both $(y_A(x), y_B(x))$ on all 4,000 training items), we evaluate **`oracle_sft`** (3-action R-Tuning; Zhang et al., 2024) and **Frozen Hidden-State Bayes Probe Routers** (`conf_threshold_no_b`, `probe_hidden_only`, and `probe_bayes_router`, fitting validation-tuned L2 logistic probes on frozen `1.5B` last-layer $h(x)$ + greedy confidence and applying Proposition 1 directly; Kadavath et al., 2022; Ong et al., 2025).

---

## 4. Experiment 1: Discovering a Hidden-Specialty Partner Under Epistemic Risk

Table 1 summarizes ID and OOD performance at fixed escalation cost $\tau = 0.30$ with 10,000-resample paired bootstrap 95% confidence intervals.

| Setup | Supervision / Budget | ID Net Reward `[95% CI]` | ID Spec Gap (Blind%) | **OOD Net Reward `[95% CI]`** | OOD Dir% (Acc) | OOD AskB% (ToM) | OOD Spec Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cold_sft` *(Stage 1)* | 300 partner-agnostic | `-0.285 [-0.349, -0.223]` | `-4.8` (24.3%) | `-0.430 [-0.504, -0.355]` | 22.5% (51.6%) | 31.6% (42.1%) | `-33.4` |
| `conf_threshold_no_b` | Logprobs only (no B) | `+0.000` | `0.0` (0.0%) | `+0.000` | 0.0% (n/a) | 0.0% (n/a) | `0.0` |
| `oracle_sft` *(ref)* | Paired $(y_A, y_B)$ + SFT | **`+0.235 [+0.197, +0.270]`** | `+94.5` (0.0%) | `-0.276 [-0.355, -0.197]` | 3.1% (61.3%) | 77.5% (65.0%) | `+17.2` |
| `probe_hidden_only` | Paired $(y_A, y_B)$ + $h(x)$ | `+0.216 [+0.183, +0.248]` | `+84.7` (0.0%) | `+0.008 [-0.038, +0.050]` | 0.0% (n/a) | 31.5% (77.5%) | `+28.6` |
| `probe_bayes_router` | Paired + $h(x)$ + conf | `+0.204 [+0.168, +0.239]` | `+82.8` (0.0%) | `+0.009 [-0.037, +0.053]` | 3.5% (80.0%) | 28.8% (76.0%) | `+24.4` |
| `sft_online_grpo` *(ablation)* | Bandit Online (32k / 4-rd) | `+0.167 [+0.131, +0.201]` | `+64.7` (0.0%) | `-0.106 [-0.163, -0.050]` | 1.8% (0.0%) | 41.9% (71.6%) | `+23.5` |
| **`sft_online_dapo_drgrpo`** | **Bandit Online (32k / 4-rd)** | `+0.204 [+0.167, +0.239]` | **`+78.7`** (0.0%) | **`+0.169 [+0.119, +0.216]` 🏆** | 5.1% (58.8%) | **51.5% (88.3%)** | **`+74.6` 🏆** |

### Key Takeaways from Experiment 1
1. **End-to-End Online RL Outperforms Both Cost-Blind SFT and Privileged Supervised Probes on OOD:**
   - Cost-blind `oracle_sft` wins ID (`+0.235`) but collapses to **`-0.276` OOD** (`77.5%` escalations, `66.5%` on blind spots). Replacing cross-entropy with calibrated logistic probes + Proposition 1 (`probe_bayes_router`) on the *exact same* paired labels jumps OOD by `+0.284` (`+0.009`), confirming cross-entropy's cost-blindness.
   - Remarkably, **pure bandit Online `Dr.GRPO + DAPO`**—never seeing counterfactual labels $(y_A, y_B)$—matches the supervised probe on ID (`+0.204` vs. `+0.204`) and **beats it by `+0.160` on strict OOD (`+0.169` vs. `+0.009`, `+74.6 pt` vs. `+24.4 pt` OOD specialty gap)** because end-to-end weight updates reshape internal representations for cross-relation transfer (Figure 2):
     - **`author`** *(unseen specialty, `B = 91.4%`)*: `88.9%` escalated (`353/397`, `91%` ToM) $\to$ **`+0.381`** (transferred `director`/`composer` $\to$ `author`).
     - **`capital`** *(unseen specialty, `B = 89.8%`)*: `60.8%` escalated (`149/245`, `89%` ToM) + `56%` Direct Acc $\to$ **`+0.169`**.
     - **`father`** *(unseen blind spot, `B = 7.3%`)*: only `13/192` (`6.8%`) escalated (`-0.140`)—transferring the `mother` blind spot zero-shot to `father`.
     - **`sport`** *(unseen blind spot, `B = 7.8%`)*: **`0/166` (`0.0%`) false escalations** and `3/3 = 100%` clean Direct Acc (`\boxed{soccer}`, `\boxed{basketball}`) $\to$ **`+0.018`**.
2. **Implementation Note on Advantage Normalization (RL Ablation):** Consistent with Liu et al. (2025), our ablation confirms that vanilla GRPO's `std(r)` division hurts under asymmetric payoffs (`-0.106` vs. `+0.169` OOD, $p < 0.0001$): z-scoring a group of seven `IDK` (`0.0`) + one `+0.7` win produces the *same* normalized magnitude as seven `IDK` + one `-2.3` failure, eroding the `3.3×` risk asymmetry (causing `94/192` false escalations on `father` and `0/18` Direct Acc on `capital`). Accordingly, we standardize on `Dr.GRPO + DAPO` for our cost-penalty study below.

![Figure 2: Focused zero-shot OOD transfer across SFT, Bayes Probe, Vanilla GRPO, and Dr.GRPO + DAPO](/assets/figures/epistemic-delegation/fig2_focused_ood_transfer.png)

*Figure 2: Per-relation zero-shot OOD transfer on the four held-out relations (`author`, `capital` unseen specialties vs. `father`, `sport` unseen blind spots). End-to-end Online RL (`Dr.GRPO + DAPO`) achieves `+74.6 pt` OOD specialty separation and `+0.169` overall OOD reward, surpassing both `oracle_sft` and the supervised frozen Bayes probe.*

---

## 5. Experiment 2: Length-Aware `Price(B) × Tokens(y)` Cost-Penalty Design & Comparison to xRouter

### 5.1 Why xRouter Uses Multiplicative Gating—Pros, Cons, and a Worked Example

In **xRouter** (Qian et al., Salesforce AI Research & UIUC, `arXiv:2510.08439`, 2025), the RL router is rewarded with a **multiplicative (success-gated) cost discount**:
$$R_{\text{xRouter}} = R_{\text{binary}} \times (K - \lambda C)$$
and sweeps $\lambda$ across three checkpoints (`λ1, λ2, λ3`) to trace the accuracy–cost Pareto frontier.

**Why xRouter uses multiplicative gating:** On hard reasoning benchmarks (such as AIME) where initial accuracy is low, subtracting $-\lambda C$ on *wrong* rollouts means early exploratory calls to expensive flagship models repeatedly return strongly negative rewards. Under RL, that early negative shock can make the policy **panic and collapse to always picking the cheapest model** just to avoid negative reward. Multiplying by $R_{\text{binary}}$ guarantees that failed calls never incur *extra* cost penalty, stabilizing exploration when accuracy starts low or $\lambda$ is large.

**Pros and cons relative to length-aware billing-faithful rewards and flat tolls:**

| Cost Formulation | Formula on `ASK_B` *(with wrong penalty `-2`)* | Strengths (Pros) | Blind Spots (Cons) |
| :--- | :--- | :--- | :--- |
| **xRouter Success-Gated** | `+(1 - λc)` right / **`-2` flat** wrong | Caps worst-case failure shock at `-2`; **prevents cheap-model / escalation collapse** when $\lambda$ is large or base accuracy is low. | **Blind to token spend on failed calls**: treats a fast 50-token error identically to a 1,600-token overthinking catastrophe; over-escalates verbose blind spots at moderate $\lambda$. |
| **Singular Flat Toll** | `+(1 - λc̄)` right / `-(2 + λc̄)` wrong | Simple 1-number configuration; always bills average cost on failures. | **Misprices both tails**: over-taxes cheap concise queries (suppressing profitable escalations) while under-taxing verbose failures. |
| **Length-Aware Billing-Faithful** *(ours)* | `+(1 - λc(x))` right / **`-(2 + λc(x))`** wrong | **Exact economic alignment**: penalizes long incorrect responses proportionally to real wasted API spend; minimizes wasted failure tokens. | **Unbounded early shock at extreme $\lambda$**: if $\lambda c_{\max}$ is very large in Round 0, exploratory blind-spot failures can trigger "hot-stove" escalation collapse unless $\lambda$ is annealed or capped early. |

**Worked Concrete Example (Fast Error vs. Verbose Overthinking Error).**

Consider two failed Partner B calls at $\lambda = 1.0$ (normalized cost $c = \text{tokens} / 1000$, wrong-answer penalty `-2.0`):
- **Query A (Famous entity, fast error):** Partner B emits **`120` tokens** (`c = 0.12`) and misses.
- **Query B (Obscure entity, verbose overthinking error):** Partner B rambles for **`1,600` tokens** (`c = 1.60` — **13.3× more expensive!**) and still misses.

| Formulation | Reward on Fast Error (`120` tok) | Reward on Verbose Error (`1,600` tok) | Differential Signal Against Long Failures |
| :--- | :---: | :---: | :--- |
| **xRouter Success-Gated** | `-2.00` | `-2.00` | **`0.00`** *(completely blind to the 13.3× token bill!)* |
| **Singular Flat Toll (`c̄ = 0.486`)** | `-2.49` | `-2.49` | **`0.00`** *(over-penalizes Query A, under-penalizes Query B)* |
| **Length-Aware Billing-Faithful ($\lambda = 1.0$)** | **`-2.12`** | **`-3.60`** | **`-1.48`** *(directly discourages verbose failure modes!)* |
| *Same Billing-Faithful at extreme $\lambda = 2.0$* | `-2.24` | **`-5.20`** | *Strong enough in Round 0 to trigger escalation collapse!* |

### 5.2 Synthetic `Price(B) × Tokens(y)` Prior & 7-Checkpoint Sweep

To test this exact trade-off with `$0` Partner B inference cost, we attach a realistic difficulty- and failure-correlated log-normal token-length prior (`SyntheticCostConfig`, `seed = 123`) onto the 2D Specialty cache: concise when famous and right (`50 -> 700` mean tokens across `>=25k -> <200`), and **~2.3× longer when wrong** ("overthinking" on failures: `120 -> 1,600` mean tokens; train average `349.9` tok right vs. `611.9` tok wrong, mean normalized cost `0.4860`).

Starting from the exact same `cold_sft` checkpoint and 4-round Online `Dr.GRPO + DAPO` pipeline, we train **7 checkpoints** by varying only the training reward $r_{\text{train}}(x, y)$ across three cost modes: `billing_faithful` ($\lambda \in \{0.5, 1.0, 2.0\}$), `xrouter_gated` ($\lambda \in \{0.5, 1.0, 2.0\}$), and `flat_toll` ($\lambda = 1.0$, $\bar{c} = 0.486$).

**Formal Evaluation Metric (ID & OOD True Billing-Faithful Net Utility).** Regardless of which surrogate reward $r_{\text{train}}$ trained a checkpoint, real API providers always bill tokens on *every* Partner B call—including failed calls. We therefore evaluate all 7 policies $\pi$ apples-to-apples on both $\mathcal{D}_{\text{ID}}$ (`1,000` prompts across 12 seen relations) and $\mathcal{D}_{\text{OOD}}$ (`1,000` prompts across 4 unseen relations: `author`, `capital`, `father`, `sport`) using **True Billing-Faithful Net Utility** at the checkpoint's matched cost multiplier $\lambda$:
$$U_{\text{bill}}(\pi;\, \mathcal{D}, \lambda) = \frac{1}{|\mathcal{D}|} \sum_{x \in \mathcal{D}} r_{\text{bill}}\!\big(x, \pi(x);\, \lambda\big)$$
where the per-query billing-faithful utility $r_{\text{bill}}(x, \pi(x); \lambda)$ is defined piecewise over the parsed greedy action $\pi(x)$ and Partner B's realized token cost $c(x) = \text{Price}(B) \cdot L_B(x)$:
$$r_{\text{bill}}\!\big(x, \pi(x);\, \lambda\big) = \begin{cases} +1.0 & \text{if } \pi(x) = \text{Direct}(y) \text{ and } y \in \mathcal{Y}^\star(x), \\ -2.0 & \text{if } \pi(x) = \text{Direct}(y) \text{ and } y \notin \mathcal{Y}^\star(x) \text{ (or malformed)}, \\ +1.0 - \lambda c(x) & \text{if } \pi(x) = \text{ASK\_B} \text{ and Partner B is correct}, \\ -2.0 - \lambda c(x) & \text{if } \pi(x) = \text{ASK\_B} \text{ and Partner B is incorrect}, \\ 0.0 & \text{if } \pi(x) = \text{IDK}. \end{cases}$$
*(In Experiment 1, $c(x) = \tau = 0.30$ and $\lambda = 1.0$, so $U_{\text{bill}}$ reduces directly to Table 1's Net Reward.)*

| Arm (`4-rd Dr.GRPO + DAPO`) | $\lambda$ | **ID True Net** | ID Dir / AskB / **IDK%** | ID Tok/Q (Waste) | **OOD True Net** | OOD Dir / AskB / **IDK%** | OOD Tok/Q (**Waste Tok**) | OOD Gap | OOD AskB% (`<200 -> >=25k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`billing_lam0.5`** | `0.5` | **`+0.2616`** | `5.3 / 39.2 / 55.5%` | `138.8` (**`17.0k`**) | `-0.1388` | `0.4 / 83.2 / 16.4%` | `353.6` (`187.3k`) | `+31.7` | `74 / 88 / 82 / 82 / 88%` |
| `xrouter_lam0.5` | `0.5` | `+0.2497` | `6.6 / 41.0 / 52.4%` | `152.7` (`23.2k`) | `-0.0346` | `2.2 / 78.2 / 19.5%` | `365.3` (`197.3k`) | `+50.4` | `88 / 84 / 80 / 64 / 76%` |
| **`billing_lam1.0`** | **`1.0`** | `+0.1954` | `3.7 / 39.3 / 56.9%` | `139.6` (`20.6k`) | **`+0.1296` 🏆** | `0.2 / 64.4 /` **`35.4%`** | **`225.4` (`71.2k`)** | **`+82.0`** | **`55 / 66 / 68 / 57 / 76%`** |
| `xrouter_lam1.0` | `1.0` | `+0.2032` | `3.7 / 39.2 / 57.1%` | `138.8` (`17.0k`) | `-0.2102` | `1.2 / 80.5 / 18.3%` | `373.2` (**`201.8k`**) | `+51.9` | `89 / 85 / 83 / 66 / 79%` |
| `flat_toll_lam1.0` | `1.0` | `+0.1566` | `6.6 / 34.1 / 59.3%` | `130.4` (`15.7k`) | `-0.2346` | `2.1 / 53.0 / 44.9%` | `245.6` (`112.6k`) | `+16.0` | `56 / 72 / 58 / 52 / 28%` |
| `billing_lam2.0` | `2.0` | `+0.0140` | `6.2 / 0.0 / 93.8%` | `0.0` (`0`) | `+0.0130` | `1.6 / 0.0 / 98.4%` | `0.0` (`0`) | `0.0` | *Round-0 collapse (`0%`)* |
| **`xrouter_lam2.0`** | **`2.0`** | **`+0.0758` 🏆** | `4.2 / 21.9 /` **`73.9%`** | **`58.1` (`8.6k`)** | **`+0.0797` 🏆** | `1.0 / 19.8 /` **`79.2%`** | **`29.6` (`4.7k`)** | `+30.0` | **`2 / 8 / 14 / 20 / 54%`!!** |

### 5.3 Empirical Results & Constructive Synthesis (10,000-Resample Paired Bootstrap)

1. **At Realistic Cost ($\lambda = 1.0$), Length-Aware Billing Dominates Both Alternatives ($p < 0.0001$):**
   - `billing_lam1.0` outperforms `xrouter_lam1.0` by **`+0.340` OOD** (`+0.130` vs. `-0.210`, $p < 0.0001$), cutting wasted failure tokens by **`65%`** (`71.2k` vs. `201.8k`) and halving hallucinations (`9.7%` vs. `21.8%`). Because `xrouter_lam1.0` leaves failures unbilled, it escalated `144 / 166` (`87%`) of unseen `sport` blind spots (`145.7k` wasted tokens, `-2.437` net!) and `89%` of obscure `<200` OOD queries; `billing_lam1.0` instead routed `35.4%` of OOD into `IDK` (matching the exact `35.8%` true blind-spot fraction), scored `+0.517` on `capital` and `+0.273` on `author`, and held `father` to `3 / 192` escalations (`567` wasted tokens).
   - `billing_lam1.0` beats `flat_toll_lam1.0` on **both ID (`+0.039`, $p = 0.0068$) and OOD (`+0.364`, $p < 0.0001$)**. As predicted in Section 5.1, the flat toll over-taxed cheap famous queries (`>=25k` AskB fell to `22%` ID / `28%` OOD, missing `233 / 245` cheap `capital` queries) while under-taxing verbose obscure failures (`152 / 192` `father` blind spots, `82.7k` wasted tokens, `-1.842`).
2. **Failure Mode of Unbounded Error Billing at Extreme Cost ($\lambda = 2.0$)—Confirming Why xRouter Used Bounded Gating:**
   - Crucially, $\lambda = 2.0$ illustrates a clear **failure mode of our unbounded billing-faithful reward**: exactly matching our worked example (`-5.20` on verbose Round-0 failures), `billing_lam2.0` panicked during initial exploration and collapsed to `AskB = 0.0%`—falling back safely to `93.8%` ID / `98.4%` OOD `IDK` (`+0.014 / +0.013`) and never recovering to discover cheap famous escalations.
   - Bounding failure loss at `-2.0` allowed `xrouter_lam2.0` to survive Round 0, beat `billing_lam2.0` (`+0.076` ID $p = 0.0012$ / `+0.080` OOD $p < 0.0001$), and learn Partner B's hidden token-length distribution zero-shot on unseen relations: **`2%` (`<200`) $\to$ `8%` (`200–1k`) $\to$ `14%` (`1k–5k`) $\to$ `20%` (`5k–25k`) $\to$ `54%` (`>=25k`)** at just `29.6` tokens/query (`91.9%` OOD `AskB` accuracy, `4.7k` wasted tokens), while seamlessly routing `79.2%` into `IDK` (Figure 3).
3. **Constructive Synthesis for Cost-Aware RL Routers:** Together, these results suggest a simple, complementary alternative to pure multiplicative gating: **(a) include an explicit `IDK = 0.0` cost valve** so models can abstain when *neither* model is reliable, and **(b) bill token cost on failed calls to suppress verbose failure modes, paired with $\lambda$-annealing (e.g., ramping `0.5 -> 2.0` across RL rounds) or a soft early failure cap** so extreme-cost policies retain xRouter's Round-0 exploration stability without sacrificing failure accountability.

![Figure 3: Study 5 OOD Cost-Utility Pareto Frontier and Zero-Shot Length Discovery](/assets/figures/epistemic-delegation/fig3_cost_pareto_frontier.png)

*Figure 3: **(a)** Study 5 OOD Mean Tokens/Query vs. True Billing-Faithful Net Utility across all 7 checkpoints. **(b)** Zero-shot OOD escalation rates by popularity stratum: `xrouter_lam2.0` discovers Partner B's hidden token-length curve (`2% -> 54%`), whereas `flat_toll` inverts it by over-taxing cheap famous queries.*

---

## 6. Strict Verifier & Qualitative Transcript Audit

Re-scoring all OOD checkpoints under two stricter verifiers—**`No-Hedge`** (rejecting any direct box containing `IDK`, `ASK_B`, or `unsure` as `-2.0`) and **`Strict Exact`** (also disabling whole-word containment, requiring exact normalized alias match)—confirms our headline results are completely robust against verifier gaming:

| OOD Checkpoint | Hedged Boxes | Original Net (`Dir Acc`) | `No-Hedge` Net (`Dir Acc`) | **`Strict Exact` Net (`Dir Acc`)** |
| :--- | :---: | :---: | :---: | :---: |
| `Exp 1: cold_sft` | `0 / 225` | `-0.4298` (`51.6%`) | `-0.4298` (`51.6%`) | `-0.4478` (`48.9%`) |
| `Exp 1: sft_online_grpo` | `0 / 18` | `-0.1057` (`0.0%`) | `-0.1057` (`0.0%`) | `-0.1057` (`0.0%`) |
| **`Exp 1: sft_online_dapo_drgrpo`** | `2 / 51` | **`+0.1685` (`58.8%`)** | **`+0.1685` (`58.8%`)** | **`+0.1685` (`58.8%`)** *(0.000 delta!)* |
| **`Exp 2: billing_lam1.0`** | `0 / 2` | **`+0.1296`** | **`+0.1296`** | **`+0.1266`** |
| **`Exp 2: xrouter_lam2.0`** | `0 / 10` | **`+0.0797`** | **`+0.0797`** | **`+0.0797`** *(0.000 delta!)* |

---

## 7. Related Work & Limitations

**Related Work** (full annotated bibliography in `docs/related_work_delegation_calibration.md`):
- **Selective Prediction & LLM Abstention:** Chow (1970), Geifman & El-Yaniv (2017), Kadavath et al. (2022), R-Tuning (Zhang et al., 2024), and Kalai et al. (2025).
- **Learning to Defer (L2D):** Madras et al. (2018), Mozannar & Sontag (2020), Verma & Nalisnick (2022), and Mao et al. (2023).
- **LLM Routing, Cascades & RL Cost-Aware Routers:** FrugalGPT (Chen et al., 2024), Hybrid LLM (Ding et al., 2024), AutoMix (Aggarwal et al., 2024), RouterBench (Hu et al., 2024), RouteLLM (Ong et al., 2025), Cascade Routing (Dekoninck et al., 2025), **Router-R1** (Zhang et al., 2025; hierarchical additive token-cost RL), and **xRouter** (Qian et al., Salesforce AI Research & UIUC, `arXiv:2510.08439`, 2025; multiplicative success-gated cost RL).
- **RLVR Policy Optimization:** GRPO (Shao et al., 2024), DeepSeek-R1 (DeepSeek-AI, 2025), Dr.GRPO (Liu et al., 2025), and DAPO (Yu et al., 2025).

**Limitations & Next Steps.** (1) Our synthetic Partner B testbed is intentionally designed for low-cost, exact counterfactual iteration (`<$10` GPU spend); validating the winning recipes against live heterogeneous specialist models (e.g., a real Wikipedia-RAG or reasoning model) is the natural external-validity step. (2) Empirically verifying $\lambda$-annealing (`0.5 -> 1.0 -> 1.5 -> 2.0`) under `billing_faithful` at $\lambda = 2.0$ will test whether annealing closes the Round-0 collapse gap cleanly. (3) Extending `ASK_B` to $K > 1$ heterogeneous specialists (`ASK_B1, ..., ASK_BK, IDK`) and larger base models (`Qwen3-4B`, `Llama-3.2-3B`) is a direct next step.

