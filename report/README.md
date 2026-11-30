# Same accuracy, different answers: where rounding noise takes hold in diffusion language models

*Investigation report — Ahmed Hedhili, SUP'COM. Built on the DMInfr engine in this repository.*

> **Short version.** Under greedy, bit-reproducible decoding, a perturbation the size of a rounding
> difference leaves the benchmark accuracy of diffusion language models unchanged, but changes
> **6–12% of GSM8K answers** in seven models, and about **a third of MATH-500 answers** in the three
> models tested on it. The noise takes hold in state that later passes read: the **key–value cache**
> and the **tokens committed early**. Keeping the early passes of LLaDA-MoE in BF16 **halves the answers
> that INT8 changes** (12.8% → 6.5%); the same BF16 budget spent late does nothing.
> The main predictions were committed before the runs; the ones that failed are reported below.

Study 1 (the LLaDA-MoE routing study) has its own detailed write-up in
[`ROUTING_FRAGILITY.md`](https://github.com/Ahmed-Hedhili-se/DMInfr/blob/research/routing-fragility/docs/ROUTING_FRAGILITY.md). This report covers the whole investigation.

---

## 1. Why I looked at this

While optimizing DMInfr (fused MoE kernels, kept KV cache, INT8 experts), every change passed the usual
test: benchmark accuracy did not move. Comparing outputs question by question told a different story:
many answers had changed. Decoding is greedy and contains no randomness, so this is not sampling noise.

That raises two questions:

1. If accuracy cannot tell whether an optimization changed the model's behaviour, what can?
2. Diffusion decoding is a sequence of very different passes. **Where** in that sequence does a tiny
   numerical change take hold, and **why**?

**Answer churn** is the metric used throughout: the share of questions (that the control finishes)
whose final answer differs between a perturbed run (an *arm*) and its unperturbed control.

---

## 2. Setup

**Models.** Seven diffusion LMs from three families: LLaDA-MoE-7B-A1B-Instruct (7.4B, 1B active),
LLaDA-8B-Instruct, LLaDA-1.5, Dream-v0-Instruct-7B and SDAR-1.7B/4B/8B-Chat, plus OLMoE-1B-7B-Instruct
as an autoregressive MoE comparison. Tasks: GSM8K and MATH-500.

**Two cache designs.**
- *Kept cache* (LLaDA-MoE in DMInfr, SDAR): a **prime** pass writes the prompt's keys and values once,
  a **finalize** pass appends each finished block, and denoising **steps** read the cache and write
  nothing. At 256 tokens in blocks of 32: 1 prime pass, 256 steps, 8 finalize passes.
- *Rebuilt cache* (LLaDA-8B, LLaDA-1.5, Dream, via a Fast-dLLM-based harness): a refresh pass
  recomputes the prefix at the start of every block.

**Perturbations.** (i) router computed in fp32 instead of bf16; (ii) ±1 bf16 ULP noise on the router
logits; (iii) *residual noise*: ±1 bf16 ULP on the output of layer 0 (works for dense models too);
(iv) INT8 (W8A16) expert weights.

**Pairing.** Every arm is compared with a bit-identical BF16 control: repeated controls are
token-identical down to the step at which each token is committed. Cross-model arms are never paired
across processes or machines; LLaDA-MoE arms run in later containers first pass a 64-question
bit-exact gate.

**Two protocols.**

| protocol | models | prompts and sizes | perturbations |
|---|---|---|---|
| LLaDA-MoE protocol | LLaDA-MoE (+ OLMoE) | 4-shot; all 1,319 GSM8K questions at 256 tokens (660 at 512); all 500 MATH-500 problems at 512 | fp32 router, router noise, INT8 |
| cross-model protocol | all seven | zero-shot; 300–500 GSM8K questions at 256 tokens; 150 MATH-500 problems at 512 | residual noise |

Statistics: 95% Wilson intervals, exact McNemar tests, Holm correction within each confirmatory family.

---

## 3. Results

### 3.1 What: answers move, accuracy does not

![Seven models under residual noise](figures/crossmodel.png)

*GSM8K, 256 tokens, ±1 ULP residual noise. (a) LLaDA-MoE diverges far more often than the dense models;
(b) churn varies much less across models; (c) perturbing only the early steps changes more answers
than perturbing only the late steps, in every model.*

| model (cache) | n | ctrl. acc. | P(diverge) | churn (mean ± SD, 3 draws) | Δacc. (Holm p) | early / late churn |
|---|---:|---:|---:|---:|---:|---:|
| SDAR-1.7B (kept) | 384 | 61.8 | 61.7 | 8.6 ± 0.7 | +0.6 (1) | 4.6 / 0.3 |
| SDAR-4B (kept) | 273 | 51.2 | 52.7 | 6.0 ± 0.9 | +1.4 (1) | 4.8 / 0.0 |
| SDAR-8B (kept) | 379 | 70.6 | 57.0 | 6.2 ± 1.1 | −1.4 (1) | 2.4 / 0.0 |
| Dream-7B (rebuilt) | 243 | 83.0 | 62.6 | 7.0 ± 1.2 | −1.7 (1) | 4.9 / 0.4 |
| LLaDA-8B (rebuilt) | 299 | 78.3 | 48.2 | 8.0 ± 0.7 | −1.0 (1) | 4.7 / 1.0 |
| LLaDA-1.5 (rebuilt) | 300 | 79.3 | 52.0 | 8.0 ± 1.9 | +0.3 (1) | 2.3 / 0.3 |
| LLaDA-MoE (kept) | 250 | 69.4 | 95.2 | 11.6 ± 0.7 | +2.6 (0.96) | 11.2 / 0.4 |

- **No accuracy change survives correction**, because changes go both ways: on LLaDA-MoE under the fp32
  router, 34 GSM8K answers go correct → wrong and 35 wrong → correct. The perturbation reshuffles which
  questions the model gets right.
- **Real numerical changes act the same way** (LLaDA-MoE protocol): fp32 router 11.9% churn on GSM8K at
  256 tokens, 20.1% at 512, 36.9% on MATH-500; INT8 experts 12.8% on GSM8K and 32.2% on MATH-500.
  The closest any arm comes to a significant accuracy change is INT8 on MATH-500 (+4.7 points, p = 0.054).
- **Churn concentrates on uncertain problems**: on MATH-500 under the fp32 router, LLaDA-MoE's churn is
  72% on problems the control gets wrong against 15% on those it gets right.
- **LLaDA-MoE's router is nearly uniform**: 29% of its routed token–layer pairs have a top-k gap below
  one ULP, and router noise flips 26.6% of its expert sets, against 4.3% for Qwen1.5-MoE-A2.7B and
  1.0% for OLMoE.
- **The population matters**: on questions both runs finish, churn is 1.2–9.7%; on all questions with
  strict extraction, 9.4–13.4% (dense) and 27.4% (LLaDA-MoE).

**Ordinary environment changes do the same (unplanned observations).** Two LLaDA-MoE MATH-500 runs
that differed only in which problems shared a batch differed on 92% of 64 outputs: 59 of the 60 rows
whose left padding changed diverged, all 4 whose padding did not reproduced exactly. A fresh SDAR
container with the same GPU model and library pins changed 60% of outputs and 5.7% of answers.

### 3.2 Where: early passes, not single steps

- In all seven models, perturbing the early steps changes more answers than perturbing the late ones
  (2.3–11.2% against 0.0–1.0%), significant at p < 0.01 in six with SDAR's completed sample.
- It is not because answers are written early: on the 251 LLaDA-MoE questions whose answer is written
  in blocks 6–7, perturbing those blocks changes 2.8% of answers, against 27.9% for every pass.
- Perturbing **one denoising step** changes only 0–1.8% of answers. On LLaDA-MoE the **prime pass alone**
  reproduces the full effect (12.3% against 11.9% for every pass).

Early-beats-late is also what you would expect if early perturbations matter simply because more text
follows them. The next section separates the two explanations.

### 3.3 Why: the noise persists through state that later passes read

![Persistence experiment](figures/persistence2.png)

**Restoring the cache helps only before a write.** On LLaDA-MoE, fp32 routing was applied to the prime
pass only, and a clean prompt cache was restored after *k* denoising steps:

| restored after k | 1 | 8 | 31 | **32** | 64 | never |
|---|---:|---:|---:|---:|---:|---:|
| answer churn | 1.9% | 3.5% | 7.7% | **12.8%** | 12.0% | 12.3% |
| P(diverge) | — | — | 56.1% | **91.3%** | — | — |

Between k = 31 and k = 32, block 0's finalize pass writes the first keys and values computed from the
perturbed cache: 283 questions newly diverge and none go the other way (p = 10⁻⁸⁵). After that write,
restoring the clean cache no longer helps. The write is not the whole story: about 60% of the churn
seen at k = 32 has already built up by k = 31, through steps that read the perturbed cache and commit
tokens from it.

**The same holds in a dense model.** On SDAR-8B with residual noise in the prefill, restoring after one
step leaves churn at 0.3% (divergence 2.4%); just before the first block is appended, 0.5% (4.5%);
just after, 5.0% (54.2%), the same as never restoring (4.5%, 54.0%).

**At matched flips, the prime pass dominates.** fp32 routing on a random sixth of the prompt positions in
the prime pass injects 1,134 flipped expert sets per question; fp32 routing in block 0's first
denoising step injects 1,140. The prime subset makes outputs diverge on 93.7% of questions against
10.6% (**8.9× more often**; 673 against 4 discordant pairs) and changes 12.0% of answers against 1.4%.
The subset already saturates divergence, so 8.9 is a lower bound, and the flip count is only a proxy
for dose.

**The cache write outweighs the committed token.** On Dream the first refresh pass also commits a token,
so it was split in two: *cache-only* (perturbed keys/values, clean commit) changes 3.7% of answers;
*commit-only* changes 1.2%. On LLaDA-8B: 1.7% against 0.3%. No question changed in both arms.

### 3.4 How much: what a divergence costs

![Cost of a divergence](figures/hazard_all.png)

Churn splits into how often outputs diverge and what a divergence costs: **churn = P(diverge) × h**.

- **On GSM8K the cost is stable across arms (pre-registered).** Over the 16 GSM8K arms of the LLaDA-MoE
  protocol, h ≈ 0.127 (R² = 0.956). A pre-registered test on 17 new arms of five models held under a
  lenient rule (16 of 17; pooled h = 0.121 [0.097, 0.146]). Late-block arms are the exception
  (h = 0.078 against 0.149 for every-pass arms; post-hoc).
- **The cost grows with the text that remains (post-hoc).** h rises from 0.06 for answers of 64–128
  tokens to 0.44 at 384–512, and 99% of changed answers come from divergences that start before the
  answer and propagate through the text that follows.
- **It does not transfer across tasks (pre-registered; failed).** A remaining-text model frozen on
  GSM8K under-predicted MATH-500: 2 of 6 arms inside their 95% prediction intervals (5 required),
  pooled observed/predicted ratio 1.39 [1.12, 1.80].

![Transfer to MATH-500](figures/h2.png)

---

## 4. What to do about it

### 4.1 Spend precision early

![Selective precision](figures/selective.png)

Holding both weight copies, the precision of each pass was chosen per schedule (LLaDA-MoE protocol,
GSM8K, 256 tokens, n = 805; three contrasts pre-registered and Holm-corrected):

- **P3, early-protected INT8** (prime and finalize passes and all steps of blocks 0–1 in BF16) halves
  INT8's churn, **12.8% → 6.5%**.
- The same token budget spent late (P5) leaves churn at 13.4% (Holm p = 9×10⁻¹¹); the same number of
  late passes (P4) at 12.9% (p = 3×10⁻¹⁰).
- On MATH-500 at 512 tokens, the same kind of schedule cuts INT8's churn by 28%, 32.2% → 23.1%
  (Holm p = 7×10⁻⁴).
- **Cache writes alone are not enough**: keeping only the nine cache-writing passes in BF16 (P2) leaves
  churn at 11.2% (p = 0.12), because early committed tokens also carry the noise.

Limits: P3 keeps 46% of tokens (35% of measured time) in BF16, its outputs still differ from the
reference on 68.4% of questions, and the implementation keeps both weight copies (19.9 GiB against
13.7 GiB). It shows **where** precision helps; it is not yet a deployable configuration.

### 4.2 Evaluate with paired churn, not accuracy alone

If a fraction *d* of questions flip correctness symmetrically, a paired accuracy difference has standard
deviation √(d/n). For LLaDA-MoE under the fp32 router, d = 13.9% on GSM8K and 18.4% on MATH-500, so a
comparison on 200 questions carries 2.6 and 3.0 points of noise from numerics alone, and detecting a
3-point effect with 80% power needs about a thousand questions.

Recommendations:
- report paired churn and McNemar tests alongside accuracy;
- size evaluations against this noise floor;
- pair runs within one process, or across containers only after a bit-exact check;
- fix batches, padding and the container across compared runs.

---

## 5. Pre-registered predictions that failed

All predictions were committed to this repository before the runs they concern.

| prediction | outcome |
|---|---|
| G4′: prime-only carries ≥ 0.70 of the effect in kept caches, 0.25–0.75 in rebuilt caches | **failed** (SDAR-8B 0.59, Dream 0.76) |
| Universality: no accuracy change with churn > 5% and early > late (p < 0.01) on ≥ 5 of 6 dense models | **not met as recorded** (holds only with a rule revised after seeing the data and SDAR's completed sample) |
| A2: Dream commit-only churn ≥ 1.5% | **failed** (1.2%) |
| G5 on SDAR-8B, second and third ratios | **narrowly missed** (rule itself held) |
| MATH-500 churn predictions for LLaDA-MoE | **all too low** |
| Equal-dose prime subset, P(diverge) in [45, 90] | **above** (93.7) |
| H2: frozen remaining-text model transfers to MATH-500 | **failed** |

Corrections made along the way (answer extraction, OLMoE padding, divergence definition, the
cross-model accuracy rule, an excluded non-reproducing container, runs lost on a lab server) are logged
with the original verdicts in the study reports under [`research/data/`](https://github.com/Ahmed-Hedhili-se/DMInfr/tree/research/routing-fragility/research/data).

---

## 6. Limitations and open questions

- **Scope:** seven diffusion models of 2B–8B parameters (one MoE), one autoregressive model, two math
  tasks, A100 GPUs only; the selective-precision results are on LLaDA-MoE only.
- **Calibration:** residual noise was compared with a real change (fp32 router) only on LLaDA-MoE
  (12.0% against 14.4%, p = 0.38: not shown equal).
- **Engine:** the LLaDA-MoE results run on DMInfr; the persistence and split results were reproduced on
  SDAR's own generator and a Fast-dLLM-based harness.
- **Open:** how a ±1 ULP difference grows into a different token inside the network (an
  amplification curve over steps and layers); why late-block divergences cost slightly more than their
  remaining text predicts; why the prime pass's share varies within a cache design; which kernel makes
  outputs padding-sensitive; whether sampling flips the same questions as rounding noise.

---

## 7. Reproducing

- Study reports and raw per-question outputs: [`research/data/`](https://github.com/Ahmed-Hedhili-se/DMInfr/tree/research/routing-fragility/research/data) (checksums in
  `research/data/SHA256SUMS`).
- Analysis code: [`research/`](https://github.com/Ahmed-Hedhili-se/DMInfr/tree/research/routing-fragility/research).
- Headline values are re-derived independently from the raw outputs by
  [`research/verify_headlines.py`](https://github.com/Ahmed-Hedhili-se/DMInfr/blob/research/routing-fragility/research/verify_headlines.py), which does not import the analysis
  code.

## Related work

- Thinking Machines, *Defeating Nondeterminism in LLM Inference* (2025): batch-variant kernels and greedy determinism.
- Yuan et al., *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference* (2025), arXiv:2506.09501.
- Du et al., *Greedy Decoding Is Not Precision-Invariant* (2026), arXiv:2609.26621: the autoregressive counterpart, where flips are decided at the output head.
- Fang et al., *Dataset-Level Metrics Attenuate Non-Determinism in Diffusion Language Models* (2026), arXiv:2604.13413.
- Dutta et al., *Accuracy Is Not All You Need* (NeurIPS 2024), arXiv:2407.09141.
- Wu et al., *Fast-dLLM* (2025), arXiv:2505.22618; Avivi et al., *T²Quant* (2026), arXiv:2610.31198.
