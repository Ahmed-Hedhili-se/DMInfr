# Same accuracy, different answers

### What a rounding error does to a diffusion language model, and where it takes hold

*Ahmed Hedhili · December 2026*

---

This summer I built an inference engine for a diffusion language model, LLaDA-MoE. It's the engine in this
repository: fused MoE kernels, a block-wise KV cache, INT8 experts, the usual optimizations. And like
everyone who optimizes a model, I checked each change the usual way: run the benchmark, check the accuracy
didn't move.

It never moved. Every optimization passed.

Then, out of curiosity, I compared the outputs question by question instead of as one number. A lot of
answers had changed. Not a few: on GSM8K, around one in eight. The accuracy was the same because the
changes went both ways. The model got some questions newly right and an equal number newly wrong.

That bothered me, because decoding was **greedy**. Temperature zero, no sampling, no randomness. Run it
twice and you get the same output, token for token. The only thing I had changed was the arithmetic.

This post is about what I found when I took that seriously.

---

## The setup, in one paragraph

A masked diffusion LM doesn't write left to right. It starts from a block of `[MASK]` tokens and, over many
passes, predicts all of them and commits a few at a time. Engines cache the keys and values of the prompt and
of finished blocks so they don't recompute them. That creates passes that are very different from each
other:

- a **prime** pass that writes the prompt into the cache, once;
- **denoising steps** that read the cache and commit one token each, but write nothing to it;
- **finalize** passes that append each finished block to the cache.

For 256 tokens in blocks of 32, that's 1 prime pass, 256 steps and 8 finalize passes.

So the natural question is: **if a tiny numerical change happens, does it matter which pass it happens in?**

To find out, I perturbed passes one at a time and compared every run with a control that reproduces
bit for bit. The perturbations were tiny on purpose: computing the MoE router in fp32 instead of bf16,
INT8 expert weights, or just adding noise of **±1 unit in the last place** of bf16 to the output of the
first layer. That last one is about the smallest change a GPU kernel can make.

I ran this on seven diffusion models from three families (LLaDA, Dream, SDAR, from 1.7B to 8B parameters,
one of them a mixture-of-experts), on GSM8K and MATH-500. Before each experiment I wrote down what I
expected to see and committed it to the repo, so I couldn't quietly move the goalposts afterwards.

---

## Finding 1: accuracy stays still, answers don't

![Seven models under rounding-level noise](figures/crossmodel.png)

With nothing but ±1 ULP of noise in one layer, **6 to 12% of GSM8K answers changed in every model**. On
MATH-500, in the three models I tested there, it was about **a third**. No accuracy change survived a
statistical correction.

Real optimizations behaved the same way. On LLaDA-MoE, computing the router in fp32 changed 12% of GSM8K
answers; INT8 expert weights changed 12.8%. The closest anything came to a "significant" accuracy change
was INT8 on MATH-500, at +4.7 points, p = 0.054. It went *up*.

Two details made this feel real rather than noisy:

- **It's not random which questions flip.** Churn concentrates on problems the model is unsure about. On
  MATH-500, 72% of the problems LLaDA-MoE gets wrong changed answer, against 15% of those it gets right.
- **Ordinary environment changes do it too.** Two runs that differed only in which problems shared a batch
  disagreed on 92% of outputs: the rows whose padding changed diverged, the rows whose padding stayed the
  same reproduced exactly. A fresh container with the same GPU and the same library versions changed 60%
  of SDAR's outputs.

So "accuracy didn't move" tells you very little about whether a change altered what the model says.

---

## Finding 2: one step barely matters, early passes do

In every one of the seven models, perturbing the **early** steps changed far more answers than perturbing
the **late** ones: 2.3–11.2% against 0.0–1.0%.

But perturbing a single denoising step barely did anything (0–1.8%). And on LLaDA-MoE, perturbing only the
**prime pass**, the one that writes the prompt into the cache, reproduced the full effect of perturbing
everything.

There's an obvious boring explanation for "early beats late": early mistakes have more text after them in
which to grow. I needed an experiment that could tell that apart from a more specific story about the
cache.

---

## Finding 3: the noise lives in what later passes read

![Restoring a clean cache](figures/persistence2.png)

Here's the experiment I'm proudest of. On LLaDA-MoE, I perturbed only the prime pass, so the prompt cache
started out slightly wrong. Then, after *k* denoising steps, I swapped in a clean copy of the prompt cache.

- Restore it after **1 step**: almost no effect (1.9% of answers change).
- Restore it after **31 steps**: some effect has built up (7.7%), carried by the tokens those steps
  committed.
- Restore it after **32 steps**: the full effect (12.8%), and restoring later doesn't help at all.

What happens between step 31 and step 32? Block 0's finalize pass **writes new keys and values into the
cache, computed from the perturbed prompt cache**. Between those two points, 283 questions newly diverged
and not a single one went the other way.

Once a perturbed cache has been used to *write* new cache state, cleaning the original no longer helps. The
noise has moved into state that every later pass reads.

I repeated this on SDAR-8B, a dense model with a different cache design and its own generator code (not my
engine). Same shape: tiny effect before the first block is appended to the cache, full effect right after.

Two more experiments pointed the same way:

- **Equal dose, different pass.** I perturbed a random sixth of the prime pass so that it flipped about as
  many expert choices (1,134 per question) as one denoising step (1,140). The prime-pass version made the
  output diverge **8.9× more often**.
- **Write versus commit.** On Dream, the first refresh pass both writes the cache and commits a token. I
  split it: perturbing only the cache write changed 3.7% of answers; perturbing only the committed token
  changed 1.2%.

So the picture is: **a rounding difference matters when it lands in state that later passes read back**,
mainly the KV cache, and to a lesser degree the tokens committed early.

---

## Finding 4: how much a divergence costs

![What a divergence costs](figures/hazard_all.png)

Not every divergence changes the answer. Churn splits neatly into two parts:

> churn = P(output diverges) × h, where h is the chance a divergence changes the final answer.

On GSM8K, h is surprisingly stable: about **0.127** across arms, and a test on 17 new arms of five models
held (pooled 0.121). It grows with the amount of text left after the divergence: from 0.06 for short
answers to 0.44 for long ones. Almost all changed answers (99%) come from divergences that start *before*
the answer and propagate through the reasoning.

I then made the cost model predict MATH-500 before running it. **It failed**: the real number of changed
answers was 1.39× the prediction. The cost of a divergence depends on the task in ways I don't capture yet.

---

## What to do about it

### Spend precision early

![Selective precision](figures/selective.png)

If early passes carry the noise, protect them. On LLaDA-MoE with INT8 experts, keeping the prime pass,
the finalize passes and the first quarter of blocks in BF16 **halved the answers INT8 changes**, from
12.8% to 6.5%. Spending the *same* BF16 budget on late passes did nothing (13.4%). On MATH-500 the same
idea cut INT8's churn by 28%.

Protecting only the cache-writing passes wasn't enough (11.2%), which fits the picture that early
committed tokens carry noise too.

To be honest about the limits: my implementation keeps two copies of the weights, so this shows **where**
precision helps, not a deployable recipe yet.

### Measure agreement, not just accuracy

If numerics alone flip 14–18% of correctness labels, then a paired accuracy comparison on 200 questions
carries 2.6–3 points of pure noise. Detecting a real 3-point change needs about a thousand questions. So
if you optimize a diffusion LM, I'd suggest:

- report how many answers changed (paired churn), not only accuracy;
- size your evaluation against that noise floor;
- fix batches, padding and the environment when you compare runs.

---

## What didn't work

Writing predictions down before running them means some of them fail in public. These did:

- I predicted the prime pass would carry ≥ 70% of the effect in kept-cache models. SDAR-8B: 59%.
- My "universality" criterion across six models was **not met as recorded**: it only passes with a rule I
  revised after seeing the data, so I don't count it.
- I predicted the committed-token half of Dream's split would change ≥ 1.5% of answers. It changed 1.2%.
- Every MATH-500 churn prediction for LLaDA-MoE was too low.
- The cost model didn't transfer to MATH-500.

I'd rather show these than a cleaner story.

---

## Limitations and what's next

- Seven models up to 8B parameters, math tasks only, A100 GPUs only.
- The mitigation is tested on LLaDA-MoE only.
- I've shown **where** the noise takes hold, not **how** a ±1 ULP difference grows into a different token
  inside the network. The next experiment I want to run is an amplification curve: the distance between
  perturbed and clean hidden states, step by step and layer by layer.
- After that: a code task, a larger diffusion MoE, and a cheap single-copy version of early protection.

---

## Code and data

Everything is in this repository: the engine, the experiment scripts, every pre-registration, the
per-question outputs with checksums, and a script that re-derives the headline numbers from the raw data
without importing the analysis code.

- Engine: [`dminfr/`](../dminfr)
- Research code and study reports: [research branch](https://github.com/Ahmed-Hedhili-se/DMInfr/tree/research/routing-fragility/research)

If you work on diffusion LMs, inference or evaluation and see a hole in this, I'd like to hear it.
