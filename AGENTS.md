# AGENTS.md

Working agreement for coding agents in Splice. **This file is the source of truth.**
`CLAUDE.md` is a stub that imports it.

## What this is

**Splice: non-prefix KV cache reuse for memory-augmented agents, extended past AgentKVShift.**

Retrieved memory chunks come back in different orders, which breaks vLLM's prefix cache.
Splice caches each chunk's KV under a hash of its tokens, re-rotates it (RoPE) to its new
position, and then corrects for the cross-chunk attention it missed.

The project has two goals, in this order:

1. **Understand KV caches deeply**: how reused KV goes wrong, layer by layer and token by
   token, measured on a real model.
2. **Build on AgentKVShift**: add a correction that beats its quality-per-recompute trade-off,
   motivated by measurements of where its error comes from.

Phase 1 (done) built the baseline: four existing correction methods in one recompute loop,
one budget formula, and a vLLM connector for method 1. Phase 2 (current) is the AgentKVShift
extension. The phase 1 numbers are the baseline every extension is compared against.

Local-only background (gitignored, not in the public repo):

- [`concept-guide.md`](concept-guide.md): why reused KV is wrong, how CacheBlend and
  AgentKVShift correct it, with section-level paper citations. Read it before touching the
  correction methods.
- [`proposal-nonprefix-kv-reuse-agent-memory.md`](proposal-nonprefix-kv-reuse-agent-memory.md):
  the phase 1 spec (experiment design E0-E5, baselines, statistics).
- [`reports/Non prefix KV reuse project evaluation.md`](reports/Non%20prefix%20KV%20reuse%20project%20evaluation.md):
  research review (prior art, implementation pitfalls, vLLM 0.27.1 connector internals).
  Sources are in `research_notes/`.

## Correction methods (phase 1 baseline)

They differ **only in which tokens get recomputed**:

| # | Method | Recomputes |
|---|---|---|
| 1 | Re-positioning only | nothing |
| 2 | Boundary (EPIC) | first 16–32 tokens of each chunk |
| 3 | Dynamic selection (CacheBlend) | the 10–15% of tokens with the largest V deviation at layer 1 |
| 4 | Offset correction (AgentKVShift) | top-deviation probe tokens per chunk; their mean residual, weighted by `min(d, 1)`, is added to the rest |

## Phase 2: the AgentKVShift extension

**The gap.** AgentKVShift adds one mean shift per chunk to every non-probe token. That
assumes the error is shared across a chunk. E1 says the assumption fails: at a 12% budget it
gets F1 0.210 vs 0.319 for full prefill, and the model answers "not mentioned" far more often.

**Order of work:**

0. **Re-baseline on Qwen3-8B.** E0 gate, then `full`, `full_context`, re-position and the
   AgentKVShift budget sweep over all 1,986 questions.
1. **Diagnose.** Measure the true per-token, per-layer KV error of reused chunks against full
   prefill: its rank, how uniform it is within a chunk, how it grows with depth, and which
   tokens the question attends to. This step is the learning core; keep its plots and notes.
2. **Extend.** Pick the extension the diagnosis supports. Candidates:
   - per-token linear correction fit on the probes (least squares), in place of the mean shift
   - question-aware probe selection (probes chosen by question attention, not layer-1 deviation)
   - boundary + shift hybrid (always recompute chunk starts, shift the rest)
3. **Evaluate** against AgentKVShift and `full` on the same saved retrievals, at the same
   charged budgets, with the E1 protocol below.

A new method is a new plan class in `splice/methods.py` with `initial_set` and `on_layer`,
registered in `make_plan`. Keep the reimplemented AgentKVShift unchanged as the baseline.

## Fixed decisions

- **Model:** Qwen3-8B (`Qwen/Qwen3-8B`, ungated), thinking off. It is dense: all 36 layers
  are full attention (GQA, 8 KV heads, head_dim 128, QK-norm, RoPE theta 1e6), so every
  layer has per-token KV to reuse. Phase 1 ran on Mistral-7B-Instruct-v0.3 (the model
  AgentKVShift reports on LoCoMo); its numbers are not comparable with Qwen3 runs, so the
  phase 2 baselines (full, re-position, AgentKVShift) must be re-run on Qwen3.
- **Hybrid models are out.** Qwen3.5 (e.g. Qwen3.5-9B) has 24 of 32 layers as Gated DeltaNet
  linear attention: no per-token KV, and a recurrent state that depends on every earlier
  token in order. A chunk cached alone can't be reused at a new position there, and those
  layers force a full prefill of every token.
- **Data:** LoCoMo for quality (10 conversations, 1,986 questions). A synthetic pool with
  Zipf-distributed popularity for systems measurements.
- **Compute:** the Futurama cluster (Slurm), on an 80 GB GPU for fp32 and serving runs.
- **No changes to upstream source.** vLLM, Transformers, the model and LoCoMo are used
  unmodified. vLLM serves only method 1, through an external KV connector plugin. Methods
  2–4 and any extension stay in Transformers because they need scheduler changes.
- **Chunks** are whole turns from one session, packed greedily to ~256 tokens, never split
  mid-turn, each starting with LoCoMo's `DATE: ...\nCONVERSATION:\n` header. Each chunk is
  tokenized once; prompts are token-ID concatenations, never re-tokenized text. With the
  Mistral tokenizer the 10 conversations are 17K-31K tokens. `data/` is per tokenizer:
  re-run `prepare_data.py` after a model change (scripts assert the tokenizer matches).
- **Chunk cache convention:** a chunk is prefilled after the opening of the user turn
  (`<|im_start|>user\n` for Qwen3, `[BOS][INST]` for Mistral) and only its slice is kept.
  The system prefix sits at position 0 and is cached exactly. `splice/prompt.py` holds both
  layouts; ChatML text matches `apply_chat_template(enable_thinking=False)`, and ids differ
  only where segments join.
- **Store** holds post-RoPE keys; re-rotation by a position delta in fp32, cast once.
- **Baselines:** `full` (full prefill of the same retrieved prompt) is the reference for every
  method; `full_context` (whole conversation, no retrieval) is the quality ceiling.
- **Headline F1 is categories 1-4.** Category 5 (adversarial, 446 of 1,986 questions) is
  reported separately. Per-category F1 is a headline result.
- **Pin vLLM 0.27.1.** The connector API changes between releases. LMCache's blend path is
  broken on recent vLLM (LMCache issues #4476 and #5101); keep it out of the stack.

## Results so far (phase 1, Mistral-7B-Instruct-v0.3)

- **E0 passed** (Oct 7, 2026, H100, 20 LoCoMo prompts, fp32): worst max-abs
  logit error 4.6e-5 vs HF, 7.3e-5 for 100% recompute, 4.2e-5 for the identity case (gate
  1e-3). bf16 noise floor: mean first-token KL 6.4e-4, max 4.0e-3, top-1 agreement 1.000.
- **E1** (Oct 8, H100, bf16, top-10, all 1,986 questions). F1 cat
  1-4: full 0.319, full_context 0.326, re-position only 0.152. Best at each charged budget:
  AgentKVShift 0.210 @ 0.12, 0.225 @ 0.18, 0.240 @ 0.23, 0.272 @ 0.40, 0.302 @ 0.70;
  CacheBlend and EPIC are at or below it everywhere (EPIC tops out at 0.236 @ 0.28). The
  0.02-F1 @ 10-15% target is not met; AgentKVShift gets within 0.02 only at ~70%. The failure
  is mostly "not mentioned" answers (43% for re-position vs 13% for full), which also inflates
  category-5 accuracy (0.46 vs 0.29). Table and plot in `results/e1/`.
- **E2** k-sweep (300 questions, k = 2..10) in `results/e2/` (`scripts/plot_e2.py`).
- **E3** (conv-26, 199 questions, concurrency 1, median TTFT): connector beats full prefill
  and prefix caching at every k >= 4; at k=10, 26.6 ms vs 60.6 full vs 55.2 prefix (2.28x),
  97% of prompt tokens served from the store. At k=2 it ties prefix caching.
- **E4** (synthetic, k=6, 16 concurrent): no gain up to a reuse rate of 0.49; at 0.75, TTFT
  1.39x and throughput 1.24x vs full; at 0.90, TTFT 1.73x and throughput 1.52x, prefix
  caching 1.14x. Break-even lies between 0.49 and 0.75. Tables in `results/serve/`.
- **E5:** the served path matches Transformers (F1 0.120 vs 0.119 on n=100).
- Nominal ratio != charged budget: layers 0-1 are charged in full.

**Timing caveat.** cuDNN's SDPA kernel rebuilds its plan for every new sequence length
(~40-45 ms per LoCoMo prompt). `SDPA_BACKENDS` in `splice/forward.py` excludes it by default.
The E1 sweep and baseline runs ran with cuDNN allowed: use them for quality only, never their
`prefill_ms`. The eager per-layer loop is launch-bound (~1,500 kernel launches per call), so
CUDA graphs or `torch.compile` are the next speedup.

## Experiment rules

- **E0 is the correctness gate** for every change to the forward loop or a new method. Four
  checks: (a) RoPE round trip returns the original keys; (b) first-layer shifted keys equal
  keys computed directly at the target position, with a tolerance that grows with position;
  (c) 100% recompute equals full-prefill logits; (d) a chunk reused where and after what it
  was cached equals full prefill. Run in fp32 with TF32 off. Re-rotation alone can't match
  full prefill once the preceding context changes; that gap is what correction methods
  close, not an E0 failure.
- Every configuration reads the **same saved retrieval results**. Retrieval runs once, in
  `prepare_data.py`.
- Greedy decoding, one warm-up run, median of 3 repetitions for timings. F1 runs are
  deterministic; compare methods with paired bootstrap CIs and a conversation-level
  bootstrap (only 10 conversations).
- **Budget accounting is one formula for every method:** sum over layers of reusable tokens
  with fresh QKV, divided by (layers x reusable tokens). Layers run in full before a
  selection layer, and the selection layer itself, are charged in full.
- E5 checks method 1 through the vLLM connector against Transformers: identical tokenization
  and matching sampled KV tensors first, then near-identical greedy outputs and F1.

## Reporting results

- **Report what we measure.** If an extension loses to AgentKVShift, that is a finding. Fix
  the protocol before the run, then keep the numbers it gives.
- Write a number into a report only when a run produced it. Keep the run config (model,
  GPU, k, budget, seed) next to each result.
- Claim exactly what the extension adds over AgentKVShift, measured at equal charged budget.

## Prior art to cite

CacheBlend (arXiv 2405.16444), EPIC (2410.15332), AgentKVShift (2607.21604, the method we
extend), LMCache, KVCOMM (2510.12872), KVCMAS (2609.34060), LoCoMo, ProphetKV (2602.02579),
FusionRAG (2601.12904), RelaxKV (2609.33503), the Cestola et al. reuse study (2603.20218),
MiniPIC (2606.13126).

## Code

Python package `splice/`, scripts in `scripts/`, tests in `tests/`, Slurm jobs in `slurm/`.
Things that bite:

- `splice/forward.py` runs the decoder layers by hand on plain tensors with an explicit
  `kv_pos <= q_pos` mask. Selective recompute needs that loop: HF's cache and `model(...)`
  assume contiguous queries and crop K/V, and FlashAttention-2 can't express the mask.
- The recompute set can only shrink with depth. Methods that select at layer 1 (CacheBlend,
  AgentKVShift) run layer 0 and layer-1 QKV for every token, and the budget charges it.
- CacheBlend follows its released code (one selection, V only, global ratio), not its paper.
  AgentKVShift is a reimplementation from Algorithm 1 (no public code); our choices where the
  paper is silent are in the class docstring.
- `scripts/run_eval.py` asserts the assembled ids equal the reference prompt. Keep that.

Setup and commands (local CPU for tests; GPU node for real runs):

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest                       # E0 logic on tiny random Qwen3 + Mistral, CPU, ~1 s
curl -sSL -o data/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
python scripts/prepare_data.py --k 10            # data/chunks.json, data/retrieval_k10.json
python scripts/e0_real.py --n 20                 # E0 gate on the real model + bf16 noise floor
python scripts/run_eval.py --method full         # also: full_context, reposition, epic --epic-k 16,
                                                 #   cacheblend --budget 0.15 --kl, agentkvshift --budget 0.1 --kl
python scripts/analyze.py results/full_top10_bf16.jsonl results/*.jsonl --out results/table.md
python scripts/run_eval.py --method full --topk 6       # first k of the saved top-10 (E2)
```

**Model source.** Jobs default to `Qwen/Qwen3-8B` (`MODEL` in `slurm/env.sh`; ~16 GB bf16).
To reproduce phase 1, set `MODEL=unsloth/mistral-7b-instruct-v0.3`, an ungated mirror whose
weight shards have the same SHA-256 as the gated official repo. Every summary records the
model id. Results land in `results/<name>.jsonl` plus `.summary.json` with the
full config.

**The real model runs only on a cluster GPU node.** `run_eval.py` and `e0_real.py` exit when no CUDA GPU is
present; `--allow-cpu` exists only for smoke tests with a tiny local model.

### Running on the cluster (Futurama)

All GPU runs go to Georgia Tech's Futurama cluster through Slurm. Job scripts are in
`slurm/`. Use the `futurama-cluster` skill for login, partitions and transfers. Usernames
and credentials stay out of this repo: use `GT_USERNAME` as the placeholder.

```bash
# from the laptop, GT VPN on, copy the code
rsync -av --exclude .venv --exclude data --exclude results --exclude '*.egg-info' \
    ./ GT_USERNAME@planetexpress-login.cc.gatech.edu:splice/
# on the login node, from the project directory
bash slurm/setup.sh                       # venv, LoCoMo download, HF access check, tests
bash slurm/submit.sh                      # prepare -> e0 -> smoke (100 questions)
bash slurm/submit.sh --with-baselines     # adds full + full_context over all questions
squeue -u $USER
sbatch --array=0-3 --export=ALL,PER_TASK=4 slurm/array.sbatch slurm/jobs/e1.txt   # 16 configs
```

- Jobs chain with `afterok`, so a failed E0 stops everything after it.

Futurama facts (checked Dec 15, 2026):

- Partition `general` (12 h max). Jobs request `--gres=gpu:h100:1`; `GPU=h200 bash
  slurm/submit.sh` overrides it. There is one H100 node (4 x H100 80GB) and one H200 node
  (4 x H200). Keep the GPU type explicit: `general` also holds AMD MI210/MI300A, ARM GH200
  and GB10, P40 and V100 nodes, and `--gres=gpu:1` can land on any of them.
- System python is 3.9 and there is no `module` command. `slurm/setup.sh` and
  `slurm/setup_vllm.sh` create the venvs with `uv` (in `~/.local/bin`).
- **Storage.** Home is a 50 GB NFS quota shared with other projects (7.4 GB free on Dec 15).
  The model alone is ~16 GB and the conv-26 KV store ~3 GB. There is no shared scratch.
  The H100 node has ~750 GB free on its local disk (`/tmp`); `/localscratch` holds only
  per-job directories. `SPLICE_ROOT` (read by `slurm/env.sh`) sets where the project, venvs
  and HF cache live. On node-local storage, every job (including `prepare.sbatch` and setup)
  must run on that same node.
- Request realistic `-t`: an E1 config over 1,986 questions took ~20 min on an H100.
- Phase 1 results ran on H100 80GB nodes on another cluster. Re-run `slurm/e0.sbatch` on
  each new GPU type before comparing timings with phase 1.

### vLLM connector (method 1)

- `splice/vllm_connector.py` is `ChunkReuseConnector` (KVConnectorBase_V1, vLLM 0.27.1).
  `splice/connector_logic.py` holds the vLLM-free parts (segment matching, block alignment,
  slot mapping, packed re-rotation) and is unit-tested locally.
- vLLM's logical KV cache shape per layer is `(num_blocks, num_kv_heads, block_size,
  2*head_dim)` with K in the first half; keys are cached post-RoPE. The scheduler offers the
  connector a block-aligned local hit and takes its count as the external hit.
- The store is built offline by `scripts/export_store.py` from the Transformers path, in
  vLLM's packed layout: 144 KiB per token for Qwen3-8B (128 KiB for Mistral), so ~3 GB for
  conv-26 and ~40 GB for all ten.
- vLLM has its own venv (`slurm/setup_vllm.sh`) because it pins its own torch. Our package is
  installed there with `--no-deps`.
- Run the connector with prefix caching off.
- E3/E4: `slurm/serve.sbatch`, `scripts/bench_serve.py`, `scripts/analyze_serve.py`. E5:
  `slurm/e5.sbatch`, `scripts/vllm_e5.py` (`--method reposition_aligned` is the Transformers
  reference: reused KV up to the last whole 16-token block, the rest fresh).
