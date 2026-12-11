<h1 align="center">NOVA-LM</h1>

<p align="center"><img src="assets/banner.svg" alt="NOVA-LM" width="900"></p>

<p align="center">
  <a href="https://github.com/seoan1024/NOVA-LM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/pytorch-2.2%2B-EE4C2C.svg" alt="PyTorch 2.2 or newer">
  <img src="https://img.shields.io/badge/status-research%20prototype-7c3aed.svg" alt="Research prototype">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/parameters-500.00M-0f766e.svg" alt="500.00M parameters">
  <img src="https://img.shields.io/badge/layers-18-0f766e.svg" alt="18 layers">
  <img src="https://img.shields.io/badge/context-1024%20tokens-0f766e.svg" alt="1024 token context">
  <img src="https://img.shields.io/badge/architecture-9%20NOVA%20%2B%209%20attention-0f766e.svg" alt="9 NOVA and 9 attention layers">
  <a href="#verification-and-limitations"><img src="https://img.shields.io/badge/tests-available-2563eb.svg" alt="Tests available"></a>
  <a href="#hugging-face-export"><img src="https://img.shields.io/badge/hugging%20face-export-2563eb.svg" alt="Hugging Face export"></a>
</p>

<p align="center">A 500M-parameter Korean causal language-model research project implemented in PyTorch</p>
<p align="center"><sub>state layers · causal attention · 3-bounce cavity · chunked scan · checkpointing</sub></p>

NOVA-LM is a **500.00M**-parameter (`SEQ_LEN=1024`) PyTorch project for studying Korean text generation and conversational language-model architectures. It alternates NOVA state layers with causal-attention layers in a 1:1 hybrid, combining a path that compresses and updates context via Redheffer scattering states with a path that directly references previous tokens.

The goal is to explore a balance between expressive representations, stable training, and efficient inference in a small model. Memory use and real execution cost matter alongside quality. The repository does not yet contain enough quality, speed, or cost benchmarking to support a claim that NOVA-LM is better than another model. It is a research prototype for testing that hypothesis, not a model with superiority already established.

> **Honest scope:** the current code and tests verify implementation behavior and selected numerical agreements. Korean quality, expressive power, long-context quality, real-time performance, memory savings, and cost advantages require separate experiments.

## Contents

- [What this project studies](#what-this-project-studies)
- [Why these techniques are used](#why-these-techniques-are-used)
- [Core concepts](#core-concepts)
- [Architecture and defaults](#architecture-and-defaults)
- [Layer mind map](#layer-mind-map)
- [Installation](#installation)
- [Quick start](#quick-start)
- [All CLI options](#all-cli-options)
- [Data and checkpoints](#data-and-checkpoints)
- [Hugging Face export](#hugging-face-export)
- [Verification and limitations](#verification-and-limitations)
- [Project structure and license](#project-structure-and-license)

## What this project studies

A causal language model predicts the next token without looking at future tokens. Given `The weather is`, it estimates what token is likely to come next, then repeats that process during generation.

NOVA-LM keeps this training objective and experiments with how information is processed internally:

1. **NOVA state layer:** updates a compact state at each token.
2. **Causal-attention layer:** directly computes which earlier context the current token should reference.
3. **Alternation:** places nine layers of each kind (18 blocks total) in one model so their roles can be studied together.
4. **Stateful generation:** carries NOVA state and attention cache into the next decoding step.

“Deeper expressive power” is a research target, not a measured fact in this repository. To make that claim, matched parameter counts, data, and training budgets would need to be evaluated on fixed Korean benchmarks with loss/perplexity and human evaluation. “Lower cost” also cannot be inferred from parameter count alone; it requires measuring training time, GPU time, peak VRAM, and cost per generated token at matched quality.

## Why these techniques are used

Each component in NOVA-LM is chosen to address specific limitations of pure Transformers and diagonal SSMs (S4/Mamba).

1. **Why Redheffer Star Product passive scattering matrices?**
   - **Beyond diagonal SSMs:** Diagonal state transitions restrict non-commutative cross-channel mixing. NOVA composes rank-2 orthonormal bases $Q_m$ with $SO(2)$ rotations and damped scattering blocks $(R_+, T_-, T_+, R_-)$ via the Redheffer Star Product ($\star$).
   - **Stability, parallelism, and $O(1)$ decoding:** Passivity bounds the spectral norm ($\|M_t\|_2 \le 1$) over long contexts; associativity enables exact parallel/chunked scans during training; and the rank-2 Woodbury identity (`_inv_2x2`) enables $O(1)$-memory sequential updates during generation.
2. **Why 3-Bounce (`CAVITY_BOUNCES = 3`) multi-hop resonant cavity?**
   - A single linear readout $y_0 = M_t q_t$ only performs a 1-hop projection.
   - NOVA's feedback loop `y = y0 + M_all @ (gt * y)` implements a **3rd-order truncated Neumann series** $y^{(3)} = \sum_{k=0}^{3}(M_t \operatorname{diag}(g_t))^k y_0$ approximating the optical cavity fixed-point equation $(I - M_t \operatorname{diag}(g_t))y = y_0$.
   - Because $g_t \in (0, 0.9)$ and $\|M_t\|_2 \le 1$, contraction is guaranteed ($\rho < 0.9$), enabling 1–3 hop associative refinement inside a single layer without adding layers or $O(T^2)$ attention, while bounding residual error to $O(\rho^4)$.
3. **Why a 1:1 hybrid (NOVA + QK-Norm Flash-SDPA)?**
   - Pure state-compression models excel at global summarization and $O(1)$ decoding memory, but fixed-size states struggle with exact verbatim recall.
   - Alternating 1:1 (`ATTN_EVERY = 2`) cuts **inference KV-cache memory by 50%** while letting SDPA layers handle exact token retrieval, with `QK-Norm` preventing attention logit blow-up at 500M scale.
4. **Why multi-timescale `alpha_cap` (25% anchor `0.9996` / 75% fast `0.993`)?**
   - In decay time-constant terms $\tau = 1/(1-\alpha)$, 25% anchor heads ($\tau \approx 2,500$) preserve system prompts and global topic across the 1,024-token context, while 75% fast heads ($\tau \approx 143$) adapt rapidly to local syntax.
5. **Why `float32` scan + chunked associative scan (`C=64`) + `bfloat16` backbone?**
   - In `bfloat16` (7-bit mantissa), $\alpha = 0.9996$ rounds to $1.0$ and breaks decay calibration, so only the scan is isolated in `float32`.
   - Using associativity to split the scan into 64-token chunks with per-chunk checkpointing (`_jit_chunk_scan`) preserves mathematical equivalence while cutting 500M training peak VRAM from **12.63 GB to 8.18 GB**.

## Core concepts

| Concept | Plain-language meaning |
|---|---|
| Token | A small unit processed by the model; it may be a whole word or part of a word. |
| Vocabulary | The set of tokens available to the tokenizer. The default size is 30,720. |
| Causal LM | A model that predicts the next token using only earlier tokens. |
| Hidden dimension | The size of the vector used to represent each token. The default is 1,472. |
| Layer | One transformation block applied to token representations. The default is 18. |
| FFN | A feed-forward network that enriches each token representation. Its inner size is 3,758. |
| Attention head | A parallel view used to retrieve different relationships in context. The default is 23. |
| Context length | The maximum number of tokens processed at once. The default is 1,024. |
| State | Information accumulated by a NOVA layer and passed to later tokens. |
| Attention cache | Stored key/value tensors that avoid recomputing processed context during generation. In inference, a fixed-size circular buffer keeps the recent context. |
| Checkpoint | A file containing model weights and possibly training progress for resuming or deployment. |
| SFT | Supervised fine-tuning: adapting a pretrained model to dialogue and instruction examples. |
| Perplexity | A measure of next-token uncertainty. Lower is generally better under the same evaluation setup, but it does not represent all conversational quality. |

## Architecture and defaults

<p align="center"><img src="assets/architecture.svg" alt="NOVA-LM hybrid architecture" width="900"></p>
<p align="center"><img src="assets/workflow.svg" alt="NOVA-LM project workflow" width="900"></p>

NOVA-LM uses 18 blocks in a 1:1 hybrid configuration. With `ATTN_EVERY=2`, NOVA and attention blocks alternate. NOVA provides both chunked parallel-scan (`_jit_chunk_scan`) and sequential-update implementations; tests check that they agree numerically. Attention uses PyTorch SDPA and RoPE.

| Setting | Default | Meaning |
|---|---:|---|
| Parameters | **500.00M** (`499,998,071`) | The number of trainable weights (`compare.py` Baseline: `500,000,960` = **500.00M**). |
| `VOCAB_SIZE` | 30,720 | Number of BPE token types. |
| `D_MODEL` | 1,472 | Size of each token representation. |
| `N_LAYERS` | 18 | Nine NOVA layers plus nine attention layers. |
| `ATTN_HEADS` | 23 | Number of attention heads; 64 dimensions per head. |
| `SCATTER_DIM` | 928 | Internal NOVA state representation size. |
| `SCATTER_HEADS` | 29 | Number of NOVA state heads; 32 dimensions per head. |
| `ATTN_EVERY` | 2 | Controls how frequently attention blocks are placed. |
| `FFN_HIDDEN` | 3,758 | Inner dimension of the feed-forward network. |
| `CAVITY_BOUNCES` | 3 | 3rd-order truncated Neumann series resonance passes inside NOVA. |
| `SEQ_LEN` | 1,024 | Default maximum input length. |
| `TOKENIZER_MAX_TEXTS` | 50,000 | Maximum representative texts used to build the BPE vocabulary. |
| `TOKENIZER_MAX_CHARS` | 4,096 | Maximum characters read from one representative text. |

NOVA layers do not make the entire model constant-memory. NOVA state is compact, and inference attention KV uses a fixed-size circular buffer for the most recent `SEQ_LEN=1024` tokens. Active chat-session caches stay on the inference device instead of traveling back and forth to the CPU. Real efficiency depends on implementation, kernels, hardware, batch size, and context length together.

## Layer mind map

The diagram below expands the actual `NovaLM` data flow from top to bottom. `Block 1` through `Block 18` (odd blocks NOVA, even blocks Attention) provide the model depth. Inside every block, the order is **normalization → information mixer → residual add → normalization → FFN → residual add**.

```mermaid
mindmap
  root((NOVA-LM 500M))
    Input
      token ids
      BPE vocabulary 30,720
      Token Embedding
    Backbone 18 blocks
      Block 1 · NOVA
        RMSNorm
        NOVA state mixer
        Residual add
        RMSNorm
        SwiGLU FFN
        Residual add
      Block 2 · Attention
        RMSNorm
        QK-Norm causal SDPA
        RoPE
        Attention cache
        Residual add
        RMSNorm
        SwiGLU FFN
        Residual add
      Blocks 3..17 · Odd NOVA
        same NOVA block pattern
      Blocks 4..18 · Even Attention
        same Attention block pattern
    Output
      Final RMSNorm
      Tied LM Head
      Next-token logits
    Generation state
      NOVA state per block
      Attention K/V cache
      Position offset
```

### Complete layer order

| Order | Block | Main role | What it carries forward |
|---:|---|---|---|
| Input | Token Embedding | Converts token IDs into 1,472-dimensional vectors | hidden states |
| 1, 3, …, 17 | NOVABlock (9 layers) | Updates compact scattering state with 3-bounce resonance | hidden states + NOVA state |
| 2, 4, …, 18 | AttentionBlock (9 layers) | Directly reads earlier context for exact retrieval | hidden states + K/V cache |
| Output | Final RMSNorm + LM Head | Computes next-token scores at every position | vocabulary logits |

### One block, expanded

```text
x ──► RMSNorm ──► NOVA mixer or Causal Attention ──► + ──► h
│                                                        ▲
└──────────────────────── residual connection ──────────┘

h ──► RMSNorm ──► SwiGLU FFN ──► + ──► block output
│                                  ▲
└────────────── residual connection┘
```

The first mixer depends on the block type. A NOVA block updates a small matrix state for each token. An attention block creates Q/K/V, applies RoPE, and uses causal SDPA to retrieve earlier context. Both paths then pass through the same SwiGLU FFN, so every block has both a context-mixing part and a per-token transformation part.

### What happens inside a NOVA block

NOVA does not compare every token through one large attention matrix. It builds compact internal quantities instead:

1. Project the input into basis, state-control, query, decay, and gate signals.
2. Normalize a rank-2 basis so the state does not grow unstably.
3. Build rotation, decay, and transition matrices.
4. During training, compute many token states with a parallel scan.
5. During generation or token-by-token execution, update the previous state sequentially.
6. Apply `CAVITY_BOUNCES=3` internal feedback passes (3rd-order Neumann series) and project back to the 1,472-dimensional hidden state.

Parallel scan and sequential update are two execution paths for the same intended recurrence. Their numerical agreement is important because training can use the faster path while generation carries state from token to token.

### What happens inside an attention block

1. Split the hidden state into query, key, and value.
2. Normalize query and key with RMSNorm.
3. Add position information with RoPE.
4. During training and prefill, use causal SDPA so future tokens are hidden.
5. During generation prefill, combine past K/V with the input tokens' K/V to compute attention.
6. During token-by-token decoding, write only new K/V into a preallocated circular buffer; past entries are not shifted or concatenated on each step.
7. The cache keeps at most the recent `SEQ_LEN=1024` tokens. Active chat-session caches remain on the inference device.

### Final output

After all 18 blocks, the hidden state passes through a final `RMSNorm`. Training and ordinary forward calls compute outputs at every position; generation sends only the final position to `lm_head` to produce next-token logits. The input embedding and `lm_head` share weights, which helps keep the model compact, but this alone does not establish a quality or cost advantage.

Generation supports temperature and top-p sampling. Top-p currently sorts the full vocabulary logits with a PyTorch operation; a dedicated fused CUDA/Triton sampler is not included. Passing the selected token ID into the next model call may also require a per-token CPU synchronization.

## Installation

```bash
git clone https://github.com/seoan1024/NOVA-LM.git
cd NOVA-LM
pip install -r requirements.txt
```

The project targets Python 3.10+ and PyTorch 2.2+. CUDA, BF16/FP16, and SDPA kernel availability depend on the local environment.

## Quick start

### Inspect the model

```python
from nova.model import NovaLM

model = NovaLM()
print(sum(p.numel() for p in model.parameters()))
```

### Train and generate

```bash
# Default flow: pretraining followed by SFT
python nova.py

# Short pretraining experiment
python nova.py --stage pretrain --retrain --steps 100

# SFT from a pretrained checkpoint
python nova.py --stage sft --init-checkpoint nova_500m_pretrain.pt --steps 100

# Matched comparison experiment
python compare.py
```

The first data run may download datasets from Hugging Face. If a checkpoint exists, the default behavior resumes its step and optimizer state. Use `--retrain` to start over or `--init-checkpoint` to use only another checkpoint's weights as a fresh initialization.

## All CLI options

### `python nova.py`

| Option | Default | Description |
|---|---:|---|
| `--stage {pretrain,sft,auto}` | `auto` | Selects the stage. `pretrain` learns general next-token behavior, `sft` adapts to dialogue/instructions, and `auto` runs pretraining followed by SFT. |
| `--resume` | off | Resumes the selected checkpoint's step and optimizer state. |
| `--retrain` | off | Ignores cached data and automatic resume behavior. |
| `--init-checkpoint PATH` | none | Loads checkpoint weights as a fresh initialization and creates a new optimizer. |
| `--checkpoint PATH` | stage default | Explicit checkpoint path to save or load. |
| `--pretrain-steps N` | `50000` | Pretraining steps used by `auto` mode. |
| `--sft-steps N` | `20000` | SFT steps used by `auto` mode. |
| `--steps N` | `20000` | Steps for an explicit single stage. |
| `--batch-size N` | `1` | Micro-batch size. Reduce it when device memory is insufficient. |
| `--grad-accum N` | `4` | Accumulates gradients across micro-batches before one optimizer update. |
| `--hf-repo NAME` | none | Hugging Face Hub repository to upload after `auto` completes. |
| `--private` | off | Uploads a private repository when used with `--hf-repo`. |
| `--temp X` | `0.6` | Generation temperature. Higher values increase variety; lower values are more conservative. Must be non-negative. |
| `--log-file PATH` | `nova_run.log` | Saves console output to a UTF-8 text file, appending each run. |

All step, batch, and accumulation integer options must be positive. Unknown options fail immediately. Fixed training defaults live in `nova/config.py`: `BATCH_SIZE=1`, `GRAD_ACCUM_STEPS=4`, `LR=3e-4`, and `DEFAULT_STEPS=20000`.

### `python compare.py`

| Option | Default | Description |
|---|---:|---|
| `--pretrain-steps N` | `50000` | Pretraining steps for both models. |
| `--sft-steps N` | `20000` | SFT steps for both models. |
| `--batch-size N` | `1` | Shared micro-batch size. |
| `--grad-accum N` | `4` | Shared gradient-accumulation count. |
| `--eval-every N` | `250` | Validation-loss and checkpoint interval. |
| `--seed N` | `42` | Random seed used to make the comparison more reproducible. |
| `--retrain` | off | Ignores cached data and rebuilds comparison data. |
| `--log-file PATH` | `compare_run.log` | Saves console output to a UTF-8 log file, appending each run. |

The script trains NOVA-LM and a pure attention-based comparison model with matched data, steps, seed, and major training settings. For a defensible conclusion, record parameter counts, training tokens, precision, GPU, evaluation set, and checkpoint state with the results.

Training normalizes the accumulated weighted loss sum by the total weighted target-token count, so micro-batches of different lengths contribute in proportion to their token weights. The loss is copied from GPU to CPU only once per optimizer step for logging. Attention blocks use activation checkpointing; the NOVA path uses chunked associative scan (`C=64`) with per-chunk checkpointing, avoiding nested whole-block and scan checkpointing. CUDA runs use BF16/FP16 AMP and fused AdamW when available.

### Local web chat

Run the browser chat app to compare the saved SFT checkpoints interactively:

```powershell
python chat_app.py
```

Open `http://127.0.0.1:7860`. The app looks for `compare_nova_sft.pt`, `compare_baseline_sft.pt`, and `nova_500m_bpe.json` in the project root. It supports model switching, new-chat reset, temperature and output-length controls, per-answer generation time/tokens/s/VRAM, and a cumulative per-model table for the current chat. VRAM is measured on CUDA and shown as N/A on CPU. Each model keeps a separate conversation context; active NOVA KV caches stay on the inference device. A new chat clears the conversation and accumulated metrics.

### `python deploy/export_hf.py`

| Option | Default | Description |
|---|---:|---|
| `--checkpoint PATH` | default SFT checkpoint | Trained checkpoint to export. |
| `--output PATH` | `dist/nova-500m` | Local output directory for Hugging Face files. |
| `--repo NAME` | none | Uploads to the named Hugging Face Hub repository. |
| `--private` | off | Makes the `--repo` upload private. |

## Data and checkpoints

Pretraining uses `eliceai/korean-webtext-edu`. SFT uses the Korean dialogue and instruction datasets specified in the code. Loading can vary with remote dataset schemas and availability.

### Tokenizer time and caching

The first run proceeds through data collection, BPE tokenizer creation, and full training-data encoding. If every raw document is passed into vocabulary training, tokenizer creation can take longer than a short model run. The current implementation therefore trains the BPE vocabulary on at most 50,000 representative texts and at most 4,096 characters per text. This bounds startup time while retaining enough text for a 30k vocabulary. Logs show `[BPE 완료]` and `[토크나이저 시간]` when the tokenizer is created.

Once created, `nova_500m_bpe.json` is reused by every stage. Reusing the pretraining tokenizer during SFT is required so embedding and output-head token IDs remain compatible. The full dataset is still encoded separately for training; limiting tokenizer training does not limit the training corpus.

After tokenizer creation, training-data encoding runs with up to eight workers and reports progress and throughput every 10,000 examples. This reduces the sequential encoding bottleneck without discarding the training corpus. The result is cached, so later runs for the same stage skip encoding.

Data and tokenized results are kept in memory and project-local cache files. This is not yet a streaming or memory-mapped pipeline for large corpora. Datasets, tokenizer files, and trained checkpoints are not included in the repository.

A checkpoint may contain weights, stage, step, and optimizer state. `--resume` continues the training state; `--init-checkpoint` uses only the weights to initialize a new experiment.

## Hugging Face export

```bash
python deploy/export_hf.py --checkpoint nova_500m_sft.pt --output ./nova-hf
```

Export requires a trained checkpoint and `nova_500m_bpe.json`. The result is loaded through `AutoModelForCausalLM` with a custom modeling module. Environments that allow custom remote code should review their execution policy before using `trust_remote_code=True`.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "./nova-hf",
    trust_remote_code=True,
)
```

`deploy/ollama` currently contains an instructional manifest. Because the NOVA custom layer is not a standard llama.cpp architecture, renaming a checkpoint to `.gguf` does not make it directly usable in Ollama. Direct support would require conversion to a supported architecture or a llama.cpp implementation of the custom layer.

## Verification and limitations

```bash
python -m pytest -q
```

The current tests check:

- numerical agreement between NOVA parallel-scan and sequential-update paths
- agreement between full-sequence and token-by-token execution
- finite loss and gradients
- batching and checkpoint loading
- Hugging Face `AutoModelForCausalLM` loading, padding, and generation

If the Hugging Face dynamic-module cache is not writable, use a project-local cache:

```powershell
$env:HF_HOME = "$PWD\.hf-cache"
python -m pytest -q
```

Validation loss uses a bounded deterministic sample, not the complete validation set. Passing tests does not prove model quality or a training advantage.

To make a comparison defensible, fix and report the following:

| Area | Values to report |
|---|---|
| Quality | Fixed Korean evaluation set, loss, perplexity, and human-evaluation rubric |
| Speed | Prefill tokens/s, decode tokens/s, batch size, and precision |
| Memory | Peak VRAM/RAM, context length, and cache state |
| Cost | GPU model and hours, power or cloud rate, and matched-quality criterion |
| Reproducibility | Commit, seed, data version, tokenizer, steps, and hyperparameters |

“Deeper expressive power” cannot be established by perplexity alone; it needs varied fixed benchmarks, error analysis, and human evaluation. “Lower cost” cannot be established by parameter count alone; it needs actual time and cost at matched quality, hardware, and output volume.

## Project structure

```text
NOVA-LM/
├── nova/
│   ├── layers.py          # NOVA, attention, block, and language-model code
│   ├── data_pipeline.py   # datasets, tokenizer, encoding, and batching
│   ├── inference.py       # generation, chat, and state/cache management
│   ├── trainer.py         # training, validation, and CLI
│   ├── model.py           # public model import API
│   ├── data.py            # public data import API
│   ├── generation.py      # public generation import API
│   ├── training.py        # public training entry point
│   └── config.py          # model and training defaults
├── deploy/                # Hugging Face adapter and export code
├── tests/                 # numerical and integration tests
├── compare.py             # matched comparison experiment
└── nova.py                # CLI entry point
```

## Project structure and license

The next research steps are to compare matched Korean benchmarks, measure prefill/decode throughput and peak VRAM on the same GPU, compare actual time and cost at matched quality, test beyond 1,024 tokens, and publish the seed, data version, commit, precision, and hardware with every result.

The code is released under the MIT License. Check the original dataset repositories for their individual licenses and usage conditions.
