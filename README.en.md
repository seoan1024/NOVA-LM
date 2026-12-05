<h1 align="center">NOVA-LM</h1>

<p align="center"><img src="assets/banner.svg" alt="NOVA-LM" width="900"></p>

<p align="center">
  <a href="https://github.com/seoan1024/NOVA-LM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/pytorch-2.2%2B-EE4C2C.svg" alt="PyTorch 2.2 or newer">
  <img src="https://img.shields.io/badge/status-research%20prototype-7c3aed.svg" alt="Research prototype">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/parameters-~50M-0f766e.svg" alt="About 50 million parameters">
  <img src="https://img.shields.io/badge/layers-8-0f766e.svg" alt="8 layers">
  <img src="https://img.shields.io/badge/context-512%20tokens-0f766e.svg" alt="512 token context">
  <img src="https://img.shields.io/badge/architecture-4%20NOVA%20%2B%204%20attention-0f766e.svg" alt="4 NOVA and 4 attention layers">
  <a href="#verification-scope"><img src="https://img.shields.io/badge/tests-available-2563eb.svg" alt="Tests available"></a>
  <a href="#hugging-face-export"><img src="https://img.shields.io/badge/hugging%20face-export-2563eb.svg" alt="Hugging Face export"></a>
</p>

<p align="center">A small Korean causal language-model research project implemented in PyTorch</p>
<p align="center"><sub>state layers · causal attention · generation · checkpointing</sub></p>

NOVA-LM is a roughly 50M-parameter PyTorch project for studying Korean text generation and conversational language-model architectures. It alternates NOVA state layers with causal-attention layers, combining a path that compresses and updates context into state with a path that directly references previous tokens.

The goal is to explore a balance between expressive representations, stable training, and efficient inference in a small model. Memory use and real execution cost matter alongside quality. The repository does not yet contain enough quality, speed, or cost benchmarking to support a claim that NOVA-LM is better than another model. It is a research prototype for testing that hypothesis, not a model with superiority already established.

> **Honest scope:** the current code and tests verify implementation behavior and selected numerical agreements. Korean quality, expressive power, long-context quality, real-time performance, memory savings, and cost advantages require separate experiments.

## Contents

- [What this project studies](#what-this-project-studies)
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
3. **Alternation:** places four layers of each kind in one model so their roles can be studied together.
4. **Stateful generation:** carries NOVA state and attention cache into the next decoding step.

“Deeper expressive power” is a research target, not a measured fact in this repository. To make that claim, matched parameter counts, data, and training budgets would need to be evaluated on fixed Korean benchmarks with loss/perplexity and human evaluation. “Lower cost” also cannot be inferred from parameter count alone; it requires measuring training time, GPU time, peak VRAM, and cost per generated token at matched quality.

## Core concepts

| Concept | Plain-language meaning |
|---|---|
| Token | A small unit processed by the model; it may be a whole word or part of a word. |
| Vocabulary | The set of tokens available to the tokenizer. The default size is 12,288. |
| Causal LM | A model that predicts the next token using only earlier tokens. |
| Hidden dimension | The size of the vector used to represent each token. The default is 640. |
| Layer | One transformation block applied to token representations. The default is 8. |
| FFN | A feed-forward network that enriches each token representation. Its inner size is 2,048. |
| Attention head | A parallel view used to retrieve different relationships in context. The default is 20. |
| Context length | The maximum number of tokens processed at once. The default is 512. |
| State | Information accumulated by a NOVA layer and passed to later tokens. |
| Attention cache | Stored key/value tensors that avoid recomputing processed context during generation. It grows with context length. |
| Checkpoint | A file containing model weights and possibly training progress for resuming or deployment. |
| SFT | Supervised fine-tuning: adapting a pretrained model to dialogue and instruction examples. |
| Perplexity | A measure of next-token uncertainty. Lower is generally better under the same evaluation setup, but it does not represent all conversational quality. |

## Architecture and defaults

<p align="center"><img src="assets/architecture.svg" alt="NOVA-LM hybrid architecture" width="900"></p>
<p align="center"><img src="assets/workflow.svg" alt="NOVA-LM project workflow" width="900"></p>

NOVA-LM uses eight blocks in a 1:1 hybrid configuration. With `ATTN_EVERY=2`, NOVA and attention blocks alternate. NOVA provides both parallel-scan and sequential-update implementations; tests check that they agree numerically. Attention uses PyTorch SDPA and RoPE.

| Setting | Default | Meaning |
|---|---:|---|
| Parameters | About 50.27M | The number of trainable weights. |
| `VOCAB_SIZE` | 12,288 | Number of BPE token types. |
| `D_MODEL` | 640 | Size of each token representation. |
| `N_LAYERS` | 8 | Four NOVA layers plus four attention layers. |
| `ATTN_HEADS` | 20 | Number of attention heads; 32 dimensions per head. |
| `SCATTER_DIM` | 256 | Internal NOVA state representation size. |
| `SCATTER_HEADS` | 16 | Number of NOVA state heads. |
| `ATTN_EVERY` | 2 | Controls how frequently attention blocks are placed. |
| `FFN_HIDDEN` | 2,048 | Inner dimension of the feed-forward network. |
| `CAVITY_BOUNCES` | 3 | Current number of internal NOVA update passes. |
| `SEQ_LEN` | 512 | Default maximum input length. |
| `TOKENIZER_MAX_TEXTS` | 50,000 | Maximum representative texts used to build the BPE vocabulary. |
| `TOKENIZER_MAX_CHARS` | 4,096 | Maximum characters read from one representative text. |

NOVA layers do not make the entire model constant-memory. NOVA state is compact, but attention cache still grows with context length. Real efficiency depends on implementation, kernels, hardware, batch size, and context length together.

## Layer mind map

The diagram below expands the actual `NovaLM` data flow from top to bottom. `Block 1` through `Block 8` provide the model depth. Inside every block, the order is **normalization → information mixer → residual add → normalization → FFN → residual add**.

```mermaid
mindmap
  root((NOVA-LM))
    Input
      token ids
      BPE vocabulary 12,288
      Token Embedding
    Backbone 8 blocks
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
      Block 3 · NOVA
        same block pattern
      Block 4 · Attention
        same block pattern
      Block 5 · NOVA
        same block pattern
      Block 6 · Attention
        same block pattern
      Block 7 · NOVA
        same block pattern
      Block 8 · Attention
        same block pattern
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
| Input | Token Embedding | Converts token IDs into 640-dimensional vectors | hidden states |
| 1 | NOVABlock | Creates and updates compact state | hidden states + NOVA state |
| 2 | AttentionBlock | Directly reads earlier context | hidden states + K/V cache |
| 3 | NOVABlock | Re-mixes the representation through state | hidden states + NOVA state |
| 4 | AttentionBlock | Adds direct context relationships again | hidden states + K/V cache |
| 5 | NOVABlock | Compresses and transforms the middle representation | hidden states + NOVA state |
| 6 | AttentionBlock | Selectively references useful past tokens | hidden states + K/V cache |
| 7 | NOVABlock | Accumulates the deeper representation into state | hidden states + NOVA state |
| 8 | AttentionBlock | Final context refinement and direct lookup | hidden states + K/V cache |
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
6. Apply `CAVITY_BOUNCES=3` internal feedback passes and project back to the 640-dimensional hidden state.

Parallel scan and sequential update are two execution paths for the same intended recurrence. Their numerical agreement is important because training can use the faster path while generation carries state from token to token.

### What happens inside an attention block

1. Split the hidden state into query, key, and value.
2. Normalize query and key with RMSNorm.
3. Add position information with RoPE.
4. During training and prefill, use causal SDPA so future tokens are hidden.
5. During generation, retrieve past K/V from the cache and append the new token.
6. The current attention cache is maintained within the default `SEQ_LEN=512` context.

### Final output

After all eight blocks, the hidden state passes through a final `RMSNorm`. The `lm_head` converts it into scores for all 12,288 vocabulary tokens, and generation selects the next token from those logits. The input embedding and `lm_head` share weights, which helps keep the model compact, but this alone does not establish a quality or cost advantage.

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
python nova.py --stage sft --init-checkpoint nova_50m_pretrain.pt --steps 100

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
| `--batch-size N` | `4` | Micro-batch size. Reduce it when device memory is insufficient. |
| `--grad-accum N` | `1` | Accumulates gradients across micro-batches before one optimizer update. |
| `--hf-repo NAME` | none | Hugging Face Hub repository to upload after `auto` completes. |
| `--private` | off | Uploads a private repository when used with `--hf-repo`. |
| `--temp X` | `0.6` | Generation temperature. Higher values increase variety; lower values are more conservative. Must be non-negative. |

All step, batch, and accumulation integer options must be positive. Unknown options fail immediately. Fixed training defaults live in `nova/config.py`: `BATCH_SIZE=4`, `GRAD_ACCUM_STEPS=1`, `LR=3e-4`, and `DEFAULT_STEPS=20000`.

### `python compare.py`

| Option | Default | Description |
|---|---:|---|
| `--pretrain-steps N` | `50000` | Pretraining steps for both models. |
| `--sft-steps N` | `20000` | SFT steps for both models. |
| `--batch-size N` | `4` | Shared micro-batch size. |
| `--grad-accum N` | `1` | Shared gradient-accumulation count. |
| `--eval-every N` | `250` | Validation-loss and checkpoint interval. |
| `--seed N` | `42` | Random seed used to make the comparison more reproducible. |
| `--retrain` | off | Ignores cached data and rebuilds comparison data. |

The script trains NOVA-LM and a pure attention-based comparison model with matched data, steps, seed, and major training settings. For a defensible conclusion, record parameter counts, training tokens, precision, GPU, evaluation set, and checkpoint state with the results.

### `python deploy/export_hf.py`

| Option | Default | Description |
|---|---:|---|
| `--checkpoint PATH` | default SFT checkpoint | Trained checkpoint to export. |
| `--output PATH` | `dist/nova-50m` | Local output directory for Hugging Face files. |
| `--repo NAME` | none | Uploads to the named Hugging Face Hub repository. |
| `--private` | off | Makes the `--repo` upload private. |

## Data and checkpoints

Pretraining uses `eliceai/korean-webtext-edu`. SFT uses the Korean dialogue and instruction datasets specified in the code. Loading can vary with remote dataset schemas and availability.

### Tokenizer time and caching

The first run proceeds through data collection, BPE tokenizer creation, and full training-data encoding. If every raw document is passed into vocabulary training, tokenizer creation can take longer than a short model run. The current implementation therefore trains the BPE vocabulary on at most 50,000 representative texts and at most 4,096 characters per text. This bounds startup time while retaining enough text for a 12k vocabulary. Logs show `[BPE 완료]` and `[토크나이저 시간]` when the tokenizer is created.

Once created, `nova_50m_bpe.json` is reused by every stage. Reusing the pretraining tokenizer during SFT is required so embedding and output-head token IDs remain compatible. The full dataset is still encoded separately for training; limiting tokenizer training does not limit the training corpus.

After tokenizer creation, training-data encoding runs with up to eight workers and reports progress and throughput every 10,000 examples. This reduces the sequential encoding bottleneck without discarding the training corpus. The result is cached, so later runs for the same stage skip encoding.

Data and tokenized results are kept in memory and project-local cache files. This is not yet a streaming or memory-mapped pipeline for large corpora. Datasets, tokenizer files, and trained checkpoints are not included in the repository.

A checkpoint may contain weights, stage, step, and optimizer state. `--resume` continues the training state; `--init-checkpoint` uses only the weights to initialize a new experiment.

## Hugging Face export

```bash
python deploy/export_hf.py --checkpoint nova_50m_sft.pt --output ./nova-hf
```

Export requires a trained checkpoint and `nova_50m_bpe.json`. The result is loaded through `AutoModelForCausalLM` with a custom modeling module. Environments that allow custom remote code should review their execution policy before using `trust_remote_code=True`.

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

The next research steps are to compare matched Korean benchmarks, measure prefill/decode throughput and peak VRAM on the same GPU, compare actual time and cost at matched quality, test beyond 512 tokens, and publish the seed, data version, commit, precision, and hardware with every result.

The code is released under the MIT License. Check the original dataset repositories for their individual licenses and usage conditions.
