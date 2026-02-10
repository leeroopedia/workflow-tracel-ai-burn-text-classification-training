# Burn Text Classification Training

> Train a transformer-based text classifier on labeled datasets using the [Burn](https://github.com/tracel-ai/burn) deep learning framework in Rust.

## Overview

### What is this?

A complete pipeline for training and running a text classification model written entirely in Rust. It uses a transformer encoder architecture with token and positional embeddings to read text and predict which category it belongs to (e.g., "Sports", "Technology", "World", "Business").

### Why use this?

Building text classifiers typically requires Python and heavyweight frameworks. This project provides a native Rust alternative using Burn, giving you:

- **Type-safe model definitions** with compile-time checks on tensor shapes and module composition.
- **Multi-backend support** — train on CPU (NdArray), GPU via WebGPU, CUDA, Vulkan, Metal, or LibTorch without changing model code.
- **Built-in training infrastructure** — metrics (accuracy, loss, learning rate), checkpointing, TUI progress display, and optional distributed data-parallel (DDP) training.
- **Reproducible experiments** — all hyperparameters are captured in a serializable config struct.

### When to use this?

Use this workflow when you have labeled text data and need to train a multi-class text classifier. It is a good fit for:

**Example use cases:**
- News article categorization (World / Sports / Business / Technology)
- Topic classification across many categories (DB Pedia's 14 classes)
- Sentiment analysis on product reviews or social media
- Intent detection for chatbot routing

---

## Quick Start

### Prerequisites

- **Rust** 1.75+ (install via [rustup](https://rustup.rs/))
- **Internet access** for first-time tokenizer and dataset downloads (HuggingFace)
- **GPU** (optional) — CUDA, Vulkan, Metal, or WebGPU-capable hardware for accelerated training

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tracel-ai-burn-text-classification-training.git
cd workflow-tracel-ai-burn-text-classification-training
```

### Train (CPU)

```bash
cargo run --example train-ag-news --release --features ndarray
```

### Train (GPU — pick one)

```bash
# WebGPU
cargo run --example train-ag-news --release --features wgpu

# CUDA
cargo run --example train-ag-news --release --features cuda

# Vulkan
cargo run --example train-ag-news --release --features vulkan

# Metal (macOS)
cargo run --example train-ag-news --release --features metal
```

### Inference

After training completes, run inference on sample texts:

```bash
cargo run --example infer-ag-news --release --features ndarray
```

---

## Project Structure

```
workflow-tracel-ai-burn-text-classification-training/
├── README.md
├── Cargo.toml                       # Dependencies and feature flags
├── .gitignore
├── config/
│   └── default.json                 # Reference hyperparameters
├── src/
│   ├── lib.rs                       # Crate root, public API
│   ├── data/
│   │   ├── mod.rs                   # Data module re-exports
│   │   ├── tokenizer.rs             # Tokenizer trait + BertCasedTokenizer
│   │   ├── dataset.rs               # AG News & DB Pedia dataset loaders
│   │   └── batcher.rs               # Batching with tokenization & padding
│   ├── model.rs                     # Transformer text classification model
│   ├── training.rs                  # Training loop with metrics & checkpointing
│   └── inference.rs                 # Load model and classify new text
└── examples/
    ├── train_ag_news.rs             # Training entry point (AG News)
    └── infer_ag_news.rs             # Inference entry point (AG News)
```

**Why this structure?** This follows standard Rust ML project conventions. The library crate (`src/`) separates concerns — data handling, model architecture, training orchestration, and inference — into distinct modules. Entry points live in `examples/` so users can run them directly with `cargo run --example`. The `config/` directory provides reference hyperparameters for reproducibility.

---

## Configuration

Training hyperparameters are defined in `ExperimentConfig` (see `src/training.rs`) and can be viewed in `config/default.json` for reference.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `transformer.d_model` | Model embedding dimension | `256` |
| `transformer.d_ff` | Feedforward hidden dimension | `1024` |
| `transformer.n_heads` | Number of attention heads | `8` |
| `transformer.n_layers` | Number of transformer layers | `4` |
| `transformer.norm_first` | Pre-normalization (recommended) | `true` |
| `optimizer.weight_decay` | L2 regularization penalty | `5e-5` |
| `seq_length` | Maximum token sequence length | `256` |
| `batch_size` | Samples per training batch | `8` |
| `num_epochs` | Number of training epochs | `5` |

The Noam learning rate scheduler is configured internally with:
- Peak learning rate: `1e-2`
- Warmup steps: `1000`
- Model size: tied to `d_model`

---

## Detailed Usage

### Step-by-Step Guide

1. **Prepare Tokenizer and Dataset** — The pipeline automatically downloads the `bert-base-cased` tokenizer from HuggingFace and loads the AG News dataset as a cached SQLite database. Text is tokenized, padded to `seq_length`, and attention masks are generated.

2. **Define Transformer Model** — The model combines token embeddings and positional embeddings (averaged), feeds them through a multi-layer transformer encoder, and projects the first token's output through a linear classification head.

3. **Configure Training** — Hyperparameters are set in the `ExperimentConfig` struct in the training entry point. The Noam learning rate scheduler provides warmup followed by inverse-square-root decay.

4. **Train** — `SupervisedTraining` handles the training loop with accuracy, loss, learning rate, and iteration speed metrics. Model checkpoints are saved after each epoch using `CompactRecorder`.

5. **Inference** — Load the saved config and model weights, tokenize new text, and get predicted class labels with softmax probabilities.

### Supported Datasets

| Dataset | Classes | Train Size | Test Size | Feature |
|---------|---------|------------|-----------|---------|
| AG News | 4 (World, Sports, Business, Technology) | ~120k | ~7.6k | Built-in |
| DB Pedia | 14 (Company, Artist, Athlete, ...) | ~560k | ~70k | Built-in |

### Training Output

Training artifacts are saved to `/tmp/text-classification-ag-news/` (configurable):
- `config.json` — Serialized experiment configuration
- `model.mpk` — Trained model weights (CompactRecorder format)
- Checkpoints from each epoch

### Adding a Custom Dataset

Implement the `TextClassificationDataset` trait:

```rust
use burn_text_classification::data::{TextClassificationDataset, TextClassificationItem};
use burn::data::dataset::Dataset;

struct MyDataset { /* ... */ }

impl Dataset<TextClassificationItem> for MyDataset {
    fn get(&self, index: usize) -> Option<TextClassificationItem> { /* ... */ }
    fn len(&self) -> usize { /* ... */ }
}

impl TextClassificationDataset for MyDataset {
    fn num_classes() -> usize { 3 }
    fn class_name(label: usize) -> String {
        match label {
            0 => "Positive".into(),
            1 => "Negative".into(),
            2 => "Neutral".into(),
            _ => panic!("invalid label"),
        }
    }
}
```

---

## Backend Feature Flags

| Feature | Backend | Hardware |
|---------|---------|----------|
| `ndarray` (default) | NdArray | CPU |
| `ndarray-blas-openblas` | NdArray + OpenBLAS | CPU (optimized) |
| `tch-cpu` | LibTorch | CPU |
| `tch-gpu` | LibTorch | CUDA / MPS |
| `wgpu` | WebGPU | Any GPU |
| `cuda` | CUDA | NVIDIA GPU |
| `vulkan` | Vulkan | Cross-platform GPU |
| `metal` | Metal | Apple GPU |

---

## References

- [Burn Framework](https://github.com/tracel-ai/burn) — The deep learning framework this project is built on
- [Burn Book](https://burn.dev/book/) — Official Burn documentation and tutorials
- [AG News Dataset](https://huggingface.co/datasets/ag_news) — News classification benchmark
- [DB Pedia Dataset](https://huggingface.co/datasets/dbpedia_14) — Topic classification benchmark

---

## License

This project is dual-licensed under [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), at your option.
