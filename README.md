# GPT from Scratch
## Introduction

A decoder-only Transformer language model is implemented and trained from scratch using PyTorch, which includes training a BPE tokenizer, constructing token and positional embeddings, calculating attention scores, updating token representations through attention, feed-forward networks and residual connections, and optimizing model parameters through backpropagation.

Besides implementing the Transformer architecture itself, I am also interested in investigating how the number of attention heads affects model performance under a fixed parameter budget, as well as the variability in performance introduced by different random seeds.

The complete implementation is available in [gpt-from-scratch.ipynb](gpt-from-scratch.ipynb).

## Architecture

- **Tokenizer:** A byte-level Byte Pair Encoding (BPE) tokenizer trained on the training corpus, with a vocabulary size of 1,024.
- **Embedding:** Learnable token embeddings and absolute positional embeddings, with an embedding dimension of 128.
- **Context length:** 64 tokens.
- **Transformer blocks:** 4 stacked decoder-only Transformer blocks.
- **Multi-head self-attention:** Causal scaled dot-product attention with configurable head counts of 1, 2, 4, 8, and 16.
- **Feed-forward network:** Two linear layers with an intermediate dimension of 512 and a GELU activation function.
- **Residual connections:** Applied to both the self-attention and feed-forward sublayers.
- **Normalization:** Pre-layer normalization within each Transformer block, followed by a final layer normalization.
- **Dropout:** 0.1.
- **Language modeling head:** A linear projection from the 128-dimensional internal representations to the vocabulary space of 1,024 tokens.
- **Total trainable parameters:** 1,063,168.

**Note:** The architecture is relatively conventional, following the basic Transformer architecture introduced in *Attention Is All You Need* and largely mirroring that of GPT-2.

For instance, instead of using Rotary Position Embedding (RoPE), a mechanism that incorporates positional information into attention through position-dependent rotations of query and key vectors, I adopted the traditional approach of constructing token embeddings and positional embeddings separately and adding them together through PyTorch's broadcasting mechanism.

I also adopted pre-layer normalization, following the GPT-2 architecture, where normalization is applied before each attention and feed-forward sublayer.

The image below illustrates the architecture of the Transformer I built (decoder only):

![Transformer Architecture](transformer_architecture.png)

## Dataset

The training corpus consists of transcripts from nine of Andrej Karpathy's lectures, covering topics including neural networks, backpropagation, language modeling, Transformer architectures, and tokenization.

Rather than splitting the concatenated corpus directly, I split each individual lecture into training, validation, and test sets with an 80/10/10 ratio, respectively, to ensure that each lecture is represented in all three subsets.

The BPE tokenizer is trained exclusively on the training set.

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Vocabulary size | 1,024 |
| Embedding dimension | 128 |
| Number of Transformer blocks | 4 |
| Context length | 64 |
| Feed-forward hidden dimension | 512 |
| Batch size | 16 |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Loss function | Cross-entropy |
| Dropout | 0.1 |
| Training steps per experiment | 10,000 |
| Evaluation interval | 500 steps |
| Batches per evaluation | 50 |
| Random seeds | 42, 1337, 2026 |
| Attention head counts | 1, 2, 4, 8, 16 |

### Experimental Design

To investigate the effect of attention head count on model performance, I kept the overall embedding dimension and the total number of trainable parameters fixed while varying the number of attention heads.

Consequently, increasing the number of heads reduces the dimensionality of each individual attention head.

| Number of heads | Dimension per head | Total parameters |
|---:|---:|---:|
| 1 | 128 | 1,063,168 |
| 2 | 64 | 1,063,168 |
| 4 | 32 | 1,063,168 |
| 8 | 16 | 1,063,168 |
| 16 | 8 | 1,063,168 |

Each configuration is trained independently using three different random seeds, resulting in a total of 15 experiments and 150,000 optimization steps.

The same evaluation batches are used across experiments to reduce variability introduced by evaluation sampling.

## Results

The complete experimental data is available in:

- [Individual experimental results (CSV)](all_results.csv)
- [Training and validation history (CSV)](all_history.csv)

### Individual Experimental Results

| n_head | seed | parameters | final_train_loss | final_val_loss | final_val_ppl | best_val_loss | elapsed_seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 1063168 | 2.452382 | 3.233439 | 25.366737 | 3.228260 | 110.892983 |
| 1 | 1337 | 1063168 | 2.454993 | 3.242581 | 25.599710 | 3.234710 | 110.605313 |
| 1 | 2026 | 1063168 | 2.454268 | 3.216449 | 24.939408 | 3.210104 | 110.983322 |
| 2 | 42 | 1063168 | 2.444196 | 3.225191 | 25.158376 | 3.221227 | 150.851594 |
| 2 | 1337 | 1063168 | 2.417841 | 3.251042 | 25.817236 | 3.238801 | 150.215469 |
| 2 | 2026 | 1063168 | 2.435157 | 3.215538 | 24.916684 | 3.204891 | 150.229723 |
| 4 | 42 | 1063168 | 2.450658 | 3.238646 | 25.499165 | 3.235987 | 234.468049 |
| 4 | 1337 | 1063168 | 2.396004 | 3.251248 | 25.822545 | 3.234466 | 234.201021 |
| 4 | 2026 | 1063168 | 2.422189 | 3.233387 | 25.365425 | 3.220987 | 234.297990 |
| 8 | 42 | 1063168 | 2.442303 | 3.256763 | 25.965348 | 3.256763 | 401.552006 |
| 8 | 1337 | 1063168 | 2.450031 | 3.264220 | 26.159687 | 3.251868 | 403.435125 |
| 8 | 2026 | 1063168 | 2.450681 | 3.257500 | 25.984501 | 3.247362 | 409.351632 |
| 16 | 42 | 1063168 | 2.484434 | 3.286740 | 26.755487 | 3.284973 | 759.731809 |
| 16 | 1337 | 1063168 | 2.492053 | 3.291244 | 26.876282 | 3.282032 | 759.101959 |
| 16 | 2026 | 1063168 | 2.482302 | 3.294060 | 26.952058 | 3.289757 | 760.713568 |

### Explanation of Metrics

| Metric | Description |
|---|---|
| `n_head` | The number of attention heads in each Transformer block. |
| `seed` | The random seed used for model initialization, training data sampling, and other stochastic operations during training. |
| `parameters` | The total number of trainable model parameters. This is kept constant across all experiments. |
| `final_train_loss` | The average cross-entropy loss estimated on training batches at the end of training. |
| `final_val_loss` | The average cross-entropy loss estimated on validation batches at the end of training. |
| `final_val_ppl` | The final validation perplexity, calculated by taking the exponential of the validation loss. A lower perplexity indicates better next-token prediction performance. |
| `best_val_loss` | The lowest validation loss recorded at any evaluation point throughout training. |
| `elapsed_seconds` | The total elapsed time for the training and periodic evaluation process, measured in seconds. |

### Convergence

![Validation Loss across Training Steps](val_loss.png)

I found that, under this particular model configuration and fixed parameter budget, increasing the number of attention heads beyond two actually undermined model performance. The single-head and two-head models achieved almost identical average validation perplexities, while models with four, eight, and sixteen heads performed progressively worse.

One possible explanation is that, although having multiple attention heads allows the model to attend to information through different representation subspaces, increasing the number of heads under a fixed embedding dimension also reduces the dimensionality of each individual head, potentially limiting its expressive capacity.

The variability introduced by different random seeds is also worth noticing. In particular, the differences between some attention head configurations are relatively small compared with the variation observed across random seeds.

Another observation is that increasing the number of attention heads substantially increases training time in my implementation. This may partly result from calculating each attention head separately rather than using a fully optimized, vectorized implementation of multi-head attention.

## Future Work

- Explore how to minimize the variability in model performance introduced by random parameter initialization and other stochastic processes during training(such as dropout).
- Explore the relationship between embedding dimension and the number of attention heads, particularly how the dimensionality of individual attention heads and their internal representation spaces may influence model performance.
- Adopt more modern Transformer architectural components, such as RoPE, RMSNorm, and SwiGLU, and investigate the advantages and potential downsides of adopting them.
- Investigate whether the observed relationship between attention head count and model performance persists across different datasets, context lengths, and model sizes.
- Optimize the implementation to make more efficient use of GPU parallelism. The current implementation relies on Python loops to compute attention heads individually, which may partly explain the substantially longer training times observed with higher head counts.

## Acknowledgments

The core architecture of this project is based on the original Transformer paper, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), by Vaswani et al., as well as the decoder-only architecture adopted by GPT-2.

Much of the implementation and my understanding of the Transformer architecture were inspired by Andrej Karpathy's [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) series, particularly his tutorials on building GPT from scratch and understanding tokenization. His tutorials finally provided me with a glimpse of how modern LLMs actually work beneath the surface.

Credit also goes to the contributors of the [whisperzh repository](https://github.com/ckaraneen/whisperzh), from which the lecture transcripts used in this project were obtained.
