# Character-Level Language Models from Scratch

An educational deep learning project that explores the foundations of language modeling through progressively more expressive character-level models in PyTorch.

Inspired by Andrej Karpathy's [Makemore](https://github.com/karpathy/makemore) series, this project focuses on understanding the mathematical foundations of neural networks, implementing the core operations manually, and progressively introducing PyTorch abstractions for training and evaluation.

The task is to learn a probability distribution over the next character in a name and, ultimately, generate new names through autoregressive sampling.

## Project overview

| Notebook | Model | Main concepts |
| --- | --- | --- |
| [Bigram.ipynb](Bigram.ipynb) | Statistical and neural Bigram | Transition probabilities, Laplace smoothing, one-hot encoding, softmax, negative log-likelihood, gradient descent |
| MLP notebook | Character-level Multi-Layer Perceptron | Learnable embeddings, context windows, nonlinear transformations, mini-batch SGD, dataset splitting, validation and monitoring |

## Dataset

The project uses the `names.txt` dataset from Makemore, containing 32,033 names. The vocabulary consists of 26 lowercase letters and a special character (`.`) marking sequence boundaries.

- Vocabulary size: 27
- Number of character-target examples in the full dataset: 228,146
- Tokenization: character-to-index and index-to-character dictionaries (`stoi` and `itos`)
- Task: next-character prediction

For the name `emma`, the two models construct different contexts:

| Bigram input | Target | MLP input | Target |
| --- | --- | --- | --- |
| `.` | `e` | `...` | `e` |
| `e` | `m` | `..e` | `m` |
| `m` | `m` | `.em` | `m` |
| `m` | `a` | `emm` | `a` |
| `a` | `.` | `mma` | `.` |

## 1. Bigram language model

### Statistical approach

The statistical model builds a 27 × 27 frequency matrix by counting transitions between consecutive characters. Add-one (Laplace) smoothing is applied before row-wise normalization:

$$
P(j\mid i)=\frac{N_{ij}+1}{\sum_{k=1}^{V}N_{ik}+V}
$$

Here, $N_{ij}$ is the number of observed transitions from character $i$ to character $j$, and $V$ is the vocabulary size.

The resulting probability matrix is used to calculate the negative log-likelihood and generate names through multinomial sampling.

### Neural approach

The same next-character prediction task is implemented using a single trainable weight matrix, without hidden layers or biases.

| Component | Shape |
| --- | --- |
| One-hot encoded input | (N, 27) |
| Weight matrix | (27, 27) |
| Logits | (N, 27) |
| Probabilities | (N, 27) |
| Trainable parameters | **729** |

The forward pass and loss are implemented explicitly:

$$Z=XW^T$$

$$P=\operatorname{softmax}(Z)$$

$$\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\log P_{i,y_i}$$

PyTorch Autograd computes gradients, while parameter updates are performed manually using full-batch gradient descent. The training loss is recorded and plotted against the statistical baseline with Matplotlib.

## 2. Multi-Layer Perceptron (MLP)

The Bigram model only considers one preceding character. The MLP extends the context window to three characters, enabling the model to learn nonlinear relationships between characters in different positions.

### Architecture

A shared embedding table maps each character to a trainable two-dimensional vector. The three embeddings are concatenated before being passed to the hidden layer.

```mermaid
flowchart TD
    A[Character indices: B x 3] --> B[Embedding: B x 3 x 2]
    B --> C[Flatten: B x 6]
    C --> D[Linear: B x 100]
    D --> E[Tanh activation]
    E --> F[Linear: B x 27]
    F --> G[Cross-entropy loss]
```

| Layer | Output shape | Trainable parameters |
| --- | --- | ---: |
| Input | (B, 3) | 0 |
| Embedding | (B, 3, 2) | 54 |
| Flatten | (B, 6) | 0 |
| Linear | (B, 100) | 700 |
| Tanh | (B, 100) | 0 |
| Linear | (B, 27) | 2,727 |
| **Total** | | **3,481** |

`B` denotes the mini-batch size. The embedding table is learned jointly with the weights and biases of the network through backpropagation.

### Manual implementation

The MLP is first implemented using raw PyTorch tensors, explicit matrix operations, manual parameter initialization and gradient descent:

```python
emb = C[X]
emb_flat = emb.view(-1, 6)
h1 = emb_flat @ W1.T + b1
h1_act = torch.tanh(h1)
logits = h1_act @ W2.T + b2
loss = F.cross_entropy(logits, y_train)
```

All trainable parameters are updated manually using gradients computed by Autograd.

### PyTorch implementation

The same architecture is then reproduced using reusable PyTorch modules:

```python
model = nn.Sequential(
    nn.Embedding(27, 2),
    nn.Flatten(start_dim=1),
    nn.Linear(6, 100),
    nn.Tanh(),
    nn.Linear(100, 27)
)
```

`nn.CrossEntropyLoss` receives raw logits and integer target indices. The SGD optimizer handles parameter updates automatically.

## Training and evaluation pipeline

The modular MLP introduces mini-batch training, separate validation data and loss monitoring.

| Setting | Current configuration |
| --- | --- |
| Training / validation / test split | 80% / 10% / 10% |
| Dataset split seed | 42 |
| Batch size | 1,000 |
| Learning rate | 0.1 |
| Optimizer | SGD |
| Loss function | Cross-entropy |
| Configured epochs | 5,000 (experimental setting, not a confirmed completed run) |

The input and target tensors are paired with `TensorDataset` before applying `random_split`. `DataLoader` handles batching and shuffles the training samples at each epoch.

Each epoch consists of a training phase (`model.train()`), followed by a validation phase (`model.eval()` and `torch.no_grad()`). No parameters are updated during validation.

The mean loss is weighted by the number of examples in each batch, accounting for a potentially smaller final batch:

$$
\mathcal{L}_{\text{epoch}}=\frac{\sum_{b=1}^{K}n_b\mathcal{L}_b}{\sum_{b=1}^{K}n_b}
$$

The training metric is accumulated while the parameters change; the validation metric is measured using the parameters at the end of the epoch. The test set is reserved for final evaluation after model and hyperparameter selection.

## Experimental results

| Model | Context size | Trainable parameters | Training loss |
| --- | ---: | ---: | ---: |
| Uniform probability baseline | — | — | 3.2958 |
| Statistical Bigram (Laplace smoothing) | 1 | — | 2.4546 |
| Neural Bigram (manual training) | 1 | 729 | 2.4744 |
| MLP (manual full-batch training) | 3 | 3,481 | 2.4448 |
| MLP (PyTorch mini-batch SGD) | 3 | 3,481 | Pending confirmed results |

The neural Bigram value is the last logged loss in the saved notebook (epoch 4,900, with a learning rate of 0.999 and 5,000 configured epochs). The manual MLP value was reported after training with a learning rate of 0.1 and 2,000 configured epochs.

These are exploratory training results, not held-out performance benchmarks. The neural Bigram approaches the statistical reference through iterative optimization, while the MLP's lower reported training loss illustrates the potential benefit of a larger context and nonlinear architecture. A controlled comparison requires identical evaluation data and a clearly defined training budget.

## Current limitations and next steps

- Split the data by name before constructing character-context pairs to prevent contexts from the same name appearing across training and evaluation subsets.
- Move the loss-history updates inside the epoch loop so that every epoch is recorded and learning curves can be plotted.
- Complete final test-set evaluation and report cross-entropy and perplexity.
- Implement and evaluate autoregressive name generation with the MLP.
- Compare embedding dimensions, context sizes, hidden-layer widths, learning rates and batch sizes under controlled conditions.
- Investigate initialization, activation saturation, regularization and learning-rate scheduling.
- Extend the project toward deeper and more expressive language-model architectures.

## Getting started

Requirements: Python 3, PyTorch, NumPy, Matplotlib and Jupyter (or Google Colab).

```bash
pip install torch numpy matplotlib notebook
```

Download the original dataset if it is not already available:

```bash
curl -L https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o names.txt
```

Open the notebooks and execute the cells in dependency order. In `Bigram.ipynb`, construct `x_train` and `y_train` before running the statistical loss cell, which depends on these tensors.

## References

- Andrej Karpathy — [Makemore](https://github.com/karpathy/makemore)
- Yoshua Bengio et al. — [A Neural Probabilistic Language Model (2003)](https://www.jmlr.org/papers/v3/bengio03a.html)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)

## Project philosophy

Understand the mathematics first, implement the fundamental operations manually, then use high-level abstractions to build more maintainable training pipelines and conduct reproducible experiments.

This repository is an ongoing learning and experimentation project in deep learning and language modeling.
