# Character-Level Language Models from Scratch

An educational deep learning project that explores the foundations of
language modeling through progressively more expressive character-level
models implemented in PyTorch.

Inspired by Andrej Karpathy's [Makemore](https://github.com/karpathy/makemore)
series, this project focuses on understanding the mathematical foundations
of neural networks, implementing core operations manually, and progressively
introducing PyTorch abstractions for training, optimization, and evaluation.

The objective is to learn a probability distribution over the next character
in a name and ultimately generate new names through autoregressive sampling.

## Project Overview

| Notebook | Model | Main concepts |
| --- | --- | --- |
| [Bigram.ipynb](Bigram.ipynb) | Statistical and Neural Bigram | Transition probabilities, Laplace smoothing, one-hot encoding, softmax, negative log-likelihood, gradient descent |
| [Bigram_MLP.ipynb](Bigram_MLP.ipynb) | Character-Level Multi-Layer Perceptron | Learnable embeddings, context windows, nonlinear transformations, mini-batch SGD, dataset splitting, validation, evaluation and learning curves |

The project follows a progressive approach:

```mermaid
flowchart LR
    A[Statistical Bigram] --> B[Neural Bigram]
    B --> C[Manual MLP]
    C --> D[PyTorch MLP]
    D --> E[Model Evaluation]
    E --> F["Hyperparameter Optimization (planned)"]
    F --> G["Deeper Architectures (planned)"]
```

## Dataset

The project uses the `names.txt` dataset from Makemore, containing
32,033 names.

The vocabulary consists of 26 lowercase letters and a special character
(`.`) marking sequence boundaries.

- Number of names: 32,033
- Vocabulary size: 27
- Number of character-target examples: 228,146
- Tokenization: character-level
- Encoding: character-to-index (`stoi`) and index-to-character (`itos`)
- Task: next-character prediction

For the name `emma`, the two models construct different contexts:

| Bigram input | Target | MLP input | Target |
| --- | --- | --- | --- |
| `.` | `e` | `...` | `e` |
| `e` | `m` | `..e` | `m` |
| `m` | `m` | `.em` | `m` |
| `m` | `a` | `emm` | `a` |
| `a` | `.` | `mma` | `.` |

The Bigram model uses a single preceding character, while the MLP
uses a context window of three characters.

---

## 1. Bigram Language Model

### Statistical Approach

The statistical model builds a 27 × 27 frequency matrix by counting
transitions between consecutive characters.

Add-one (Laplace) smoothing is applied before row-wise normalization
to avoid zero probabilities.

```math
P(j \mid i) = \frac{N_{ij}+1} {\sum_{k=1}^{V}N_{ik}+V}
```

Where:

- $N_{ij}$ is the number of observed transitions from character $i$
  to character $j$.
- $V$ is the vocabulary size.
- $P(j \mid i)$ is the conditional probability of observing character
  $j$ after character $i$.

The resulting probability matrix is used to compute the negative
log-likelihood and generate names through multinomial sampling.

### Neural Approach

The same next-character prediction task is implemented using a single
trainable weight matrix, without hidden layers or biases.

| Component | Shape |
| --- | --- |
| One-hot encoded input | (N, 27) |
| Weight matrix | (27, 27) |
| Logits | (N, 27) |
| Probabilities | (N, 27) |
| Trainable parameters | **729** |

The forward pass is implemented explicitly.

#### Linear transformation

```math
Z = XW^T
```

#### Softmax

```math
P_{ij} = \frac{\exp(Z_{ij})} {\sum_{k=1}^{V}\exp(Z_{ik})}
```

#### Negative log-likelihood

```math
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N}\log P_{i,y_i}
```

#### Gradient descent

```math
W \leftarrow W - \eta \nabla_W \mathcal{L}
```

PyTorch Autograd computes gradients, while parameter updates are
performed manually using full-batch gradient descent.

The training loss is recorded and compared against the statistical
baseline using Matplotlib.

---

## 2. Multi-Layer Perceptron (MLP)

The Bigram model only considers one preceding character, limiting its
ability to capture relationships across longer character sequences.

The MLP extends the context window to three characters and introduces
learnable embeddings and nonlinear transformations.

### Model Architecture

A shared embedding table maps each character to a trainable
two-dimensional vector.

The three embeddings are concatenated before being passed to a hidden
layer with a Tanh activation function.

```mermaid
flowchart TD
    A["Character indices (B, 3)"] --> B["Embedding layer (B, 3, 2)"]
    B --> C["Flatten (B, 6)"]
    C --> D["Linear layer (B, 100)"]
    D --> E["Tanh activation (B, 100)"]
    E --> F["Output layer: logits (B, 27)"]
    F --> G["Cross-Entropy Loss"]

    H["Target indices (B,)"] --> G
```

### Architecture Details

| Layer | Output shape | Trainable parameters |
| --- | --- | ---: |
| Input | (B, 3) | 0 |
| Embedding | (B, 3, 2) | 54 |
| Flatten | (B, 6) | 0 |
| Linear | (B, 100) | 700 |
| Tanh | (B, 100) | 0 |
| Linear | (B, 27) | 2,727 |
| **Total** | | **3,481** |

`B` denotes the mini-batch size.

The embedding table is learned jointly with the weights and biases
of the network through backpropagation.

### Mathematical Formulation

The embedding matrix is defined as:

```math
C \in \mathbb{R}^{27 \times 2}
```

For a context containing three characters, the corresponding embeddings
are concatenated into a six-dimensional vector:

```math
e = [C_{x_1}; C_{x_2}; C_{x_3}] \in \mathbb{R}^{6}
```

The hidden representation is computed as:

```math
h = \tanh(eW_1^T + b_1)
```

The output logits are obtained through a second linear transformation:

```math
z = hW_2^T + b_2
```

The probability distribution over the next character is:

```math
P_\theta(y=j \mid x_1,x_2,x_3) = \operatorname{softmax}(z)_j
```

The model is trained by minimizing the cross-entropy loss.

### Manual Implementation

The MLP is first implemented using raw PyTorch tensors, explicit
matrix operations, manual parameter initialization and gradient descent.

```python
emb = C[X]
emb_flat = emb.view(-1, 6)

h1 = emb_flat @ W1.T + b1
h1_act = torch.tanh(h1)

logits = h1_act @ W2.T + b2

loss = F.cross_entropy(logits, y_train)
```

All trainable parameters are updated manually using gradients computed
by Autograd.

This implementation provides a direct understanding of:

- Embedding lookup
- Tensor dimensions and broadcasting
- Matrix multiplication
- Nonlinear activation functions
- Forward propagation
- Backpropagation
- Gradient-based optimization

### PyTorch Implementation

The same architecture is reproduced using reusable PyTorch modules.

```python
model = nn.Sequential(
    nn.Embedding(27, 2),
    nn.Flatten(start_dim=1),
    nn.Linear(6, 100),
    nn.Tanh(),
    nn.Linear(100, 27)
)
```

The loss function and optimizer are defined as:

```python
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)
```

`nn.CrossEntropyLoss` receives raw logits and integer target indices.

It combines the log-softmax operation and negative log-likelihood
in a numerically stable implementation.

The SGD optimizer handles parameter updates automatically.

---

## 3. Training and Evaluation Pipeline

### Training Configuration

| Setting | Configuration |
| --- | --- |
| Training split | 80% |
| Validation split | 10% |
| Test split | 10% |
| Dataset split seed | 42 |
| Vocabulary size | 27 |
| Context size | 3 |
| Embedding dimension | 2 |
| Hidden layer size | 100 |
| Trainable parameters | 3,481 |
| Batch size | 10,000 |
| Learning rate | 0.1 |
| Optimizer | SGD |
| Activation function | Tanh |
| Loss function | Cross-Entropy |
| Completed epochs | 1,000 |

### Dataset Splitting

The input and target tensors are paired using `TensorDataset`.

The dataset is then divided into training, validation and test subsets
using `random_split`.

```mermaid
flowchart TD
    A["names.txt: 32,033 names"] --> B["Character tokenization"]
    B --> C["Context-target pairs"]
    C --> D["TensorDataset"]

    D --> E["Training set: 80%"]
    D --> F["Validation set: 10%"]
    D --> G["Test set: 10%"]

    E --> H["Training DataLoader"]
    F --> I["Validation DataLoader"]
    G --> J["Test DataLoader"]
```

The training DataLoader shuffles samples at each epoch, while validation
and test DataLoaders are used for performance assessment.

### Training Loop

Each epoch consists of a training phase followed by a validation phase.

```mermaid
flowchart TD
    A[Training epoch] --> B["model.train()"]
    B --> C[Load mini-batch]
    C --> D[Reset gradients]
    D --> E[Forward pass]
    E --> F[Compute cross-entropy]
    F --> G[Backpropagation]
    G --> H[Optimizer step]
    H --> I{"More training batches?"}

    I -->|Yes| C
    I -->|No| J[Compute mean training loss]

    J --> K["model.eval()"]
    K --> L["torch.no_grad()"]
    L --> M[Validation forward passes]
    M --> N[Compute mean validation loss]
    N --> O[Record epoch metrics]
    O --> P{"More epochs?"}

    P -->|Yes| A
    P -->|No| Q[Training completed]
```

During training, gradients are computed and model parameters are
updated after each mini-batch.

During validation, gradient tracking is disabled and no parameters
are updated.

### Sample-Weighted Loss Aggregation

Since the final mini-batch may contain fewer examples, averaging batch
losses directly can introduce incorrect weighting.

The epoch loss is therefore computed as:

```math
\mathcal{L}_{\text{epoch}} = \frac{ \sum_{b=1}^{K} n_b \mathcal{L}_b }{ \sum_{b=1}^{K} n_b }
```

Where:

- $K$ is the number of batches.
- $n_b$ is the number of examples in batch $b$.
- $\mathcal{L}_b$ is the mean cross-entropy of batch $b$.

For the unweighted cross-entropy loss used here, the corresponding
aggregation is:

```python
# Initialize before iterating through the DataLoader
total_loss = 0.0
total_samples = 0

# Within each mini-batch, after computing loss
total_loss += loss.item() * y.size(0)
total_samples += y.size(0)

# After processing every mini-batch
mean_loss = total_loss / total_samples
```

The training loss is accumulated while the model parameters change,
whereas the validation loss is measured using the parameters at the
end of each epoch. Consequently, their difference is a useful diagnostic
but not a strict generalization gap for one fixed model. A strict comparison
would also evaluate the final model on the training set in evaluation mode.

### Final Evaluation

The evaluation function measures model performance on the test set
without updating its parameters.

```python
def evaluate_model(model, test_loader, criterion):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.inference_mode():

        for x, y in test_loader:

            # Forward pass
            logits = model(x)

            # Compute cross-entropy
            loss = criterion(logits, y)

            # Predict the next character
            predictions = logits.argmax(dim=1)

            # Accumulate metrics
            total_loss += loss.item() * y.size(0)
            total_correct += (y == predictions).sum().item()
            total_samples += y.size(0)

    mean_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    print(f"Test Loss: {mean_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.2%}")

    return mean_loss, accuracy
```

The evaluation pipeline uses:

- `model.eval()` to enable evaluation behavior.
- `torch.inference_mode()` to disable gradient tracking and reduce
  inference overhead.
- `argmax(dim=1)` to obtain next-character predictions.
- Sample-weighted loss aggregation.
- Dataset-level accuracy computation.

Perplexity can also be derived from the mean cross-entropy.

---

## 4. Experimental Results

### Model Comparison

| Model | Context size | Trainable parameters | Training loss |
| --- | ---: | ---: | ---: |
| Uniform probability baseline | — | — | 3.2958 |
| Statistical Bigram (Laplace smoothing) | 1 | — | 2.4546 |
| Neural Bigram (manual training) | 1 | 729 | 2.4744 |
| MLP (manual full-batch training) | 3 | 3,481 | 2.4448 |
| **MLP (PyTorch mini-batch SGD)** | **3** | **3,481** | **2.2582** |

The uniform baseline corresponds to a model assigning the same
probability to every character:

```math
P(y) = \frac{1}{27}
```

Its theoretical cross-entropy is:

```math
\mathcal{L}_{\text{uniform}} = \log(27) \approx 3.2958
```

The neural Bigram value corresponds to the last logged loss in the
saved notebook at epoch 4,900, with a learning rate of 0.999 and
5,000 configured epochs.

The results illustrate the progression from statistical language
modeling to neural networks with learnable embeddings and nonlinear
transformations.

However, these experiments use different training configurations
and dataset splits. The reported training losses should therefore
not be interpreted as a controlled performance benchmark.

A rigorous comparison requires identical evaluation datasets and
clearly defined training budgets.

### Training and Validation Learning Curves

![MLP Training and Validation Loss](assets/mlp_learning_curves.png)

*Figure 1 — Training and validation cross-entropy over 1,000 epochs.*

#### Convergence Analysis

Both training and validation losses decrease throughout the
1,000 epochs.

- Both losses decrease rapidly during the first epochs.
- The improvement becomes more gradual as training progresses.
- Both curves are still decreasing at the end of training.
- The model may benefit from further optimization.

The learning curves suggest that the model has not necessarily
reached convergence.

#### Generalization and Overfitting

| Metric | Value |
| --- | ---: |
| Final Training Loss | 2.2582 |
| Final Validation Loss | 2.2694 |
| Observed loss gap | 0.0112 |

The observed loss gap is computed as:

```math
\Delta_{\text{gen}} = \mathcal{L}_{\text{validation}} - \mathcal{L}_{\text{training}}
```

```math
\Delta_{\text{gen}} = 2.2694 - 2.2582 = 0.0112
```

The training and validation curves remain close throughout the
training process.

The validation loss does not show a sustained increase while
the training loss decreases. This provides no clear evidence of
overfitting on the current split, but does not eliminate the risk.
The reported gap is approximate because the training loss is
accumulated during parameter updates.

However, the absence of observed overfitting does not guarantee
generalization to unseen names.

Since the dataset was split at the character-context level rather
than at the name level, contexts originating from the same name
may appear in different subsets.

### Test Set Evaluation

The trained MLP was evaluated on the test set after completing
1,000 training epochs.

| Metric | Result |
| --- | ---: |
| Training Cross-Entropy | 2.2582 |
| Validation Cross-Entropy | 2.2694 |
| Test Cross-Entropy | 2.2647 |
| Observed loss gap | 0.0112 |
| Test Top-1 Accuracy | 29.88% |
| Test Perplexity (derived) | 9.63 |

The test loss is close to both the training and validation losses,
suggesting consistent performance across the current dataset subsets.

### Comparison with the Uniform Baseline

| Metric | Uniform baseline | MLP |
| --- | ---: | ---: |
| Cross-Entropy | 3.2958 | **2.2647** |
| Expected Top-1 Accuracy | 3.70% | **29.88%** |
| Perplexity | 27.00 | **9.63** |

The MLP achieves approximately eight times the expected accuracy
of a predictor that samples characters uniformly at random.
The uniform accuracy baseline assumes random sampling (or random
tie-breaking), not a fixed argmax on equal logits.

The reduction in cross-entropy and perplexity indicates that the
model has learned statistical relationships between characters.

A stronger evaluation should also include a most-frequent-character
baseline and a Bigram model evaluated on the same held-out dataset.

### Learned Character Embeddings

![Learned Character Embeddings](assets/character_embeddings.png)

*Figure 2 — Two-dimensional character embeddings learned by the MLP.*

The first layer assigns a trainable two-dimensional vector to each
of the 27 tokens. These vectors are optimized jointly with the rest
of the network through backpropagation.

The visualization provides a qualitative view of the learned
representations. In this run, vowels appear to occupy a similar region,
while many consonants are distributed in other parts of the space.
This is consistent with the model learning differences in contextual
behavior without being explicitly told which characters are vowels
or consonants.

Spatial proximity alone is not proof of linguistic similarity.
The coordinates and distances may vary with random initialization,
model capacity and training settings. Repeated experiments are needed
to assess the stability of the observed structure.

---

## 5. Evaluation Metrics

### Cross-Entropy

Cross-entropy measures the negative log-probability assigned to
the target character.

```math
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \log P_{\theta}(y_i \mid x_i)
```

A lower cross-entropy indicates that the model assigns higher
probabilities to the observed target characters.

Unlike accuracy, cross-entropy takes the probability assigned
to the correct character into account, even when that character
is not the most probable prediction.

### Top-1 Accuracy

Accuracy measures the proportion of examples for which the most
probable predicted character matches the target.

```math
\text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}(\hat{y}_i = y_i)
```

Where:

```math
\hat{y}_i = \arg\max_j P_{\theta}(j \mid x_i)
```

The current MLP achieves a test accuracy of 29.88%.

### Perplexity

Perplexity measures the uncertainty associated with next-character
prediction.

It is computed as the exponential of the mean cross-entropy:

```math
\text{Perplexity} = \exp(\mathcal{L})
```

For the current model:

```math
\text{Perplexity} = \exp(2.2647) \approx 9.63
```

This corresponds to an effective uncertainty equivalent to a
uniform choice among approximately 9.63 characters, compared
with 27 characters for the uniform baseline.

### Why Cross-Entropy and Accuracy Can Differ

Consider a context `mar` with the target character `i`.

Suppose the model predicts the following probabilities:

| Character | Predicted probability |
| --- | ---: |
| `a` | 35% |
| `i` | 30% |
| `y` | 15% |
| `e` | 10% |
| Other characters | 10% |

The predicted character is `a`, so the Top-1 prediction is incorrect.

However, the model assigns a probability of 30% to the correct
character.

The corresponding cross-entropy is:

```math
\mathcal{L} = -\log(0.30) \approx 1.204
```

Accuracy only considers whether the most probable character matches
the target, while cross-entropy also considers the probability
assigned to the target.

In character-level language modeling, multiple continuations can
be plausible for the same context.

For example:

| Context | Next character | Possible name |
| --- | --- | --- |
| `mar` | `i` | Marie |
| `mar` | `c` | Marc |
| `mar` | `t` | Martin |
| `mar` | `g` | Margot |
| `mar` | `y` | Mary |

A prediction can therefore be plausible without matching the exact
target character in the dataset.

The objective of language modeling is to learn a probability
distribution over possible continuations rather than predict
a single deterministic output.

For this reason, cross-entropy and perplexity are the primary
evaluation metrics in this project, while accuracy provides
complementary information.

---

## 6. Autoregressive Name Generation

The statistical Bigram model generates names by repeatedly sampling
the next character from its learned probability distribution.

The MLP extends this process by conditioning each prediction on
the three most recent characters.

```mermaid
flowchart TD
    A["Initialize context: ..."] --> B[Model forward pass]
    B --> C[Softmax probabilities]
    C --> D[Multinomial sampling]
    D --> E{"End token generated?"}

    E -->|Yes| F[Return generated name]
    E -->|No| G[Append sampled character]
    G --> H[Update context window]
    H --> B
```

Unlike greedy decoding, multinomial sampling allows the model to
generate different names from the same initial context.

The implementation and evaluation of MLP-based autoregressive
generation remain part of the next development stage.

---

## 7. Current Limitations

### Dataset Splitting

The current dataset is split after constructing character-context
pairs.

This may allow contexts originating from the same name to appear
across training, validation and test subsets.

A more reliable evaluation requires splitting the original names
before constructing the character-context pairs.

Duplicate names should also be considered when defining the split.

### Model Capacity

The current MLP contains 3,481 trainable parameters and uses
two-dimensional character embeddings.

Although the model shows no significant evidence of overfitting
on the current split, its capacity may limit its ability to learn
more complex character relationships.

### Context Length

The MLP only considers three preceding characters.

Increasing the context window may allow the model to capture
longer-range dependencies.

### Optimization

The current implementation uses SGD with a constant learning rate
and a batch size of 10,000.

Further experiments are required to investigate:

- Smaller mini-batch sizes
- Learning rate selection
- Learning rate scheduling
- Alternative optimizers
- Weight initialization
- Activation saturation
- Gradient distributions

### Experimental Comparability

The statistical Bigram, neural Bigram and MLP experiments were
conducted using different training configurations.

A controlled comparison should evaluate all models on the same
name-level validation and test sets.

Future hyperparameter selection should rely on validation performance,
with a fresh held-out test evaluation after model selection.

---

## 8. Hyperparameter Optimization

The next experimental stage will investigate the impact of model
capacity and optimization settings on validation performance.

| Hyperparameter | Current value | Candidate values |
| --- | ---: | --- |
| Context size | 3 | 3, 4, 5, 8 |
| Embedding dimension | 2 | 2, 5, 10, 20 |
| Hidden layer size | 100 | 100, 200, 300 |
| Batch size | 10,000 | 32, 128, 512, 1,000 |
| Learning rate | 0.1 | 0.001, 0.01, 0.05, 0.1 |
| Optimizer | SGD | SGD, SGD with momentum, Adam, AdamW |

Experiments will aim to isolate the effect of individual
hyperparameters before exploring combined configurations.

The primary model selection criterion will be validation
cross-entropy.

Additional metrics will include:

- Perplexity
- Top-1 accuracy
- Top-k accuracy
- Number of trainable parameters
- Training time
- Generalization gap

The objective is to improve predictive performance while
maintaining computational efficiency.

---

## 9. Project Roadmap

### Completed

- [x] Statistical Bigram with Laplace smoothing
- [x] Neural Bigram with manual gradient descent
- [x] Learnable character embeddings and context windows
- [x] Manual MLP and modular PyTorch implementation
- [x] Mini-batch SGD with training, validation and test subsets
- [x] Sample-weighted loss aggregation and learning curves
- [x] Test cross-entropy and Top-1 accuracy evaluation
- [x] Perplexity derived from test cross-entropy
- [x] Visualization and qualitative analysis of character embeddings

### Next Steps

- [ ] Split by name before constructing context-target pairs
- [ ] Implement and evaluate autoregressive generation with the MLP
- [ ] Compare models on identical held-out subsets
- [ ] Add a most-frequent-character baseline and Top-k accuracy
- [ ] Compare embedding dimensions, context lengths and hidden-layer widths
- [ ] Investigate batch size, learning rate and optimizer selection
- [ ] Study embedding stability across random seeds
- [ ] Investigate initialization, activation saturation and gradient distributions
- [ ] Explore learning-rate scheduling, normalization and regularization
- [ ] Extend the project toward deeper language models

---

## 10. Repository Structure

```text
Character-Level-Language-Models/
│
├── Bigram.ipynb
├── Bigram_MLP.ipynb
├── names.txt
├── README.md
│
└── assets/
    ├── character_embeddings.png
    └── mlp_learning_curves.png
```

---

## 11. Getting Started

### Requirements

- Python 3
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook or Google Colab

Install the required dependencies:

```bash
pip install torch numpy matplotlib notebook
```

### Download the Dataset

If the dataset is not already available:

```bash
curl -L https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o names.txt
```

### Run the Notebooks

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks and execute the cells in dependency order.

Recommended order:

1. `Bigram.ipynb`
2. `Bigram_MLP.ipynb`

In `Bigram.ipynb`, construct `x_train` and `y_train` before
running the statistical loss cell, which depends on these tensors.

The notebooks can also be executed using Google Colab.

---

## 12. Technologies and Concepts

| Category | Technologies and concepts |
| --- | --- |
| Programming | Python |
| Deep Learning | PyTorch, Autograd, Embeddings, MLP |
| Mathematics | Linear Algebra, Probability, Statistics, Calculus |
| Optimization | Gradient Descent, SGD, Backpropagation |
| Loss Functions | Negative Log-Likelihood, Cross-Entropy |
| Data Processing | TensorDataset, DataLoader, Character Tokenization |
| Model Evaluation | Accuracy, Perplexity, Generalization Gap |
| Visualization | Matplotlib, Mermaid |
| Experimentation | Dataset Splitting, Learning Curves, Hyperparameter Optimization |
| Development | Jupyter Notebook, Google Colab, Git |

---

## References

- Andrej Karpathy —
  [Makemore](https://github.com/karpathy/makemore)

- Andrej Karpathy —
  [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)

- Yoshua Bengio et al. —
  [A Neural Probabilistic Language Model (2003)](https://www.jmlr.org/papers/v3/bengio03a.html)

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

- [PyTorch CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

---

## Project Philosophy

Understand the mathematics first, implement the fundamental
operations manually, and then use high-level abstractions to build
maintainable training and evaluation pipelines.

The project emphasizes understanding model behavior, analyzing
experimental results, identifying limitations and improving
performance through controlled experimentation.

Rather than treating neural networks as black boxes, the objective
is to understand how and why they learn.

This repository is an ongoing learning and experimentation project
in deep learning and language modeling.

## Author

**El Varougou Haiballa**

[GitHub](https://github.com/HAIBALLA1)
