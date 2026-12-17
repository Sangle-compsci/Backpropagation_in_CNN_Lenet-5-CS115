# Modern LeNet-5 & CNN Backpropagation from Scratch (Pure NumPy)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Pure%20Implementation-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-56%20Passed-brightgreen?logo=pytest&logoColor=white)
![Gradient Check](https://img.shields.io/badge/Gradient%20Check-11%2F11%20%3C%201e--7-success)
![MNIST Test Accuracy](https://img.shields.io/badge/MNIST%20Test%20Acc-98.67%25-informational)

A complete, from-scratch implementation of **Modern LeNet-5** (`61,706` trainable parameters) and full **CNN Backpropagation** in **pure NumPy (`float64`)** — with **zero deep learning frameworks** (no PyTorch, TensorFlow, or Autograd).

Built for **CS115 (Mathematics for Computer Science)** to bridge rigorous multivariable calculus / linear algebra derivations with vectorized numerical engineering, automated gradient verification, and reproducible experimentation on MNIST.

> **Mathematical Proofs (GitHub-rendered LaTeX):** [MATH_DERIVATION.md](MATH_DERIVATION.md)  
> **Vietnamese Project Guide:** [HUONG_DAN_CHI_TIET_DU_AN.md](HUONG_DAN_CHI_TIET_DU_AN.md)  
> **Full Vietnamese Course Presentation (206 slides, PDF):** [CS115 Backpropagation trong CNN ver11.pdf](slide/CS115%20Backpropagation%20trong%20CNN%20ver11.pdf)

---

## Key Engineering Highlights

- **Vectorized GEMM Convolution (`im2col` / `col2im`):** Replaces 6–7 nested Python loops with single-call BLAS matrix multiplications (`Z_col = W_row @ X_col + b`, `dW_row = delta_col @ X_col.T`, `dX = col2im(W_row.T @ delta_col)`), using `np.add.at` to safely accumulate overlapping receptive-field gradients without buffered-indexing loss.
- **Overlap-Safe `MaxPool2D` Unpooling:** Caches per-window `argmax` indices and routes gradients back via `col2im`, handling both disjoint (`stride=2`) and overlapping (`stride=1`) pooling windows accurately.
- **Numerically Stable `SoftmaxCrossEntropy`:** Computes log-probabilities directly via the Log-Sum-Exp shift trick without probability clipping, preserving exact analytical gradient consistency (`dZ = (Y_hat - Y) / N`) even under extreme logits (`±1000`).
- **Lazy Initialization & Clean Optimization:** `Dense` layers support automatic input-dimension inference on first forward pass; both `Adam` and `SGD` (with momentum & L2 weight decay) dynamically allocate optimizer state for lazy parameters.
- **Leakage-Free Preprocessing & Reproducibility:** Z-score normalization (`mean`, `std`) is fitted strictly on the 54,000-sample training split (`seed=42`) and reused on validation/test. Training runs save isolated artifacts (`config.json`, `preprocessing.json`, `history.json`, `evaluation.json`, `provenance.json` with SHA-256 hashes) without overwriting prior checkpoints.
- **Rigorous Verification Suite:** Verified via **central-difference Numerical Gradient Checking** across all 11 parameter and input groups (`relative error < 3e-8`) plus **56 automated `pytest` unit tests** covering edge cases, checkpoint integrity, and training reproducibility.

---

## Model Architecture (`ModernLeNet5`)

Compared to the 1998 LeNet-5, this modernized variant uses `padding=2` in `Conv1` (for native `28×28` MNIST input), `ReLU` activations, `MaxPool2D`, He (Kaiming) Normal weight initialization, Softmax + Cross-Entropy loss, and the `Adam` optimizer.

| Idx | Layer | Output Shape | Parameter Shapes | Trainable Params | Share |
|---:|---|---|---|---|---:|
| 0 | `Conv2D(1 → 6, k=5, s=1, p=2)` | `(N, 6, 28, 28)` | `W: (6, 1, 5, 5)`, `b: (6,)` | 156 | 0.25% |
| 1 | `ReLU` | `(N, 6, 28, 28)` | — | 0 | 0.00% |
| 2 | `MaxPool2D(k=2, s=2)` | `(N, 6, 14, 14)` | — | 0 | 0.00% |
| 3 | `Conv2D(6 → 16, k=5, s=1, p=0)` | `(N, 16, 10, 10)` | `W: (16, 6, 5, 5)`, `b: (16,)` | 2,416 | 3.92% |
| 4 | `ReLU` | `(N, 16, 10, 10)` | — | 0 | 0.00% |
| 5 | `MaxPool2D(k=2, s=2)` | `(N, 16, 5, 5)` | — | 0 | 0.00% |
| 6 | `Flatten` | `(N, 400)` | — | 0 | 0.00% |
| 7 | `Dense(400 → 120)` | `(N, 120)` | `W: (400, 120)`, `b: (120,)` | 48,120 | 77.98% |
| 8 | `ReLU` | `(N, 120)` | — | 0 | 0.00% |
| 9 | `Dense(120 → 84)` | `(N, 84)` | `W: (120, 84)`, `b: (84,)` | 10,164 | 16.47% |
| 10 | `ReLU` | `(N, 84)` | — | 0 | 0.00% |
| 11 | `Dense(84 → 10)` | `(N, 10)` | `W: (84, 10)`, `b: (10,)` | 850 | 1.38% |
| **Total** | | | **61,470 weights + 236 biases** | **61,706** | **100.00%** |

---

## Core Mathematical Formulation

All layers are derived analytically from the multivariable chain rule and vectorized via GEMM (`im2col` / `col2im`). Full step-by-step proofs (including Softmax Jacobian, overlap accumulation, and the 59-parameter walkthrough) are available directly in **[MATH_DERIVATION.md](MATH_DERIVATION.md)**.

| Component | Forward Pass | Backward Pass (Analytical Gradient) |
|---|---|---|
| **Softmax + Cross-Entropy** | $\log \hat{Y}_{n,k} = (Z_{n,k}-m_n) - \log\sum_j e^{Z_{n,j}-m_n}$ | $\delta_{\text{fc3}} = \frac{1}{N}(\hat{Y} - Y)$ |
| **Dense (`FC`)** | $Z = XW + \mathbf{1}_N b^\top$ | $dW = X^\top dZ,\quad db = \sum_{\text{rows}} dZ,\quad dX = dZ\,W^\top$ |
| **ReLU** | $A = \max(0, Z)$ | $dZ = dA \odot \mathbb{I}(Z > 0)$ |
| **MaxPool2D** | $P_{n,c,i,j} = \max_{\Omega_{i,j}} A$, cache $\omega_{n,c,i,j} = \arg\max$ | $dA_{n,c,r,t} = \sum_{i,j} dP_{n,c,i,j}\,\mathbb{1}[(r,t)=\omega_{n,c,i,j}]$ via `col2im` |
| **Conv2D (GEMM)** | $Z_{\text{col}} = W_{\text{row}} X_{\text{col}} + b\mathbf{1}^\top$ | $dW_{\text{row}} = \delta_{\text{col}} X_{\text{col}}^\top,\quad db = \sum_{\text{cols}} \delta_{\text{col}},\quad dX = \operatorname{col2im}(W_{\text{row}}^\top \delta_{\text{col}})$ |

---

## Numerical Gradient Verification

Every analytical gradient (`Conv1`, `Conv2`, `FC1`, `FC2`, `FC3` weights & biases, plus the input tensor `dX`) is verified against two-sided central differences ($\epsilon = 10^{-7}$) on a deterministic 2-Conv / 2-Pool / 3-FC test network (59 parameters, 32 input pixels, including overlapping `MaxPool2D` with `stride=1`):

| Gradient Group | Relative Error ($\ell_2$) | Threshold | Status |
|---|---:|---:|:---:|
| `Conv1.dW` | `1.279e-08` | `< 1e-07` | PASS |
| `Conv1.db` | `2.917e-08` | `< 1e-07` | PASS |
| `Conv2.dW` | `6.457e-10` | `< 1e-07` | PASS |
| `Conv2.db` | `2.007e-09` | `< 1e-07` | PASS |
| `FC1.dW` | `4.232e-10` | `< 1e-07` | PASS |
| `FC1.db` | `6.653e-10` | `< 1e-07` | PASS |
| `FC2.dW` | `2.219e-09` | `< 1e-07` | PASS |
| `FC2.db` | `7.023e-10` | `< 1e-07` | PASS |
| `FC3.dW` | `4.337e-09` | `< 1e-07` | PASS |
| `FC3.db` | `8.865e-10` | `< 1e-07` | PASS |
| `Input.dX` | `9.718e-09` | `< 1e-07` | PASS |

---

## MNIST Experimental Results

Evaluated on the saved checkpoint [`best_modern_lenet5.npz`](best_modern_lenet5.npz) (trained with `Adam`, `lr=0.001`, `batch_size=64`, `5 epochs`, `augment_shift=1` with `mode='edge'`, Z-score normalization fitted on the 54,000-image training split with `μ = 0.130653`, `σ = 0.308102`):

| Split | Samples | Cross-Entropy Loss | Top-1 Accuracy | Top-3 Accuracy | Macro F1 | Correct / Incorrect |
|---|---:|---:|---:|---:|---:|---:|
| **Validation** | 6,000 | `0.0451` | **98.70%** | **99.95%** | `0.9870` | 5,922 / 78 |
| **Test** | 10,000 | `0.0409` | **98.67%** | **99.99%** | `0.9866` | 9,867 / 133 |

Full machine-verifiable evaluation logs and SHA-256 provenance are stored in [`report/evidence/results.json`](report/evidence/results.json).

### Visual Diagnostics

| Training Dynamics | Test Confusion Matrix (10,000 samples) |
|---|---|
| ![Training Curves](report_figures/training_curves.png) | ![Confusion Matrix](report_figures/confusion_matrix.png) |

| Learned `Conv1` 5×5 Filters | Feature Maps (`Conv1` & `Conv2`) |
|---|---|
| ![Conv1 Filters](report_figures/conv1_filters.png) | ![Feature Maps](report_figures/feature_maps.png) |

<details>
<summary><strong>Error Analysis: Top-10 High-Confidence Misclassified Test Samples</strong></summary>

![Misclassified Samples](report_figures/misclassified_samples.png)

</details>

---

## Quickstart & Verification

### 1. Install Dependencies

```bash
pip install -r requirements.txt
# For running the test suite:
pip install -r requirements-dev.txt
```

### 2. Run Unit Tests & Gradient Checking

```bash
# Run all 56 unit tests (core layers, numerical stability, checkpoint safety, reproducibility)
python -m pytest -v

# Print full step-by-step numerical forward/backward trace and 11-group gradient check
python tests/test_gradcheck.py
```

### 3. Independently Verify the Saved Checkpoint

Re-evaluates `best_modern_lenet5.npz` on the MNIST validation and test splits and re-runs gradient checking into a fresh output directory without overwriting existing evidence:

```bash
python report/scripts/verify_results.py --output-dir report/verify-check
```

### 4. Train a Fresh Reproducible Run

Each training run writes to an isolated directory under `runs/` (preserving `best_modern_lenet5.npz`):

```bash
python train_mnist.py --epochs 5 --batch-size 64 --lr 0.001 --seed 42
```

### 5. Generate EDA & Model Visualizations

```bash
python analyze_data.py     # Class distribution, mean digit images, pixel intensity histogram
python view_matrix.py      # 28x28 pixel matrix console printout & sample grid
python visualize_extra.py  # Conv1 filters, feature maps, top-10 misclassified samples
```

---

## Project Structure

```text
modern-lenet5/
├── lenet5/                          # Core pure-NumPy CNN library
│   ├── __init__.py
│   ├── im2col.py                    # Vectorized im2col & overlap-safe col2im (np.add.at)
│   ├── layers.py                    # Conv2D, MaxPool2D, ReLU, Flatten, Dense (lazy init)
│   ├── losses.py                    # Numerically stable SoftmaxCrossEntropy
│   ├── optim.py                     # SGD (momentum + L2) & Adam optimizers
│   ├── model.py                     # ModernLeNet5 architecture & validated weight I/O
│   ├── data.py                      # Leakage-free ImagePreprocessor & DataLoader
│   └── metrics.py                   # Confusion matrix, Precision/Recall/F1, Top-K, evaluate_model
├── tests/                           # Automated pytest suite (56 tests)
│   ├── test_core.py                 # Edge cases, stability, subgradients, checkpoint validation
│   ├── test_gradcheck.py            # 59-param numerical walkthrough & 11-group gradient checker
│   ├── test_training.py             # End-to-end training reproducibility & plotting tests
│   └── test_verification.py         # Evidence directory protection tests
├── report/
│   ├── scripts/verify_results.py    # Independent checkpoint & gradient verification script
│   └── evidence/                    # Verified results.json, gradient_check.txt, model_summary.txt
├── report_figures/                  # Publication-ready EDA, training, and interpretability plots
├── assets/                          # Architecture diagrams
├── data/                            # MNIST compressed binary files (*.gz)
├── slide/
│   └── CS115 Backpropagation trong CNN ver11.pdf   # Full mathematical report & presentation
├── best_modern_lenet5.npz           # Pretrained Modern LeNet-5 checkpoint (98.67% test acc)
├── train_mnist.py                   # CLI training script with full provenance logging
├── analyze_data.py                  # Exploratory Data Analysis (EDA)
├── view_matrix.py                   # Digit matrix inspection utility
├── visualize_extra.py               # Filter, feature-map, and error analysis visualizations
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── HUONG_DAN_CHI_TIET_DU_AN.md      # Vietnamese detailed project & verification guide
├── MATH_DERIVATION.md               # Self-contained LaTeX mathematical proofs
└── README.md
```
