# Mathematical Derivation of CNN Backpropagation

This document provides the complete, self-contained mathematical derivation of forward and backward propagation implemented in [`lenet5/`](lenet5/), using **cross-correlation** (`Conv2D`), **vectorized GEMM** (`im2col` / `col2im`), **overlap-safe `MaxPool2D`**, **`ReLU`**, **`Dense`**, and **numerically stable `SoftmaxCrossEntropy`**.

> **Conventions:**
> - Convolutional tensors use `NCHW` layout: $X \in \mathbb{R}^{N \times C_{\text{in}} \times H_{\text{in}} \times W_{\text{in}}}$, $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$.
> - Dense layers use row-major mini-batches: $X \in \mathbb{R}^{N \times D_{\text{in}}}$, $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$.
> - Notation $d\theta \triangleq \frac{\partial L}{\partial \theta}$ denotes the gradient of the **batch-averaged** loss $L$. Because the factor $\frac{1}{N}$ is included in $\delta_{\text{fc3}} = \frac{\partial L}{\partial Z_{\text{fc3}}}$, upstream layers sum contributions across the batch without dividing by $N$ again.

---

## 1. Combined Softmax & Cross-Entropy Loss (`lenet5/losses.py`)

### Forward Pass (Log-Sum-Exp Stability)
Given logits $Z \in \mathbb{R}^{N \times C}$ and target distributions $Y \in \mathbb{R}^{N \times C}$ (with $\sum_{k=1}^{C} Y_{n,k} = 1$), let $m_n = \max_k Z_{n,k}$ and $R_{n,k} = Z_{n,k} - m_n$:

$$\log \hat{Y}_{n,k} = R_{n,k} - \log \sum_{j=1}^{C} \exp(R_{n,j}), \qquad \hat{Y}_{n,k} = \frac{\exp(R_{n,k})}{\sum_{j=1}^{C} \exp(R_{n,j})}$$

$$L = -\frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{C} Y_{n,k} \log \hat{Y}_{n,k}$$

Computing $\log \hat{Y}_{n,k}$ directly avoids $\log(0)$ underflow without clipping probabilities, keeping the forward loss strictly consistent with its analytical gradient.

### Backward Pass Proof
For a single sample $n$ with $L_n = -\sum_{k=1}^{C} Y_{n,k} \log \hat{Y}_{n,k}$ and $S_n = \sum_{j=1}^{C} \exp(Z_{n,j})$, the chain rule gives:

$$\frac{\partial L_n}{\partial Z_{n,i}} = \sum_{k=1}^{C} \frac{\partial L_n}{\partial \hat{Y}_{n,k}} \frac{\partial \hat{Y}_{n,k}}{\partial Z_{n,i}}$$

1. $\frac{\partial L_n}{\partial \hat{Y}_{n,k}} = -\frac{Y_{n,k}}{\hat{Y}_{n,k}}$.
2. Softmax Jacobian:
   - For $k = i$: $\frac{\partial \hat{Y}_{n,i}}{\partial Z_{n,i}} = \hat{Y}_{n,i}(1 - \hat{Y}_{n,i})$.
   - For $k \neq i$: $\frac{\partial \hat{Y}_{n,k}}{\partial Z_{n,i}} = -\hat{Y}_{n,k}\hat{Y}_{n,i}$.
3. Substituting into the chain rule:

$$\begin{aligned}
\frac{\partial L_n}{\partial Z_{n,i}}
&= \left(-\frac{Y_{n,i}}{\hat{Y}_{n,i}}\right) \hat{Y}_{n,i}(1 - \hat{Y}_{n,i}) + \sum_{k \neq i} \left(-\frac{Y_{n,k}}{\hat{Y}_{n,k}}\right)(-\hat{Y}_{n,k}\hat{Y}_{n,i}) \\
&= -Y_{n,i} + Y_{n,i}\hat{Y}_{n,i} + \hat{Y}_{n,i}\sum_{k \neq i} Y_{n,k} \\
&= -Y_{n,i} + \hat{Y}_{n,i}\sum_{k=1}^{C} Y_{n,k} = \hat{Y}_{n,i} - Y_{n,i}
\end{aligned}$$

Averaging over the mini-batch of size $N$ yields:

$$\delta_{\text{fc3}} = \frac{\partial L}{\partial Z} = \frac{1}{N}(\hat{Y} - Y) \in \mathbb{R}^{N \times C}$$

---

## 2. Fully Connected (`Dense`) & `ReLU` Layers (`lenet5/layers.py`)

### Dense Layer
For $Z = XW + \mathbf{1}_N b^\top$ with $X \in \mathbb{R}^{N \times D_{\text{in}}}$, $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, $b \in \mathbb{R}^{D_{\text{out}}}$, and upstream gradient $dZ \in \mathbb{R}^{N \times D_{\text{out}}}$:

$$Z_{n,j} = \sum_{m=1}^{D_{\text{in}}} X_{n,m} W_{m,j} + b_j$$

Applying the chain rule element-wise:

$$\frac{\partial L}{\partial W_{i,j}} = \sum_{n=1}^{N} X_{n,i}\, dZ_{n,j} \implies dW = X^\top dZ \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$$

$$\frac{\partial L}{\partial b_j} = \sum_{n=1}^{N} dZ_{n,j} \implies db = \sum_{n=1}^{N} dZ_{n,:} \in \mathbb{R}^{D_{\text{out}}}$$

$$\frac{\partial L}{\partial X_{n,i}} = \sum_{j=1}^{D_{\text{out}}} dZ_{n,j}\, W_{i,j} \implies dX = dZ\, W^\top \in \mathbb{R}^{N \times D_{\text{in}}}$$

### ReLU Activation
For $A = \max(0, Z)$, ReLU is differentiable everywhere except $Z = 0$. Adopting the standard subgradient convention $\mathbb{I}(z > 0) = 0$ at $z = 0$:

$$dZ = dA \odot \mathbb{I}(Z > 0)$$

where $\odot$ denotes the element-wise Hadamard product.

---

## 3. Vectorized `Conv2D` via `im2col` / `col2im` (`lenet5/im2col.py`, `lenet5/layers.py`)

### Output Spatial Dimensions
For input $(H, W)$, kernel $(k_h, k_w)$, zero-padding $p$, and stride $s$:

$$H_{\text{out}} = \left\lfloor \frac{H + 2p - k_h}{s} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W + 2p - k_w}{s} \right\rfloor + 1$$

### Forward Pass (GEMM Formulation)
Instead of nested loops, `im2col` extracts all $M = N \cdot H_{\text{out}} \cdot W_{\text{out}}$ sliding patches across the batch into columns of a 2D matrix $X_{\text{col}} \in \mathbb{R}^{K \times M}$, where $K = C_{\text{in}} \cdot k_h \cdot k_w$. Reshaping the filters into $W_{\text{row}} \in \mathbb{R}^{C_{\text{out}} \times K}$ reduces 2D cross-correlation to a single General Matrix Multiplication (GEMM):

$$Z_{\text{col}} = W_{\text{row}} X_{\text{col}} + b \mathbf{1}_M^\top \in \mathbb{R}^{C_{\text{out}} \times M}$$

which is reshaped and transposed back to $Z \in \mathbb{R}^{N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$.

### Backward Pass Proof
Reshape the upstream gradient $dZ$ into $\delta_{\text{col}} \in \mathbb{R}^{C_{\text{out}} \times M}$ matching the column ordering of $Z_{\text{col}}$. Since $Z_{\text{col}, i, m} = \sum_{r=1}^{K} W_{\text{row}, i, r} X_{\text{col}, r, m} + b_i$:

1. **Filter Weight Gradient:**

$$\frac{\partial L}{\partial W_{\text{row}, i, j}} = \sum_{m=1}^{M} \delta_{\text{col}, i, m}\, X_{\text{col}, j, m} \implies dW_{\text{row}} = \delta_{\text{col}} X_{\text{col}}^\top \in \mathbb{R}^{C_{\text{out}} \times K}$$

Reshaping $dW_{\text{row}}$ gives $dW \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$.

2. **Bias Gradient:**

$$db_i = \sum_{m=1}^{M} \delta_{\text{col}, i, m} \implies db = \sum_{\text{cols}} \delta_{\text{col}} \in \mathbb{R}^{C_{\text{out}}}$$

3. **Input Gradient & `col2im` Accumulation:**

$$dX_{\text{col}} = W_{\text{row}}^\top \delta_{\text{col}} \in \mathbb{R}^{K \times M}$$

Because a single input pixel $X_{n,c,h,w}$ participates in multiple overlapping sliding windows whenever $s < k$, the multivariable chain rule requires **summing** all incoming gradient contributions from every window covering $(h, w)$:

$$dX = \operatorname{col2im}(dX_{\text{col}}) \in \mathbb{R}^{N \times C_{\text{in}} \times H \times W}$$

In NumPy, standard indexed assignment `arr[idx] += val` is buffered and drops duplicate-index updates; therefore [`col2im`](lenet5/im2col.py) uses unbuffered **`np.add.at`** and strips padding afterward.

---

## 4. Overlap-Safe `MaxPool2D` Unpooling (`lenet5/layers.py`)

For each sample $n$, channel $c$, and pooling window $\Omega_{i,j}$ of size $q \times q$ with stride $s$:

$$P_{n,c,i,j} = \max_{(r,t) \in \Omega_{i,j}} A_{n,c,r,t}, \qquad \omega_{n,c,i,j} = \arg\max_{(r,t) \in \Omega_{i,j}} A_{n,c,r,t}$$

During backpropagation, each output cell $(i, j)$ routes its gradient $dP_{n,c,i,j}$ exclusively to its winning input coordinate $\omega_{n,c,i,j}$. When windows overlap ($s < q$), a single pixel may win multiple windows, so its total gradient is the **sum** over all windows it won:

$$dA_{n,c,r,t} = \sum_{i,j} dP_{n,c,i,j}\,\mathbb{1}\big[(r,t) = \omega_{n,c,i,j}\big]$$

Our implementation stores per-window `argmax` indices on the `im2col` view and scatters $dP$ back via `col2im` (`np.add.at`), automatically handling both disjoint (`s = 2`) and overlapping (`s = 1`) pooling. On exact ties, `np.argmax` selects the first maximum in row-major order.

---

## 5. Summary of Gradient Flow (`ModernLeNet5`)

| Layer | Incoming Gradient | Parameter Gradients | Outgoing Gradient |
|---|---|---|---|
| `SoftmaxCrossEntropy` | $L$ | — | $\delta_{\text{fc3}} = \frac{1}{N}(\hat{Y} - Y)$ |
| `Dense` (`FC1`–`FC3`) | $dZ$ | $dW = X^\top dZ,\; db = \sum_{\text{rows}} dZ$ | $dX = dZ\, W^\top$ |
| `ReLU` | $dA$ | — | $dZ = dA \odot \mathbb{I}(Z > 0)$ |
| `Flatten` | $dX_{\text{flat}}$ | — | $\operatorname{reshape}(dX_{\text{flat}})$ |
| `MaxPool2D` | $dP$ | — | $\operatorname{col2im}(\text{scatter}(dP, \text{argmax}))$ |
| `Conv2D` (`im2col`) | $\delta_{\text{col}}$ | $dW_{\text{row}} = \delta_{\text{col}} X_{\text{col}}^\top,\; db = \sum_{\text{cols}} \delta_{\text{col}}$ | $dX = \operatorname{col2im}(W_{\text{row}}^\top \delta_{\text{col}})$ |

---

## 6. Central-Difference Gradient Verification (`tests/test_gradcheck.py`)

To verify that every analytical gradient matches the true derivative of the forward loss $L(\theta)$, we perturb each scalar parameter $\theta_i$ (and each input pixel $X_i$) individually with $\epsilon = 10^{-7}$:

$$d\theta_{\text{num}}[i] = \frac{L(\theta + \epsilon e_i) - L(\theta - \epsilon e_i)}{2\epsilon}$$

and measure the $\ell_2$ relative error:

$$\text{Relative Error} = \frac{\|d\theta_{\text{ana}} - d\theta_{\text{num}}\|_2}{\|d\theta_{\text{ana}}\|_2 + \|d\theta_{\text{num}}\|_2 + 10^{-15}}$$

On the deterministic 59-parameter / 32-input verification network (which includes overlapping `MaxPool2D(2, stride=1)`), **all 11 gradient groups pass with relative error $\le 2.92 \times 10^{-8} < 10^{-7}$**. Run `python tests/test_gradcheck.py` to reproduce every intermediate matrix and relative error in real time.
