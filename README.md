# Geometric Analysis of Cardiac Diseases: Dimensionality Reduction of ECG Signals

## Overview

This project investigates how dimensionality reduction can preserve diagnostically relevant information in electrocardiogram (ECG) signals while substantially reducing their dimensionality.

We compare two linear algebra approaches: **Principal Component Analysis (PCA) via Randomized Singular Value Decomposition (RSVD)** and **Discrete Wavelet Transform (DWT)** using Daubechies wavelets. Our goal is to understand whether cardiac conditions occupy distinguishable regions of a lower-dimensional signal space and quantify the trade-off between compression, reconstruction fidelity, diagnostic performance, and computational cost.

## Dataset

The planned experiments use [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), a publicly available clinical ECG dataset.

| Property | Value |
|---|---|
| ECG recordings | 21,837 (as specified in the project report) |
| Leads | 12 |
| Recording duration | 10 seconds |
| Sampling frequency | 100 Hz |
| Samples per lead | 1,000 |
| Features per recording | 12,000 |
| Diagnostic superclasses | 5 |
| Classification task | Multi-label classification |

The five diagnostic superclasses are NORM (normal ECG), MI (myocardial infarction), STTC (ST/T changes), CD (conduction disturbance), and HYP (hypertrophy).

Each recording is flattened into a vector, forming the data matrix:

$$X \in \mathbb{R}^{m\times d},\qquad m=21837,\quad d=12000.$$

Diagnostic labels are represented separately as $Y\in\{0,1\}^{m\times5}$. Experiments will use patient-disjoint PTB-XL folds, with preprocessing and representation fitting restricted to training data. The actual record count will be verified when loading the dataset version.

## Methods

### 1. PCA via Randomized SVD

Given the training-set mean $\mu$, we center the input matrix:

$$X_c=X-\mathbf{1}\mu^\top.$$

We approximate the centered matrix using truncated SVD:

$$X_c\approx U_k\Sigma_kV_k^\top.$$

The compact representation and reconstruction are defined as:

$$Z=X_cV_k,\qquad \widehat X=ZV_k^\top+\mathbf{1}\mu^\top.$$

To avoid computing a full SVD of the high-dimensional ECG matrix, the prototype implements randomized SVD using:

1. Gaussian random projection with oversampling.
2. QR factorization to construct an orthonormal basis.
3. Optional power iterations to improve approximation accuracy.
4. SVD of the projected, smaller matrix.
5. Recovery of the leading singular vectors and values.

The prototype implements this procedure with NumPy rather than using a ready-made PCA or randomized SVD estimator.

### 2. Discrete Wavelet Transform (DWT)

Unlike PCA, which captures global correlations across recordings, DWT decomposes individual signals into localized approximation and detail coefficients at multiple scales.

The prototype implements Daubechies wavelets (`db1`–`db4`) using predefined low-pass filter coefficients and derives high-pass filters through the quadrature mirror relation:

$$g[n]=(-1)^n h[L-1-n],\qquad L=2N.$$

At each decomposition level, the signal is filtered and downsampled by a factor of two. The approximation coefficients are recursively decomposed, while the detail coefficients capture local signal variations.

The implementation includes forward and inverse transforms, periodic boundary handling, and soft thresholding for a synthetic ECG denoising demonstration.

For the planned compression experiments, we use `db4` and compare per-recording top-magnitude coefficient selection for reconstruction with a fixed training-derived coefficient mask for classification.

## Experimental Design

Both methods will be compared at matched retained-coefficient budgets:

| Retention | Coefficients per ECG | Nominal compression ratio |
|---|---:|---:|
| 5% | 600 | 20:1 |
| 10% | 1,200 | 10:1 |
| 20% | 2,400 | 5:1 |
| 100% | 12,000 | 1:1 |

These ratios describe coefficient counts, not actual storage requirements; basis matrices and adaptive coefficient indices can introduce additional overhead.

### Evaluation Metrics

**Relative reconstruction error**

$$E_{\mathrm{rec}}=\frac{\|X_{\mathrm{test}}-\widehat X_{\mathrm{test}}\|_F}{\|X_{\mathrm{test}}\|_F}.$$

**Diagnostic macro-F1** measures how well the compressed representations preserve information relevant to the five diagnostic superclasses. We will use the same classifier and data splits across representations, comparing against full-signal and majority-label baselines.

Additional analyses include runtime, peak memory usage, singular-value decay, and 2D/3D visualization of ECG representations. Visualizations are exploratory rather than diagnostic tools.

At 20% retention, our predefined targets are relative reconstruction error below 0.30 and macro-F1 no more than 0.05 below the full-signal baseline.

## Computational Complexity

Let $m$ be the number of recordings, $d$ the original dimensionality, $k$ the target rank, and $p=k+s$ the sketch size with oversampling $s$.

| Method | Approximate time complexity |
|---|---|
| Full SVD | $O(md\min(m,d))$ |
| Randomized SVD | $O(mdp+(m+d)p^2)$ for a fixed small number of passes |
| DWT | $O(md)$ for the transforms with fixed filters |

Coefficient selection and downstream classification may add computational costs.

## Repository Structure

```text
.
├── prototype_seeded.ipynb   # RSVD, PCA, DWT, inverse DWT, synthetic ECG demo
└── README.md             # Project documentation
```

## Getting Started

Python 3.10 or newer is required by the prototype's `match` syntax.

Install dependencies:

```bash
python -m pip install numpy pandas plotly jupyter nbconvert
```

Launch the notebook:

```bash
jupyter notebook "prototype_seeded.ipynb"
```

Alternatively, upload the notebook to Google Colab and execute its cells in order. The current notebook uses synthetic data and does not require downloading PTB-XL. The randomized SVD example creates a large dense matrix; reduce its dimensions if memory or runtime is limited.

## Reproducing the Figure

The notebook `prototype_seeded.ipynb` reproduces the synthetic ECG **original vs. reconstructed signal** figure. Run all cells in order, or execute the notebook from the repository root:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output prototype.executed.ipynb "prototype_seeded.ipynb"
```

Open `prototype.executed.ipynb` in Jupyter to inspect the figure. The final code cell creates the Plotly visualization. The demonstration uses a 1,024-sample synthetic ECG, Daubechies-2 wavelets, four decomposition levels, and a soft threshold of 0.2.

The supplied interim report does not yet contain an experimental figure; this command reproduces the figure currently implemented in the prototype. The final report's PTB-XL figures will require the corresponding experiment code once implemented.

### Random seeds and reproducibility

The synthetic ECG noise and randomized SVD use `np.random.default_rng(0)` (or `seed=0`). The original uploaded prototype generated its synthetic matrix with the unseeded global NumPy RNG. The accompanying `prototype_seeded.ipynb` corrects this by using:

```python
rng = np.random.default_rng(seed=0)
A = rng.random(size=(21000, 2500))
```

Keep the seed and all experiment parameters unchanged when reproducing results. Minor floating-point differences may occur across platforms and numerical library versions. Dependency versions are not pinned in the supplied prototype.

### Downloading the dataset

The current demonstration needs no external data. For the planned real-data experiments, download PTB-XL v1.0.3 directly from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/). Use the 100 Hz recordings (`records100/`) and metadata files `ptbxl_database.csv` and `scp_statements.csv`. The dataset is not intended to be committed to Git. Keep downloaded files in a local `data/` directory and exclude it via `.gitignore`.


## Project Status

- [x] Implement randomized SVD with optional power iterations.
- [x] Implement centered PCA decomposition.
- [x] Implement Daubechies filters (`db1`–`db4`).
- [x] Implement multilevel DWT and inverse DWT.
- [x] Demonstrate soft-thresholding reconstruction on a synthetic ECG-like signal.
- [ ] Integrate PTB-XL and patient-disjoint evaluation.
- [ ] Complete PCA projection and reconstruction on real ECG data.
- [ ] Implement matched-budget wavelet coefficient selection.
- [ ] Adapt wavelet decomposition to 1,000-sample leads (the current implementation requires even lengths at each decomposition step).
- [ ] Evaluate diagnostic classification, reconstruction error, runtime and peak memory.
- [ ] Analyze low-dimensional ECG geometry and compare methods.

## Authors

- Marta Sumyk
- Roman Piznak
- Andrii Vandzhura

