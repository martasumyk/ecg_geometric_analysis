<h1 align="center">Geometric Analysis of Cardiac Diseases: Dimensionality Reduction of ECG Signals</h1>

<p align="center">
  <strong>Authors:</strong>
  Marta Sumyk, Roman Piznak, Andrii Vandzhura
</p>

<p align="center">
  <a href="https://apps.ucu.edu.ua/en/">Faculty of Applied Sciences</a>,
  <a href="https://ucu.edu.ua/en/">Ukrainian Catholic University</a>
</p>

<p align="center">Linear Algebra · MSc in Data Science · Autumn 2026</p>

This repository contains the implementation and experiments accompanying our Linear Algebra course project. We investigate whether compact representations of electrocardiogram (ECG) signals can preserve diagnostically relevant information while reducing dimensionality, comparing randomized PCA and discrete wavelet transforms on PTB-XL.

## Table of Contents

- [Overview](#overview)
  - [Research Questions](#research-questions)
  - [Contributions](#contributions)
- [Repository Structure](#repository-structure)
- [Installation & Quick Start](#installation--quick-start)
- [Data](#data)
- [Methods](#methods)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Computational Complexity](#computational-complexity)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [References](#references)

## Overview

A standard 12-lead ECG sampled at 100 Hz over ten seconds contains 12,000 measurements. Much of this information is correlated across leads and repeated cardiac cycles. We investigate how this structure can be exploited by linear algebra to construct lower-dimensional representations. Rather than relying exclusively on whole recordings, we extract and align individual PQRST complexes around detected R peaks, comparing median-beat and multiple-beat representations.

### Research Questions

- **RQ1:** How does R-peak alignment affect the compressibility of ECG signals compared with whole recordings?
- **RQ2:** How do randomized PCA and Daubechies wavelets compare in reconstruction fidelity at matched coefficient budgets?
- **RQ3:** How much diagnostic information is preserved after dimensionality reduction?
- **RQ4:** What are the computational trade-offs and numerical limitations of the two approaches?

### Contributions

- **Custom linear algebra implementations:** randomized SVD with oversampling and power iterations, and forward/inverse Daubechies wavelet transforms.
- **ECG complex extraction:** R-peak detection, synchronized 12-lead alignment, baseline correction, and median-beat aggregation.
- **Matched-budget evaluation:** PCA, adaptive wavelet compression, fixed wavelet masks, and wavelet denoising followed by PCA.
- **Patient-disjoint evaluation:** reconstruction and record-level multi-label classification on held-out PTB-XL patients.

## Repository Structure

```text
.
├── prototype.ipynb             # Custom RSVD, PCA, DWT and synthetic validation
├── ptb_xl.ipynb                # PTB-XL data notebook
├── PTB_XL_EDA-3.ipynb           # Exploratory data analysis
├── complexes_experiments.ipynb # Beat extraction and main experiments
└── README.md                   # Project documentation
```

## Installation & Quick Start

Python 3.10 or newer is required. From the repository root:

```bash
git clone https://github.com/martasumyk/ecg_geometric_analysis.git
cd ecg_geometric_analysis
python -m pip install numpy pandas plotly jupyter nbconvert wfdb scikit-learn tqdm
jupyter notebook
```

Run `prototype.ipynb` for synthetic validation without downloading external data. For the real-data experiments, download PTB-XL as described below and execute `complexes_experiments.ipynb` in order. The notebooks use dense arrays and full-recording experiments may require substantial RAM.

## Data

We use [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), a publicly available clinical ECG dataset.

| Property | Value |
|---|---:|
| Loaded recordings | 21,799 |
| Successfully processed recordings | 21,797 |
| Leads | 12 |
| Recording duration | 10 s |
| Sampling frequency | 100 Hz |
| Samples per lead | 1,000 |
| Features per recording | 12,000 |
| Samples per aligned beat per lead | 72 |
| Features per beat | 864 |
| Median beats | 21,797 |
| Individual beats (maximum 8 per record) | 174,037 |

The five diagnostic superclasses are NORM (normal ECG), MI (myocardial infarction), STTC (ST/T changes), CD (conduction disturbance), and HYP (hypertrophy). Labels are multi-label rather than mutually exclusive.

### Downloading the dataset

Download the 100 Hz recordings and metadata from PhysioNet and arrange them as follows:

```text
data/
├── ptbxl_database.csv
├── scp_statements.csv
└── records100/
```

Keep the dataset outside version control. The main notebook uses PTB-XL folds 1–8 for training, 9 for validation and 10 for testing. The loaded metadata contains 17,418 training, 2,183 validation and 2,198 test recordings, with no patient overlap across splits.

### ECG complex extraction

R peaks are detected using WFDB XQRS on lead II, with lead V5 as a fallback. For each valid R peak, we extract a synchronized window from all 12 leads, from −0.24 s to +0.48 s (right endpoint excluded). We subtract the median PR-segment baseline per lead and concatenate the resulting samples.

The full-recording matrix is $X\in\mathbb{R}^{21799\times12000}$. The resulting beat matrices are $B_{\mathrm{med}}\in\mathbb{R}^{21797\times864}$ and $B_{\mathrm{all}}\in\mathbb{R}^{174037\times864}$. The median representation aggregates all valid beats of a recording; the individual representation retains at most eight beats per recording.

## Methods

### Principal Component Analysis via Randomized SVD

Given a training matrix $B$ and its column mean $\mu$, we center the matrix and compute an approximate truncated SVD:

$$A=B-\mathbf{1}\mu^\top,\qquad A\approx U_k\Sigma_kV_k^\top.$$

The compact representation and reconstruction are

$$Z=AV_k,\qquad \widehat B=ZV_k^\top+\mathbf{1}\mu^\top.$$

Our implementation constructs a Gaussian sketch $Y=A\Omega$, computes an orthonormal basis $Q$ with QR, optionally applies power iterations, and factors the smaller matrix $Q^\top A$. NumPy provides matrix multiplication, QR and reduced SVD kernels, while the randomized algorithm is implemented explicitly. Main experiments use oversampling 10, two power iterations and seed 0.

### Discrete Wavelet Transform

DWT represents local signal variations at multiple scales. Our implementation uses Daubechies filters (`db1`–`db4`), with high-pass coefficients obtained via the quadrature mirror relation:

$$g_j=(-1)^j h_{L-1-j}.$$

We implement periodic filtering, downsampling, recursive decomposition and inverse overlap-add. The main experiment uses three levels of `db4` independently on each lead. For a 72-sample lead, the transform is represented by an orthogonal matrix $W_1\in\mathbb{R}^{72\times72}$ constructed using our own transform.

We evaluate three variants:

- **DWT top-q:** retain the largest-magnitude coefficients of each beat for reconstruction.
- **DWT fixed training mask:** retain coefficient positions with highest mean squared training coefficient values, enabling consistent classifier inputs.
- **DWT denoise → PCA:** soft-threshold detail coefficients before fitting PCA.

## Experimental Setup

| Retention | Beat coefficients | Whole-recording coefficients |
|---|---:|---:|
| 5% | 43 | 600 |
| 10% | 86 | 1,200 |
| 20% | 173 | 2,400 |
| 100% | 864 | 12,000 |

These budgets measure retained scalar coefficients, not actual encoded storage. Adaptive wavelet indices and shared PCA bases introduce overhead.

The reconstruction metric is the relative Frobenius error:

$$E_{\mathrm{rec}}=\frac{\|B-\widehat B\|_F}{\|B\|_F}.$$

Reconstructed signal energy is $1-E_{\mathrm{rec}}^2$. Classification uses one class-balanced logistic regression per superclass and reports record-level macro-AUROC and macro-F1 (threshold 0.5). For the multiple-beat representation, predicted probabilities are averaged by recording. PCA means and bases, fixed masks, standardization and classifiers are fitted on training data only. Adaptive top-q is evaluated for reconstruction only.

## Results

### Compressibility of aligned beats

At an equal budget of 43 PCA coefficients, median beats preserve 95.5% of test signal energy, compared with 22.7% for whole recordings. The following table reports reconstructed test signal energy (%) from Section 7 of the main notebook.

| Representation | Method | 5% | 10% | 20% |
|---|---|---:|---:|---:|
| Whole recording | PCA | 76.1 | 89.4 | 96.5 |
| Whole recording | DWT top-q | 84.2 | 94.4 | 99.2 |
| Median beat | PCA | 95.5 | 98.4 | 99.6 |
| Median beat | DWT top-q | 84.0 | 94.4 | 99.1 |
| All beats | PCA | 91.7 | 96.8 | 99.2 |
| All beats | DWT top-q | 83.5 | 94.1 | 98.9 |

### Reconstruction and diagnostic classification

Median-beat results on the held-out test split:

| Method | Error 5% | Error 10% | Error 20% | F1 5% | F1 10% | F1 20% |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.213 | 0.128 | 0.066 | 0.599 | 0.611 | 0.619 |
| DWT top-q | 0.400 | 0.237 | 0.095 | — | — | — |
| DWT fixed mask | 0.577 | 0.415 | 0.235 | 0.582 | 0.596 | 0.612 |
| DWT denoise → PCA | 0.215 | 0.133 | 0.079 | 0.598 | 0.611 | 0.616 |

The uncompressed median-beat baseline achieves macro-F1 0.601 and macro-AUROC 0.820. At 20% retention, PCA achieves macro-F1 0.619 and macro-AUROC 0.838. The uncompressed all-beats baseline achieves macro-F1 0.630; all-beats PCA achieves 0.625 at 20% retention, with relative reconstruction error 0.090. The majority-label baseline achieves macro-F1 0.123.

These results suggest that aligned complexes are highly compressible and that PCA preserves substantial diagnostic information. The improvement over the uncompressed median-beat baseline is an observed result, not a demonstrated statistically significant improvement.

### Numerical correctness

| Check | Observed value |
|---|---:|
| Single-lead DWT orthogonality residual | $1.11\times10^{-13}$ |
| DWT full-coefficient relative reconstruction error | $1.70\times10^{-7}$ |
| PCA full-component relative reconstruction error | $2.15\times10^{-8}$ |
| Maximum RSVD singular-value discrepancy normalized by largest exact singular value (k=43) | 0.00324 |

## Computational Complexity

Let $m$ denote the number of rows, $d$ the feature dimension, $k$ the target rank, $\ell$ the sketch dimension, $t$ the number of power iterations, $w$ the samples per lead and $L$ the filter length.

| Method | Time complexity |
|---|---|
| Full SVD | $O(md\min(m,d))$ |
| Randomized SVD | $O((t+1)md\ell+(t+1)(m+d)\ell^2)$ |
| Direct multilevel DWT | $O(mdL)$ |
| Dense per-lead DWT used in main experiments | $O(mdw)$ |

The direct transform is linear in signal length for fixed filter length. The batched implementation instead uses dense per-lead matrices for efficient vectorized execution. Coefficient selection and classifier training add further costs.

Recorded single-run timings:

| Representation | Training rows | PCA fit (s) | DWT train + test (s) | Denoising + PCA fit (s) |
|---|---:|---:|---:|---:|
| Median beat | 17,417 | 0.554 | 0.010 | 0.813 |
| All beats | 139,066 | 7.804 | 0.306 | 12.465 |

The timed operations differ and are not a complete end-to-end speed comparison. These values are hardware-dependent single-run measurements.

## Reproducibility

Run notebooks from the repository root. The main experiment is self-contained given the local dataset.

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output complexes_experiments.executed.ipynb complexes_experiments.ipynb
```

| Result or figure | Notebook and section |
|---|---|
| Synthetic RSVD and wavelet validation | `prototype.ipynb` |
| Dataset statistics and R-peak extraction | `complexes_experiments.ipynb`, Sections 1–2 |
| Detected peaks and class-average beats | Section 3 |
| Centered test energy captured by PCA | Section 4 |
| Orthogonality, reconstruction and NumPy SVD checks | Section 5 |
| Reconstruction, classification and timing tables | Section 6 |
| Cumulative reconstructed energy comparison | Section 7 |
| Original vs. reconstructed ECG complexes | Section 8 |

For PDF export of Plotly figures, install a compatible version of Kaleido (`python -m pip install kaleido`) and use `fig.write_image("energy_comparison.pdf")` immediately after the Section 7 plot, and `fig.write_image("beat_reconstruction.pdf")` after the Section 8 plot. Recent Kaleido versions may also require Chrome.

## Limitations

- Beat alignment may discard rhythm-level information relevant to diagnosis.
- Multiple beats from one patient are correlated; evaluation therefore remains patient-disjoint and record-level.
- Reconstruction fidelity does not guarantee diagnostic or clinical utility.
- Adaptive coefficient indices and learned PCA bases introduce storage overhead.
- Repeated runtime measurements, peak-memory benchmarks, empirical conditioning and scalability limits, and a direct wavelet-library comparison remain to be completed.
- Results are based on the saved notebook execution; statistical uncertainty across repeated runs has not yet been established.

## References

- Wagner et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data. [DOI](https://doi.org/10.1038/s41597-020-0495-6).
- Halko, Martinsson & Tropp (2011). *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions*. SIAM Review. [DOI](https://doi.org/10.1137/090771806).
- Mallat (1989). *A Theory for Multiresolution Signal Decomposition: The Wavelet Representation*. IEEE TPAMI. [DOI](https://doi.org/10.1109/34.192463).
- Software: [NumPy](https://numpy.org/), [WFDB](https://wfdb.readthedocs.io/), [scikit-learn](https://scikit-learn.org/), [Plotly](https://plotly.com/python/), [pandas](https://pandas.pydata.org/).
