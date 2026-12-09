# Handcrafted window features inside the brain-age model

This document describes the experiment **P4F_L1, fold 0**: the phased attention-MIL brain-age model P4_L1
trained with a second input per 10 s window, a vector of 4,028 handcrafted EEG features
(`mil.window_features=handcrafted`). It gives every feature as the formula the code computes, how the
features are standardised and projected, where they enter the model, how the model was trained, how much
the trained model relies on each feature block, and the result against P4_L1 fold 0. Two further
inputs were tested and not adopted: re-centring the features on the scored cohort at evaluation
(Section 12) and the embeddings of a frozen REVE encoder as one more feature (Section 13).

Everything else is P4_L1 fold 0 unchanged: the same cohort (`tuh_heedb_v1`, compact copy), the same
`cv_split.json` fold 0 (train 76,434 / validation 19,071 / test 7,612 recordings), the same recipe and the
same evaluation. The only change is the feature branch.

Code: `labram/layers/window_features.py` (features, projection), `labram/train/train_mil.py`
(`attach_mil`, `fit_window_features`), `labram/models/bag_forward.py` (`join_window_features`, `forward_bag`),
`scripts/window_feature_usage.py` (Section 10), `scripts/window_feature_figures.py` (the example
figures of Sections 2–7). Feature study that chose the blocks: `scripts/feature_stack.py`.

## 1. Overview

The features are computed from the model's own input window, so training, validation, test and every
external cohort see exactly the same definition. Up to the standardised vector they are **fixed**: no
parameter of Sections 2–6 is learned, and no gradient flows into them. Two things are fitted once, on
12,800 training windows before training starts, and stored in the checkpoint: the tangent-space
reference matrices (Eq. (5.4)) and the standardisation (Eq. (7.3)). Only the projection to 64 numbers
(Eq. (7.4)) is trained with the rest of the model. The 64 numbers are joined to the window's class token,
and the joined vector is what the attention scores read, what the pool averages and what the head
predicts from (Figure 1.1).

### Figure 1.1. Where the features enter the model

One 10 s window of 19 channels goes two ways: through the LaBraM encoder to its 200-dimensional class
token $c$, and through the fixed feature extractor (Sections 2–6), the standardisation (7.2) and the
trained projection (7.4) to 64 numbers $e$. Their concatenation $h$ (8.1) feeds the attention score (8.3),
the pooled recording vector (8.5) and the linear age head (8.6).

![Figure 1.1](figures/window_features/pipeline.png)

### Table 1.1. The feature vector of one window

The blocks in the order of the vector; the columns give the count and where each block is defined.

| Block | Per | Count | Defined in |
|---|---|---|---|
| Spectral: band powers, ratios, edge frequency, entropy, alpha peak, 1/f fit | channel × 17 | 323 | Section 4.1 |
| Log power in 1 Hz bins, 1–45 Hz | channel × 44 | 836 | Section 4.2 |
| Time domain: activity, line length, moments, Hjorth, zero crossings | channel × 7 | 133 | Section 4.3 |
| Band covariances in the Riemannian tangent space | 6 bands × 171 | 1,026 | Section 5 |
| Connectivity: imaginary coherence and coherence per channel pair | 5 bands × 2 × 171 | 1,710 | Section 6 |
| **Total** | | **4,028** | Eq. (7.1) |

The blocks are the best choice per question of the recording-level feature study on the same fold:
10 s windows rather than 30 or 60 s; band covariances (all clean windows did as well as the calmest
third); connectivity per 10 s window; and an attention weighting of the windows as the best summary. Inside the model the per-recording summary is the attention
pool (8.5), which is why the features are computed per window here.

**Example data in the figures.** Figures 2.1–7.3 show the features on real EEG from the Dortmund Vital
Study (OpenNeuro ds005385, CC0 public domain), a healthy test-only cohort the model never trained on; the
clinical cohorts (Temple, Harvard) and TDBRAIN may not be shown recording by recording in this public
repository. Two people are shown: **person A**, 20 years, the median of the 70 people aged 25 or younger
in posterior relative alpha power (4.4), and **person B**, 70 years, the same for the 14 people aged 70 or
older. For each, one 10 s window of the eyes-closed and one of the eyes-open run recorded at the start of
session 1: the clean window (no sample beyond 800 µV, no channel with SD below 0.5 µV) with the smallest peak-to-peak
amplitude, i.e. the one with the fewest eye and muscle artifacts. The features are computed by the
model's own module with the trained checkpoint's references, standardisation and projection. The age
panels use all 604 people with all 19 channels, one value per person: the median over the clean windows
of the person's eyes-closed run.

## 2. Input window and reference

A window is 10 s of the 19 scalp channels FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6,
FZ, CZ, PZ (A1, A2, T1, T2 are dropped by `data.drop_channels`) at $f_s = 200$ Hz, $L = 2000$ samples.
The model input is in units of 100 µV, so the branch first returns to µV:

$$ x_c(t) = 100\,\tilde{x}_c(t), \qquad c = 1,\ldots,19,\quad t = 0,\ldots,L-1 \tag{2.1} $$

where $\tilde{x}$ is the model input and $x$ is in µV. A channel a recording lacks is stored as zeros;
the present channels are

$$ \mathcal{P} = \{\, c : \max_t |x_c(t)| > 0 \,\} \tag{2.2} $$

and the common average reference is taken over them only, absent channels staying zero:

$$ x'_c(t) = \mathbf{1}[c \in \mathcal{P}] \left( x_c(t) - \frac{1}{|\mathcal{P}|} \sum_{c' \in \mathcal{P}} x_{c'}(t) \right) \tag{2.3} $$

(`HandcraftedWindowFeatures._spectra`). An absent channel gives constant feature values (for example
$\log_{10}\varepsilon$ for its log powers), which the standardisation (7.2) maps far from the training
mean and clips at $\pm 6$; its zero rows in the covariances are kept positive definite by the shrinkage
(5.3).

### Figure 2.1. The four example windows

The referenced signal $x'$ (2.3) of all 19 channels, 10 s, in µV (traces 60 µV apart; red bar 50 µV).
(a) person A, eyes closed; (b) person A, eyes open; (c) person B, eyes closed; (d) person B, eyes open.

![Figure 2.1](figures/window_features/eeg_examples.png)

With the eyes closed both people show the posterior alpha rhythm, the regular 8–12 Hz waves at
O1, O2, P4, T5 and T6 (Figure 2.1(a), (c)); opening the eyes suppresses it (Figure 2.1(b), (d)), and the
eyes-open windows carry fast muscle activity at the frontal and temporal channels. These differences are
what the features of Sections 4–6 turn into numbers.

## 3. Spectral estimate

All spectral, covariance and connectivity features come from one Welch cross-spectral matrix per window:
segments of $N = 400$ samples (2 s) with 50 % overlap, so $S = 9$ segments per window. Segment $s$ of
channel $c$, mean removed, times a periodic Hann window $w$:

$$ u_{c,s}(n) = w(n) \left( x'_c(200s + n) - \bar{x}'_{c,s} \right), \qquad w(n) = \frac{1}{2}\left(1 - \cos\frac{2\pi n}{N}\right), \quad n = 0,\ldots,N-1 \tag{3.1} $$

where $\bar{x}'_{c,s}$ is the segment mean. Its discrete Fourier transform at $f_k = k f_s / N$
(0.5 Hz steps), kept for $1 \le f_k < 45$ Hz, i.e. $F = 88$ frequencies:

$$ U_{c,s}(f_k) = \sum_{n=0}^{N-1} u_{c,s}(n)\, e^{-2\pi i k n / N} \tag{3.2} $$

The cross-spectral density between channels $i$ and $j$ (µV²/Hz, one-sided):

$$ S_{ij}(f) = \frac{2}{f_s \sum_n w(n)^2 \, S} \sum_{s=1}^{S} U_{i,s}(f)\, \overline{U_{j,s}(f)} \tag{3.3} $$

and the power spectral density of channel $c$ is its diagonal:

$$ P_c(f) = \mathrm{Re}\, S_{cc}(f) \tag{3.4} $$

Band sums below use $\Delta f = 0.5$ Hz and half-open bands $[a, b)$ over these 88 frequencies.

### Figure 3.1. Power spectra of the example windows

(a) PSD (3.4) at O1 of the four windows of Figure 2.1, µV²/Hz on a log scale; (b) log10 PSD of all 19
channels of person A's eyes-closed window.

![Figure 3.1](figures/window_features/spectra.png)

The alpha rhythm is a peak in the spectrum: at 11.5 Hz for person A and at 8.5 Hz for person B with the
eyes closed (Figure 3.1(a)), and largely gone with the eyes open. In person A's eyes-closed window the
peak sits on the posterior channels (Figure 3.1(b)).

## 4. Per-channel features (68 per channel, 1,292)

Computed for each of the 19 channels (`HandcraftedWindowFeatures._core`); the vector holds them
channel-major (channel 1's 68 values, then channel 2's, …). $\varepsilon = 10^{-12}$ throughout.

### Table 4.1. The 68 features of one channel

Index within the channel's 68, name, unit and defining equation.

| Index | Feature | Unit | Eq. |
|---|---|---|---|
| 1–5 | $\log_{10}$ absolute power, delta / theta / alpha / beta / gamma | log10 µV² | (4.3) |
| 6–10 | relative power, same bands | fraction | (4.4) |
| 11 | $\log_{10}$ theta / alpha | – | (4.5) |
| 12 | $\log_{10}$ (delta + theta) / (alpha + beta) | – | (4.6) |
| 13 | spectral edge frequency 95 % | Hz | (4.8) |
| 14 | spectral entropy | 0–1 | (4.9) |
| 15 | peak alpha frequency | Hz | (4.10) |
| 16 | aperiodic (1/f) exponent | – | (4.12) |
| 17 | aperiodic offset | log10 µV²/Hz | (4.12) |
| 18–61 | $\log_{10}$ power in 1 Hz bins $[1,2), \ldots, [44,45)$ | log10 µV² | (4.13) |
| 62 | $\log_{10}$ activity (variance) | log10 µV² | (4.15) |
| 63 | $\log_{10}$ line length | log10 µV | (4.15) |
| 64 | skewness | – | (4.16) |
| 65 | excess kurtosis | – | (4.16) |
| 66 | Hjorth mobility | – | (4.17) |
| 67 | Hjorth complexity | – | (4.17) |
| 68 | zero-crossing rate | per sample | (4.18) |

### 4.1 Spectral (17)

Bands $b \in$ {delta [1, 4), theta [4, 8), alpha [8, 13), beta [13, 30), gamma [30, 45)} Hz. Band power
and total power (µV²):

$$ B_c(b) = \Delta f \sum_{f \in b} P_c(f) \tag{4.1} $$

$$ T_c = \Delta f \sum_{1 \le f < 45} P_c(f) + \varepsilon \tag{4.2} $$

$$ \mathrm{abs}_c(b) = \log_{10}\left( B_c(b) + \varepsilon \right) \tag{4.3} $$

$$ \mathrm{rel}_c(b) = B_c(b) / T_c \tag{4.4} $$

With $\delta, \theta, \alpha, \beta$ the band powers (4.1) plus $\varepsilon$:

$$ r_1 = \log_{10}(\theta / \alpha) \tag{4.5} $$

$$ r_2 = \log_{10}\left( (\delta + \theta) / (\alpha + \beta) \right) \tag{4.6} $$

The normalised spectrum over the 88 frequencies:

$$ p_c(f) = P_c(f) \Big/ \left( \sum_{f'} P_c(f') + \varepsilon \right) \tag{4.7} $$

$$ \mathrm{SEF95}_c = \min \{\, f_k : \sum_{f \le f_k} p_c(f) \ge 0.95 \,\} \tag{4.8} $$

$$ H_c = -\frac{1}{\ln F} \sum_f p_c(f) \ln\left( p_c(f) + \varepsilon \right) \tag{4.9} $$

The peak alpha frequency is the highest point of the spectrum between 6 and 14 Hz:

$$ \mathrm{PAF}_c = \mathrm{argmax}_{6 \le f \le 14}\; P_c(f) \tag{4.10} $$

The aperiodic (1/f) fit is an ordinary least-squares line of log power on log frequency over
$\mathcal{F} = [2, 40]$ Hz without $[7, 14]$ Hz (the alpha peak left out):

$$ \log_{10}\left( P_c(f) + \varepsilon \right) \approx a_c + \beta_c \log_{10} f, \qquad f \in \mathcal{F} \tag{4.11} $$

$$ \chi_c = -\beta_c, \qquad \mathrm{offset}_c = a_c \tag{4.12} $$

### Figure 4.1. The spectral features on one channel

(a) Person A's eyes-closed spectrum at O1 on log-log axes with the five bands, the 1/f fit (4.11), the
peak alpha frequency (4.10) and the 95 % spectral edge frequency (4.8); (b) relative band power (4.4) at
O1 of the four windows.

![Figure 4.1](figures/window_features/spectral_features.png)

Each number of Section 4.1 is one reading of this curve. For person A with the eyes closed: peak alpha
frequency 11.5 Hz, 1/f exponent 1.34, edge frequency 18 Hz; for person B with the eyes closed: 8.5 Hz,
0.82 and 31.5 Hz, a slower alpha peak on a flatter spectrum. Relative alpha power is 0.47 for both with
the eyes closed and falls to 0.25 (A) and 0.15 (B) with the eyes open (Figure 4.1(b)), which is why the
alpha features also carry the eye state of a window.

### 4.2 Spectrum in 1 Hz bins (44)

$$ \mathrm{bin}_c(e) = \log_{10}\left( \Delta f \sum_{e \le f < e+1} P_c(f) + \varepsilon \right), \qquad e = 1, \ldots, 44 \tag{4.13} $$

Each bin holds two frequencies ($e$ and $e + 0.5$ Hz).

### Figure 4.2. The 1 Hz bins of all channels

(a) The 44 bins (4.13) of the 19 channels of person A's eyes-closed window, log10 µV²; (b) person B minus
person A, both eyes closed, difference of log10 power (red: more power in person B).

![Figure 4.2](figures/window_features/bins.png)

The bins are the spectrum of every channel at 1 Hz resolution (Figure 4.2(a)). Against person A,
person B has more power at 8–10 Hz on nearly every channel and less at 11–15 Hz at O1, O2, T5 and T6:
the alpha peak has moved to a lower frequency. Person B also has more power above 30 Hz at the
occipital and posterior temporal channels (Figure 4.2(b)).

### 4.3 Time domain (7)

On the 1–45 Hz part of the whole window: the FFT of the referenced 2000-sample window (not the 2 s
segments of (3.1)), zeroed outside 1–45 Hz, transformed back:

$$ x^{b}_c = \mathcal{F}^{-1}\left[ \mathcal{F}[x'_c] \cdot \mathbf{1}[1 \le |f| \le 45] \right] \tag{4.14} $$

With $\mathrm{Var}$ the population variance over the window, $\Delta$ the first difference and
$v_0 = \mathrm{Var}(x^b_c) + \varepsilon$, $v_1 = \mathrm{Var}(\Delta x^b_c) + \varepsilon$,
$v_2 = \mathrm{Var}(\Delta^2 x^b_c) + \varepsilon$:

$$ \mathrm{activity}_c = \log_{10} v_0, \qquad \mathrm{linelength}_c = \log_{10}\left( \mathrm{mean}_t\, |\Delta x^b_c(t)| + \varepsilon \right) \tag{4.15} $$

$$ \mathrm{skew}_c = \mathrm{mean}_t\, z_c(t)^3, \qquad \mathrm{kurt}_c = \mathrm{mean}_t\, z_c(t)^4 - 3, \qquad z_c = \frac{x^b_c - \bar{x}^b_c}{\sigma_c + \varepsilon} \tag{4.16} $$

where $\sigma_c$ is the population standard deviation of $x^b_c$.

$$ \mathrm{mobility}_c = \sqrt{v_1 / v_0}, \qquad \mathrm{complexity}_c = \sqrt{v_2 / v_1} \,/\, \mathrm{mobility}_c \tag{4.17} $$

$$ \mathrm{ZCR}_c = \frac{1}{L-1} \sum_{t=1}^{L-1} \mathbf{1}\left[ \mathrm{sign}\, z_c(t) \ne \mathrm{sign}\, z_c(t-1) \right] \tag{4.18} $$

### Figure 4.3. The time-domain features

(a) The first 2 s of person A's eyes-closed window at O1: the referenced signal (2.3) and its 1–45 Hz
part (4.14), µV; (b) the seven time-domain features (4.15)–(4.18) at O1 of the four windows, as
standardised values (7.2), i.e. in standard deviations of the training windows.

![Figure 4.3](figures/window_features/time_domain.png)

The time-domain features describe the shape of the band-limited trace (Figure 4.3(a)). With the eyes
open the signal crosses zero more often and its frequency content shifts up: zero-crossing rate and
Hjorth mobility rise for both people, most for person B (Figure 4.3(b)).

### 4.4 How the per-channel features change with age

Across people, the association of a feature with age is measured by the Spearman correlation, the
Pearson correlation of the ranks (`pandas` `corr(method="spearman")`):

$$ \rho = \mathrm{corr}\left( \mathrm{rank}(v_1, \ldots, v_n),\; \mathrm{rank}(\mathrm{age}_1, \ldots, \mathrm{age}_n) \right) \tag{4.19} $$

where $v_i$ is person $i$'s feature value (the median over the clean windows of the eyes-closed run).

### Figure 4.4. Four spectral features against age

One point per person, 604 people of the Dortmund Vital Study, eyes closed, with $\rho$ (4.19):
(a) peak alpha frequency (4.10), mean of the posterior channels O1, O2, P3, P4, PZ, T5, T6; (b) 1/f
exponent (4.12), mean of all channels; (c) relative alpha power (4.4), posterior mean; (d) log10
theta / alpha (4.5), mean of all channels.

![Figure 4.4](figures/window_features/features_vs_age.png)

Every one of these follows age only weakly ($|\rho|$ 0.10–0.34, Figure 4.4): the peak alpha frequency
slows (−0.21), the spectrum flattens (1/f exponent −0.34) and relative alpha falls (−0.20). No single
feature predicts age; the model combines thousands of them with the class token.

## 5. Band covariances in the tangent space (1,026)

Spatial structure: the covariance between channels in six bands, mapped to a flat space where linear
models apply (`_cov`, `_tangent`, `riemann_mean`; computed in float64).

Filter bank $b \in$ {delta [1, 4), theta [4, 8), alpha [8, 13), beta-low [13, 20), beta-high [20, 30),
gamma [30, 45)} Hz. The band covariance (19 × 19, µV²) is the real part of the cross-spectrum (3.3)
summed over the band:

$$ C_b = \Delta f \sum_{f \in b} \mathrm{Re}\, S(f) \tag{5.1} $$

The common average reference (2.3) makes $C_b$ rank 18 at most. It is therefore expressed on an
orthonormal basis $Q \in \mathbb{R}^{19 \times 18}$ of the vectors orthogonal to $\mathbf{1}$ (the first 18
columns of the QR factor of $I - \mathbf{1}\mathbf{1}^\top / 19$), and lightly shrunk towards a multiple
of the identity so it is always positive definite ($\gamma = 10^{-3}$):

$$ \tilde{C}_b = Q^\top C_b\, Q \tag{5.2} $$

$$ \hat{C}_b = (1 - \gamma)\, \tilde{C}_b + \gamma\, \frac{\mathrm{tr}\, \tilde{C}_b}{18}\, I \tag{5.3} $$

**Reference.** Per band, the affine-invariant (Karcher) mean $R_b$ of $\hat{C}_b$ over $M$ = 4,000
windows drawn (seed 0) from the 12,800 fit windows, by the fixed-point iteration started at the
arithmetic mean and stopped when the norm of the mean log is below $10^{-8}$ (at most 50 steps):

$$ R \leftarrow R^{1/2} \exp\left( \frac{1}{M} \sum_{m=1}^{M} \log\left( R^{-1/2} \hat{C}_{b,m} R^{-1/2} \right) \right) R^{1/2} \tag{5.4} $$

with $\log$, $\exp$ and powers of a symmetric matrix taken on its eigenvalues (eigenvalues clamped at
$10^{-12}$). $R_b^{-1/2}$ is stored in the checkpoint (`whiten`).

**Tangent vector.** The window's matrix, whitened by the reference and mapped by the matrix logarithm:

$$ T_b = \log\left( R_b^{-1/2}\, \hat{C}_b\, R_b^{-1/2} \right) \tag{5.5} $$

and vectorised as its upper triangle including the diagonal, off-diagonal entries times $\sqrt{2}$ (so the
Euclidean norm of the vector equals the Frobenius norm of $T_b$), $18 \cdot 19 / 2 = 171$ values per band:

$$ \tau_b = \left( T_{b,ii} \right)_{i} \cup \left( \sqrt{2}\, T_{b,ij} \right)_{i<j} \in \mathbb{R}^{171} \tag{5.6} $$

The vector holds the six bands in filter-bank order, $6 \times 171 = 1{,}026$ values. At the reference
($\hat{C}_b = R_b$) the tangent vector is zero, so each value measures how the window's spatial
covariance in a band departs from the typical training window, invariant to an invertible mixing of the
channels that is common to the window and the reference.

The distance of a window from the training reference in band $b$ is the norm of its tangent matrix
(the affine-invariant Riemannian distance between $\hat{C}_b$ and $R_b$):

$$ d_b = \left\| T_b \right\|_F = \sqrt{ \sum_{i,j} T_{b,ij}^2 } \tag{5.7} $$

### Figure 5.1. A band covariance and its tangent matrix

(a) The alpha-band covariance $C_b$ (5.1) of person A's eyes-closed window, µV², channels in the order
of Section 2; (b) its tangent matrix $T_b$ (5.5) at the trained reference, in the 18 basis directions of
(5.2) (log ratio to the reference; red above it, blue below).

![Figure 5.1](figures/window_features/covariance.png)

The covariance shows the alpha rhythm as a spatial pattern: strong, positively coupled posterior
channels (O1, O2, P4, T5, T6) and frontal channels weakly against them after the average reference
(Figure 5.1(a)). The tangent matrix says how this pattern differs from the typical training window
(Figure 5.1(b)); its 171 upper-triangle values (5.6) are what the model receives.

### Figure 5.2. Distance from the training reference

(a) Distance $d_b$ (5.7) per band of the four example windows; (b) alpha-band distance against age, one
point per person (median over the person's eyes-closed windows), with $\rho$ (4.19).

![Figure 5.2](figures/window_features/tangent_norms.png)

Opening the eyes moves the window towards the reference in the alpha band (person A: 5.7 to 3.7) and
away from it at 20–45 Hz (person A: 3.7 to 7.9 in high beta), the muscle activity of Figure 2.1(b): the
training reference, an average of clinical windows, has less alpha than a healthy eyes-closed window.
Across people the alpha distance falls slightly with age ($\rho$ = −0.22, Figure 5.2(b)).

## 6. Connectivity (1,710)

Phase coupling between every pair of channels, from the same cross-spectra (`_conn`). The coherency of
channels $i$ and $j$ (complex, dimensionless):

$$ K_{ij}(f) = \frac{S_{ij}(f)}{\sqrt{P_i(f)\, P_j(f) + \varepsilon}} \tag{6.1} $$

For the 171 pairs $i < j$ and the five bands of Section 4.1, with $n_b$ the number of frequencies in
band $b$:

$$ \mathrm{iCOH}_{ij}(b) = \left| \frac{1}{n_b} \sum_{f \in b} \mathrm{Im}\, K_{ij}(f) \right| \tag{6.2} $$

$$ \mathrm{MSC}_{ij}(b) = \frac{1}{n_b} \sum_{f \in b} \left| K_{ij}(f) \right|^2 \tag{6.3} $$

The imaginary coherence (6.2) ignores zero-lag coupling, so it is insensitive to volume conduction and to
the common reference; the magnitude-squared coherence (6.3) keeps it. The vector holds them as band,
then kind (iCOH, MSC), then pair: $5 \times 2 \times 171 = 1{,}710$ values. With only $S = 9$ segments per
window, (6.3) is biased upwards (about $1/S$ for independent channels); the bias is about the same in
every window, so the standardisation (7.2) centres it away.

### Figure 6.1. Connectivity of one window

Alpha band, person A's eyes-closed window, all channel pairs (the diagonal is not a feature):
(a) imaginary coherence (6.2); (b) coherence (6.3).

![Figure 6.1](figures/window_features/connectivity.png)

### Figure 6.2. How connectivity changes with eye state and age

Alpha-band coherence (6.3), differences between windows: (a) person A, eyes closed minus eyes open;
(b) person B minus person A, both eyes closed (red: higher in the first).

![Figure 6.2](figures/window_features/connectivity_contrast.png)

Coherence is high between neighbouring channels that pick up the same sources, such as FP1–FP2,
F4–FZ and O2–T6 (Figure 6.1(b)). Imaginary coherence ignores that zero-lag part and picks out a
different set of pairs, those coupled with a time lag, here for example P3 with FZ, CZ and C3
(Figure 6.1(a)). Closing the eyes raises alpha coherence almost everywhere (mean over pairs 0.28 to 0.33,
Figure 6.2(a)); between the two people the differences are mixed in sign (Figure 6.2(b)).

## 7. Standardisation and projection

The raw feature vector of a window joins the three parts, non-finite values set to 0:

$$ u = \left[\, \mathrm{core}\ (1{,}292) \;;\; \tau_1, \ldots, \tau_6\ (1{,}026) \;;\; \mathrm{conn}\ (1{,}710) \,\right] \in \mathbb{R}^{4028} \tag{7.1} $$

Each feature $j$ is standardised with the mean and standard deviation of the fit windows and clipped:

$$ z_j = \mathrm{clip}\left( \frac{u_j - \mu_j}{\sigma_j},\, -6,\, 6 \right) \tag{7.2} $$

$$ \mu_j = \frac{1}{M'} \sum_{m=1}^{M'} u_{j,m}, \qquad \sigma_j = \max\left( \sqrt{\frac{1}{M'-1} \sum_{m=1}^{M'} (u_{j,m} - \mu_j)^2},\; 10^{-6} \right) \tag{7.3} $$

over the $M'$ = 12,800 fit windows: the windows of the first 50 training batches (32 bags of 8 windows
each), taken before training starts (`fit_window_features`). Only training recordings contribute; the
statistics and the references (5.4) are frozen afterwards and travel with the checkpoint, so external
cohorts are scored with the training statistics (no refit).

The projection is the only trained part of the branch ($W \in \mathbb{R}^{64 \times 4028}$,
initialised $\mathcal{N}(0, 1/4028)$, $b_e = 0$; 257,856 parameters):

$$ e = \mathrm{Dropout}_{0.1}\left( W z + b_e \right) \in \mathbb{R}^{64} \tag{7.4} $$

### Figure 7.1. The standardised feature vector of a window

All 4,028 standardised values $z$ (7.2) in the order of Table 1.1, coloured by family; the per-channel
families alternate within each channel's 68 values, and grey lines mark where the covariances and the
connectivity start. (a) Person A, eyes closed; (b) person B, eyes closed.

![Figure 7.1](figures/window_features/standardized_vector.png)

### Figure 7.2. The 64 numbers the model receives

The projection output $e$ (7.4, evaluation mode, no dropout) of the four example windows.

![Figure 7.2](figures/window_features/projection_output.png)

The model sees a window's 4,028 features (Figure 7.1) only through these 64 numbers (Figure 7.2), which
differ clearly between the four windows: between the two people and between the eye states.

### Figure 7.3. Which features follow age

Spearman $\rho$ (4.19) of every standardised feature with age across the 604 people (median over each
person's eyes-closed windows): (a) $|\rho|$ by family (box: quartiles, whiskers: range without
outliers); (b) the 15 features with the largest $|\rho|$, coloured by family.

![Figure 7.3](figures/window_features/age_correlation.png)

One at a time, the per-channel spectral (median $|\rho|$ 0.20) and time-domain (0.17) features follow
age most; the 1 Hz bins (0.08), covariances (0.07) and connectivity (0.05) much less (Figure 7.3(a)).
The strongest single features are low-frequency power at 2–6 Hz over the frontal and central midline
(FZ, CZ: $\rho$ ≈ −0.46), the 1/f offset (FZ −0.44) and relative beta power at C3 / C4 (+0.43)
(Figure 7.3(b)). The trained model nevertheless weights the covariances most (Section 10.1): what
counts there is information the class token lacks, not the strength of each feature on its own.

## 8. Integration into the model

### 8.1 The joined window vector

Let $c_k \in \mathbb{R}^{200}$ be the class-token output of the LaBraM encoder for window $k$ (as in P4)
and $e_k$ its projected features (7.4). The model's window vector is their concatenation:

$$ h_k = \left[\, c_k \;;\; e_k \,\right] \in \mathbb{R}^{264} \tag{8.1} $$

The linear age head reads $h$ (z-scored age):

$$ \hat{y}_k = w_h^\top h_k + b_h = w_c^\top c_k + w_e^\top e_k + b_h \tag{8.2} $$

where $w_c$ and $w_e$ are the head weights of the class-token and feature parts. When the branch is
attached, $w_c$ and $b_h$ are those of the head as built and $w_e$ is drawn from
$\mathcal{N}(0, \mathrm{sd}(w_c)^2)$ (`attach_mil`).

### 8.2 Attention, pool and recording prediction

P4's pool is ungated attention MIL (Ilse et al. 2018) with the score computed on $h$
(`mil.pool=gated`, `mil.gated=false`, `mil.score_input=h`; `labram/layers/bag_pool.py`). For the $K$
windows of a bag, with $V \in \mathbb{R}^{128 \times 264}$ and $w_a \in \mathbb{R}^{128}$:

$$ s_k = w_a^\top \tanh\left( V h_k + b_V \right) \tag{8.3} $$

$$ \alpha_k = \frac{\exp(s_k)}{\sum_{k'=1}^{K} \exp(s_{k'})} \tag{8.4} $$

$$ z = \sum_{k=1}^{K} \alpha_k\, \mathrm{Dropout}_{0.1}(h_k) \tag{8.5} $$

$$ \hat{y} = w_h^\top z + b_h \tag{8.6} $$

Because the head is linear, the recording prediction is the attention-weighted mean of the window
predictions (8.2), up to the dropout in training:

$$ \hat{y} = \sum_{k=1}^{K} \alpha_k\, \hat{y}_k \tag{8.7} $$

and in years, with the training-split age mean and standard deviation $m_y$ = 53.54 and $s_y$ = 19.26:

$$ \mathrm{age} = m_y + s_y\, \hat{y} \tag{8.8} $$

So the features act in three places: in **which windows count** (the score (8.3) reads $e_k$), in
**what is averaged** (8.5) and in **the prediction** (8.6). In evaluation a bag is every window of
minutes 1–6 of the recording (30 windows, after the 60 s trims; external cohorts follow their protocol
of `scripts/mil_runs/eval_p4_features.sh`).

### 8.3 Other encoders

The join (8.1) is one function for every encoder
(`labram/models/bag_forward.py::BagForwardMixin.join_window_features`), so the same branch also works
with the REVE and CBraMod encoders of `labram/models/fm_regressor.py`. With REVE the window vector is
its attention-pooled readout $r_k \in \mathbb{R}^{512}$ in place of the class token:

$$ h_k = \left[\, r_k \;;\; e_k \,\right] \in \mathbb{R}^{576} \tag{8.9} $$

The features $e_k$ are always computed from the model's input window in µV (Section 2), before an
encoder's own amplitude clip, re-reference or per-window z-score, so Sections 2–7 hold unchanged for
every encoder and a window has the same features whichever encoder reads it. Attention, pool and head
are Eqs. (8.3)–(8.8) with 576 in place of 264.

The job is `RV5F_LN_L1` of `scripts/mil_runs/submit_grid.sh` (locally
`ENCODER=reve5f scripts/mil_runs/run_local_fm.sh`): the REVE recipe `RV5_L1` with the branch of
`P4F_LN_L1` (layer norm after the projection, `mil.feature_norm=layernorm`). REVE's batch is 16
recordings, so the statistics are fitted on 100 batches (`mil.feature_fit_batches=100`), the same
12,800 windows as for LaBraM. In its first epoch the REVE encoder is frozen
(`model.encoder.probe_epochs=1`) while the projection and the head train. Not supported with
the branch: `optimizer.model_ema`, and `model.trainable_prefixes` that leave out `window_feat.`
(`labram/runs/run_finetune.py::_check_mil_supported`). Tests: `tests/test_fm_window_features.py`.

### 8.4 REVE with features on fold 0: stopped after 7 of 17 epochs

`RV5F_LN_L1` fold 0 trained on the local GPU from 6 Dec 2026 and was stopped on 7 Dec 2026 in its
eighth epoch. It did not learn as `RV5_L1` does on the same fold (Table 8.1): from the second epoch on
its validation error was 1.0–2.0 years higher, and it stopped moving after the third epoch. The run
folder and its checkpoints are kept; the run was not scored on the test cohorts.

Three values per epoch, both runs with the same recipe, fold, seed and schedule. The training loss
is the mean over the epoch's updates of the Huber loss (9.1) on z-scored age with mixup (9.4). The
validation error is the MAE (11.1) over the 19,071 recordings of the validation fold, a recording's
prediction being the mean of its windows in minutes 1–6. The gradient norm is the mean over the
epoch's updates of

$$ g = \left\lVert \nabla_{\theta}\, \mathcal{L} \right\rVert_2 \tag{8.10} $$

over all trained parameters $\theta$, measured before it is clipped at 2.0
(`labram/optim_factory.py::optimizer_update`).

### Table 8.1. REVE with and without features, fold 0, first seven epochs

Epochs as logged (0 = first; in epoch 0 the encoder is frozen). Columns: training loss (z-scored,
no unit), validation MAE in years, gradient norm (8.10). REVE: `RV5_L1`; + features: `RV5F_LN_L1`.
Source: the `log.txt` of each run.

| Epoch | Loss, REVE | Loss, + features | Val MAE, REVE | Val MAE, + features | Gradient, REVE | Gradient, + features |
|---|---|---|---|---|---|---|
| 0 | 0.27 | 0.18 | 13.04 | 10.17 | 2.54 | 2.14 |
| 1 | 0.17 | 0.14 | 8.51 | 10.01 | 5.38 | 2.26 |
| 2 | 0.15 | 0.15 | 8.54 | 9.69 | 2.68 | 1.57 |
| 3 | 0.12 | 0.15 | 8.07 | 9.70 | 2.09 | 1.03 |
| 4 | 0.11 | 0.15 | 8.33 | 9.59 | 1.63 | 0.63 |
| 5 | 0.10 | 0.15 | 8.61 | 9.62 | 1.14 | 0.40 |
| 6 | 0.09 | 0.15 | 7.60 | 9.62 | 0.69 | 0.33 |

The model with features is ahead only in epoch 0, where the encoder is frozen and the features are
the only trained input. After that its training loss stays at 0.15 while REVE's falls to 0.09, and its
gradient is a third to a half of REVE's. It under-fits rather than over-fits: on the sampled training
recordings at epoch 3 its MAE is 8.72 years against 6.46 for `RV5_L1`.

A search for a fault in the code found none. The configuration of the run equals that of `RV5_L1`
apart from the feature options of Section 8.3. The learning-rate groups are the configured ones and
those of `RV5_L1`: every encoder layer at 0.2 of the rate of the readout, head, pool and projection
(`labram/optim_factory.py`). The feature statistics, the join (8.9) and the gradient path are the code
that trains `P4F_LN_L1`, and `tests/test_fm_window_features.py` covers them for REVE. Two measurements
on the saved checkpoints (`scripts/checkpoint_drift.py`, Table 8.2) show what the run did instead.

The first asks whether the encoder was trained after its frozen epoch. For each of the 91 weight
matrices $W_j$ of the encoder, with $W_j^{0}$ the same matrix in the released weights:

$$ \kappa_j = \frac{\langle W_j, W_j^{0} \rangle}{\lVert W_j \rVert_F\, \lVert W_j^{0} \rVert_F}, \qquad \varrho_j = \frac{\lVert W_j \rVert_F}{\lVert W_j^{0} \rVert_F} \tag{8.11} $$

Both are 1 for an encoder that never moved; Table 8.2 gives their medians over $j$. The second asks
what the head reads: the L2 norms $\lVert w_c \rVert_2$ and $\lVert w_e \rVert_2$ of the two parts of
the head weights (8.2), on the encoder's values and on the feature values, and, between two
checkpoints $t_1 < t_2$ of one run, the cosine of each part:

$$ \cos\left(w^{(t_1)}, w^{(t_2)}\right) = \frac{\langle w^{(t_1)}, w^{(t_2)} \rangle}{\lVert w^{(t_1)} \rVert_2\, \lVert w^{(t_2)} \rVert_2} \tag{8.12} $$

A value near 1 means the direction the head reads has settled.

### Table 8.2. Encoder movement and head weights at saved checkpoints

One row per checkpoint; the epochs are those whose checkpoints were kept, so the two REVE runs are not
compared at the same epoch. Columns: median cosine and median norm ratio (8.11) of the encoder against
the released REVE weights (not defined for the LaBraM run); norms of the head weights on the encoder
values (512 for REVE, 200 for LaBraM) and on the 64 feature values; cosine (8.12) of each part to the
earlier checkpoint of the same run. Source: `docs/data/window_features/reve_features_checkpoints.csv`.

| Checkpoint | Encoder cosine | Encoder norm ratio | Head norm, encoder part | Head norm, feature part | Cosine to earlier, encoder part | Cosine to earlier, feature part |
|---|---|---|---|---|---|---|
| `RV5F_LN_L1`, epoch 4 | 0.988 | 0.87 | 0.04 | 0.21 | | |
| `RV5F_LN_L1`, epoch 6 | 0.980 | 0.80 | 0.09 | 0.21 | 0.63 | 0.99 |
| `RV5_L1`, epoch 9 | 0.969 | 0.77 | 0.28 | | | |
| `RV5_L1`, epoch 14 | 0.966 | 0.75 | 0.35 | | 0.81 | |
| `P4F_LN_L1` fold 0, epoch 15 | | | 0.15 | 0.14 | | |

The encoder of the run with features is not frozen (Table 8.2): from epoch 4 to epoch 6 its matrices
move further from the released ones (cosine 0.988 to 0.980, norm ratio 0.87 to 0.80), towards the
values `RV5_L1` shows at epoch 9 (0.969 and 0.77). The head, however, hardly reads it. Its weights on the 512 encoder
values have a norm of 0.04–0.09 against 0.28–0.35 in `RV5_L1`, and their direction still turns between
epochs 4 and 6 (cosine 0.63), while the weights on the 64 feature values are in place (0.99). In
`P4F_LN_L1` the two parts have the same norm (0.15 and 0.14). Weight norms are not contributions, since
the inputs differ in scale.

The reading that remains was not tested. In the frozen-encoder epoch the head learns to predict from
the features alone (validation 10.17 years against 13.04 for the frozen REVE without them, Table 8.1).
Afterwards it reads the encoder through small weights whose direction keeps changing, so the encoder's
weights move without lowering the loss. One change would test this: holding the feature branch back
during the frozen-encoder epoch, so that the head first learns to read the encoder as in `RV5_L1` and
the features join afterwards. It is not implemented. A fold-0 run would take about 45 hours on the
local GPU, with a first reading after 7 hours (the validation MAE after epoch 1, against 8.51 and
10.01 years in Table 8.1). No rerun is planned.

## 9. Training

The recipe is P4_L1's (17 epochs, AdamW, peak learning rate 2.8 × 10⁻⁴ with a 3-epoch warm-up and one
cosine schedule over all epochs, layer decay 0.65, weight decay 0.05, mixup $\mathrm{Beta}(0.4, 0.4)$,
Huber loss on z-scored age). The loss for a prediction $\hat{y}$ and target $y$, $\delta = 1$:

$$ \ell(\hat{y}, y) = \frac{1}{2}(\hat{y} - y)^2 \;\; \mathrm{if}\; |\hat{y} - y| \le \delta, \;\; \mathrm{else}\;\; \delta \left( |\hat{y} - y| - \delta / 2 \right) \tag{9.1} $$

In the joint bag epochs the bag loss is added to a per-window loss with weight $\lambda_w = 0.5$, every
window against its recording's age ($\bar{\ell}$ is the batch mean):

$$ \mathcal{L} = \bar{\ell}(\hat{y}, \tilde{y}) + \lambda_w\, \bar{\ell}(\hat{y}_k, y) \tag{9.2} $$

where bag mixup mixes the pooled vectors and the targets of two bags with $\lambda \sim \mathrm{Beta}(0.4, 0.4)$:

$$ \tilde{z} = \lambda z + (1 - \lambda) z', \qquad \tilde{y} = \lambda y + (1 - \lambda) y' \tag{9.3} $$

In the window phase mixup mixes the input signals of two windows instead, so the features (Sections
2–6) are computed from the mixed signal:

$$ \tilde{x} = \lambda x + (1 - \lambda) x', \qquad \tilde{y} = \lambda y + (1 - \lambda) y' \tag{9.4} $$

### Table 9.1. Training phases

What is trained in each phase; "×5" is the learning-rate multiplier of the pool, the head and the
feature projection (`mil.head_lr_scale`).

| Epochs | Phase | Input unit | Trained | Loss |
|---|---|---|---|---|
| 1–8 | window phase | single windows, 256 per step (8 per recording, 4 draws) | encoder, projection (7.4), head (8.2); no ×5 | Eq. (9.1) with (9.4) |
| 9 | attention only | bags of 8 windows, 32 bags per step, 2 bags per recording | pool (8.3) only, ×5; encoder, projection and head frozen | Eq. (9.1) with (9.3) |
| 10–17 | joint | same bags | everything; pool, head and projection ×5 | Eq. (9.2) with (9.3) |

The best epoch on validation MAE was epoch 16, as for P4_L1 fold 0.

## 10. How the trained model uses the features

Two diagnostics of the best checkpoint (`scripts/window_feature_usage.py`).

### 10.1 Which blocks the projection weights

Because each standardised feature (7.2) has unit variance, the weight energy of column $j$ of the
projection measures how strongly feature $j$ moves the 64 outputs:

$$ E_j = \sum_{r=1}^{64} W_{rj}^2 \tag{10.1} $$

Per block $\mathcal{B}$, its share of the total and its mean energy per feature relative to the value at
initialisation ($\mathbb{E}\, E_j = 64 / 4028$ for $W \sim \mathcal{N}(0, 1/4028)$):

$$ \mathrm{share}(\mathcal{B}) = \sum_{j \in \mathcal{B}} E_j \Big/ \sum_{j} E_j \tag{10.2} $$

$$ \rho(\mathcal{B}) = \frac{1}{|\mathcal{B}|} \sum_{j \in \mathcal{B}} E_j \Big/ \frac{64}{4028} \tag{10.3} $$

### Figure 10.1. Projection weight per feature block

Best checkpoint of P4F_L1 fold 0, all 24 blocks of the vector. (a) Share of the projection's weight
energy (10.2), next to the block's share of the 4,028 columns; (b) mean energy per feature relative to
initialisation (10.3), the dashed line at 1.

![Figure 10.1](figures/window_features/projection_blocks.png)

### Table 10.1. Projection weight by feature family

The blocks of Figure 10.1 summed into the five families of Table 1.1. Columns: number of features,
share of the columns, share of the weight energy (10.2), and $\rho$ (10.3).

| Family | Features | Columns | Weight energy | $\rho$ |
|---|---|---|---|---|
| Spectral (17 per channel) | 323 | 8.0 % | 3.6 % | 2.5 |
| 1 Hz bins | 836 | 20.8 % | 7.0 % | 1.9 |
| Time domain | 133 | 3.3 % | 2.0 % | 3.4 |
| **Band covariances (tangent)** | 1,026 | 25.5 % | **49.9 %** | **10.9** |
| Connectivity | 1,710 | 42.5 % | 37.5 % | 4.9 |

Half of the projection's weight sits on the band covariances, which are a quarter of the columns;
alpha (14.0) and beta-low (11.8) covariances carry the most per feature (Figure 10.1(b)). Weight
energy is a guide, not an importance measure: correlated features (neighbouring 1 Hz bins) share their
weight, so a block of many correlated columns gets less per column. It agrees with the recording-level
study, where the covariances were the only block that improved P4 on its own.

### 10.2 How much the prediction rests on the features

On 600 test recordings with all 19 channels (drawn with seed 0; 18,000 windows of minutes 1–6),
re-scored in the evaluation's mixed precision (largest difference to the evaluation 0.045 years). The
two parts of a window prediction (8.2) in years:

$$ a_k = s_y\, w_c^\top c_k, \qquad b_k = s_y\, w_e^\top e_k \tag{10.4} $$

and the two parts of the attention pre-activation (8.3), $V = [V_c \; V_e]$:

$$ \mathrm{RMS}_c = \sqrt{ \mathrm{mean}_{k,r} \left( V_c c_k \right)_r^2 }, \qquad \mathrm{RMS}_e = \sqrt{ \mathrm{mean}_{k,r} \left( V_e e_k \right)_r^2 } \tag{10.5} $$

The features are neutralised by setting every standardised value to its training mean, $z = 0$, which
gives the same $e$ for every window:

$$ e_k^{0} = b_e \tag{10.6} $$

### Table 10.2. Contribution of the features in the trained model

Rows: spread over windows of the two parts of the window prediction (10.4) and their correlation; the
two parts of the attention pre-activation (10.5); recording MAE (11.1) of the model as trained and
with the features neutralised (10.6), and the mean absolute change of the recording prediction.

| Measure | Value |
|---|---|
| SD of the class-token part $a_k$ | 15.65 years |
| SD of the feature part $b_k$ | 3.80 years |
| Correlation of $a_k$ and $b_k$ | 0.51 |
| Attention pre-activation, RMS of the class-token part | 1.99 |
| Attention pre-activation, RMS of the feature part | 1.73 |
| Recording MAE, as trained | 6.14 years |
| Recording MAE, features neutralised (10.6) | 7.20 years |
| Mean change of the recording prediction | 2.68 years |

The class token carries most of the age signal in the head (SD 15.6 against 3.8 years), but the
attention reads the features almost as strongly as the class token (RMS 1.73 against 1.99): the
features decide to a large part which windows count. Neutralising them costs 1.06 years. That
measures how much this model relies on them, not their value: a model trained without them (P4) is
not 1.06 years worse (Section 11).

## 11. Result against P4_L1 fold 0

Both models at their best epoch (16), scored identically. Per recording, MAE in years and the paired
change over the $n$ recordings of a group:

$$ \mathrm{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left| \mathrm{age}_i - \widehat{\mathrm{age}}_i \right| \tag{11.1} $$

$$ \Delta = \frac{1}{n} \sum_{i=1}^{n} \left( \left| \mathrm{age}_i - \widehat{\mathrm{age}}^{\,\mathrm{F}}_i \right| - \left| \mathrm{age}_i - \widehat{\mathrm{age}}^{\,\mathrm{P4}}_i \right| \right) \tag{11.2} $$

where F is the model with features; negative is better. The 95 % interval of $\Delta$ is the 2.5th and
97.5th percentile of (11.2) over 2,000 bootstrap draws of patients (people for external cohorts), all
recordings of a drawn patient kept together:

$$ \Delta^{*}_r = \frac{\sum_{p \in \mathcal{D}_r} \sum_{i \in p} d_i}{\sum_{p \in \mathcal{D}_r} n_p}, \qquad r = 1, \ldots, 2000 \tag{11.3} $$

with $d_i$ the summand of (11.2), $\mathcal{D}_r$ the $r$-th draw of patients with replacement and $n_p$
the recordings of patient $p$.

### Table 11.1. Temple and Harvard, validation and test

Columns: recordings, MAE (11.1) of P4 and of P4 + features, change (11.2) with its 95 % interval (11.3)
on test. Validation values come from the training logs, which hold no per-recording predictions, so
they have no interval. "No verdict": no normal / abnormal report.

| Dataset | Report | Val n | Val P4 | Val + features | Test n | Test P4 | Test + features | Test change [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| All | all | 19,071 | 6.59 | 6.39 | 7,612 | 6.06 | 5.92 | −0.14 [−0.20, −0.08] |
| Harvard | all | 12,963 | 6.14 | 5.93 | 7,338 | 6.05 | 5.91 | −0.13 [−0.20, −0.07] |
| Harvard | normal | 2,632 | 5.54 | 5.31 | 1,518 | 5.71 | 5.71 | −0.01 [−0.12, +0.11] |
| Harvard | abnormal | 4,000 | 6.77 | 6.57 | 2,253 | 6.62 | 6.52 | −0.10 [−0.24, +0.04] |
| Harvard | no verdict | 6,331 | 5.99 | 5.79 | 3,567 | 5.82 | 5.61 | −0.21 [−0.30, −0.12] |
| Temple | all | 6,108 | 7.55 | 7.37 | 274 | 6.32 | 6.02 | −0.30 [−0.65, +0.05] |
| Temple | normal | 2,295 | 6.55 | 6.40 | 149 | 4.65 | 4.51 | −0.14 [−0.49, +0.19] |
| Temple | abnormal | 3,320 | 8.21 | 7.99 | 125 | 8.31 | 7.81 | −0.50 [−1.17, +0.17] |
| Temple | no verdict | 493 | 7.85 | 7.74 | – | – | – | – |

### Table 11.2. External cohorts, test only

Never trained on. Columns: recordings, people, MAE (11.1) of both models and the change (11.2) with its
95 % interval (11.3, people resampled). TDBRAIN is scored on adults, as in the reports.

| Cohort | Subset | Recordings | People | P4 | + features | Change [95 % CI] |
|---|---|---|---|---|---|---|
| Dortmund | healthy | 3,262 | 608 | 5.29 | 5.09 | −0.20 [−0.33, −0.07] |
| TDBRAIN | adults, all | 2,222 | 1,062 | 5.48 | 5.30 | −0.18 [−0.32, −0.05] |
| TDBRAIN | adults, healthy | 354 | 179 | 5.43 | 5.49 | +0.06 [−0.30, +0.42] |
| TDBRAIN | adults, with an indication | 1,868 | 883 | 5.49 | 5.26 | −0.22 [−0.37, −0.08] |
| SRM | healthy | 153 | 111 | 4.99 | 4.70 | −0.29 [−0.79, +0.21] |
| LEMON | healthy | 214 | 214 | 4.73 | 4.65 | −0.08 [−0.37, +0.20] |
| CHBP | healthy | 250 | 250 | 7.45 | 7.73 | +0.28 [−0.41, +0.93] |

The features improve validation by about 0.2 years in every cell and the hospital test set by 0.14
years, five times the spread between P4 folds (0.03 years); Dortmund and TDBRAIN adults improve by about
0.2 years. Gains concentrate in clinical recordings (no verdict, with an indication); healthy and
normal-report groups change little, except Dortmund. CHBP, the cohort with the recording-device shift,
leans worse. This is one run on one fold; a second fold is needed before calling it the new best. Section 14
has all five folds of the layer-norm variant `P4F_LN_L1`.

## 12. Re-centring the features on the scored cohort (tested, not adopted)

The tangent vectors (5.5) and the standardisation (7.2) are taken at references fitted on training
windows. A cohort recorded with another device has another mean covariance, so all its windows sit off
the origin in the same direction; CHBP, the cohort with the device shift, leans worse with features
(Table 11.2). The usual label-free remedy for covariance features is to re-centre them: the reference is
taken from the scored data instead of the training data (Zanini et al. 2018, IEEE Trans. Biomed. Eng.
65:1107; for brain age Mellot et al. 2023, Imaging Neuroscience 1:1), which maps the scored cohort's mean
covariance to the origin, as the training windows' is. This section tests it at evaluation only: nothing
is retrained and no age or label is read.

The model is `P4F_LN_L1` fold 0 at its best epoch: the branch of Sections 1–9 with a layer norm after
the projection (`mil.feature_norm=layernorm`), the configuration trained on all five folds. Three
variants of `scripts/eval_age_by_cohort.py --recenter`, each scored like the plain model
(`scripts/mil_runs/eval_p4_features.sh` with `EVAL_ARGS`):

**`cov`: references of the scored set.** Let $\mathcal{S}$ be a sample of the scored set: up to 10
windows drawn at random from each of up to 400 randomly drawn recordings (seed 0), among the windows the
scoring reads (4,000 windows for the test split, TDBRAIN and Dortmund; 2,500 for CHBP, 2,140 for LEMON,
1,530 for SRM; TDBRAIN is scored with its minors and reported on adults). Per band, $R^{\mathcal{S}}_b$
is the Karcher mean (5.4) of $\hat{C}_b$ (5.3) over the windows of $\mathcal{S}$, and it replaces the
training reference in (5.5):

$$ T^{\mathcal{S}}_b = \log\left( \left(R^{\mathcal{S}}_b\right)^{-1/2} \hat{C}_b \left(R^{\mathcal{S}}_b\right)^{-1/2} \right) \tag{12.1} $$

Everything after it is unchanged: the vector (5.6), the training mean and standard deviation in (7.2).
Only the 1,026 covariance features change.

**`cov+mean`: also the means of the scored set.** With $u^{\mathcal{S}}$ the raw vector (7.1) whose
covariance block comes from (12.1), every one of the 4,028 features is centred on the sample instead of
on the training windows; the training standard deviation $\sigma_j$ (7.3) is kept:

$$ \mu^{\mathcal{S}}_j = \frac{1}{\lvert \mathcal{S} \rvert} \sum_{m \in \mathcal{S}} u^{\mathcal{S}}_{j,m}, \qquad z_j = \mathrm{clip}\left( \frac{u^{\mathcal{S}}_j - \mu^{\mathcal{S}}_j}{\sigma_j},\, -6,\, 6 \right) \tag{12.2} $$

**`recording`: references of each recording.** For recording $i$ with scored windows $k = 1, \ldots, K_i$,
$R^{(i)}_b$ is the Karcher mean (5.4) of its own $\hat{C}_{b,k}$, and its windows are mapped at it; the
training mean and standard deviation are kept:

$$ T^{(i)}_{b,k} = \log\left( \left(R^{(i)}_b\right)^{-1/2} \hat{C}_{b,k} \left(R^{(i)}_b\right)^{-1/2} \right) \tag{12.3} $$

Code: `HandcraftedWindowFeatures.whitener`, `recenter_on`, `set_recentering`
(`labram/layers/window_features.py`; plain attributes, the checkpoint is not touched),
`scripts/eval_age_by_cohort.py::_recenter_features`; the comparison is `scripts/recenter_compare.py`,
its tables `docs/data/window_features/recenter_fold0/{mae,bias}.csv`.

**Units and metrics.** As in the reports (`scripts/tech_report_fm_tables.py`): adults; a unit is a
recording, for TDBRAIN and Dortmund a session, whose prediction is the mean over its recordings. MAE is
(11.1) over the units of a set. The change of a variant is (11.2) with the re-centred scoring in place
of F and the plain scoring of the same model in place of P4, so a positive value means re-centring is
worse; its interval is (11.3) over people. Two further values per set separate a shift of the whole
set from a change in the order of its units, the mean signed error and the Pearson correlation of
predicted and real age:

$$ \mathrm{bias} = \frac{1}{n} \sum_{i=1}^{n} \left( \widehat{\mathrm{age}}_i - \mathrm{age}_i \right) \tag{12.4} $$

$$ r = \frac{\sum_{i} \left( \widehat{\mathrm{age}}_i - \overline{\widehat{\mathrm{age}}} \right) \left( \mathrm{age}_i - \overline{\mathrm{age}} \right)}{\sqrt{\sum_{i} \left( \widehat{\mathrm{age}}_i - \overline{\widehat{\mathrm{age}}} \right)^2 \sum_{i} \left( \mathrm{age}_i - \overline{\mathrm{age}} \right)^2}} \tag{12.5} $$

### Table 12.1. MAE of the plain and the re-centred scorings

MAE (11.1) in years per set. P4: the P4_L1 fold-0 model, for orientation. Plain: `P4F_LN_L1` fold 0 as
trained. cov, cov + mean, recording: the same model after (12.1), (12.2), (12.3). The recording variant
was scored on the test split and LEMON only.

| Set | n | People | P4 | Plain | cov | cov + mean | recording |
|---|---|---|---|---|---|---|---|
| Test, all | 7,610 | 6,133 | 6.05 | 5.86 | 5.96 | 5.97 | 7.45 |
| Harvard, all | 7,338 | 5,884 | 6.05 | 5.86 | 5.96 | 5.96 | 7.44 |
| Harvard, normal report | 1,518 | 1,413 | 5.71 | 5.61 | 5.68 | 5.69 | 7.15 |
| Harvard, abnormal report | 2,253 | 1,818 | 6.62 | 6.44 | 6.56 | 6.55 | 8.21 |
| Harvard, no report | 3,567 | 2,976 | 5.82 | 5.60 | 5.71 | 5.71 | 7.09 |
| Temple, all | 272 | 249 | 6.15 | 5.89 | 6.00 | 6.00 | 7.58 |
| Temple, normal report | 149 | 147 | 4.65 | 4.47 | 4.56 | 4.57 | 6.48 |
| Temple, abnormal report | 123 | 102 | 7.97 | 7.61 | 7.75 | 7.73 | 8.90 |
| TDBRAIN | 1,113 | 1,062 | 5.00 | 4.77 | 5.91 | 6.17 | – |
| TDBRAIN, healthy controls | 179 | 179 | 4.93 | 4.77 | 5.55 | 5.78 | – |
| TDBRAIN, patients | 934 | 883 | 5.01 | 4.77 | 5.98 | 6.24 | – |
| LEMON | 214 | 214 | 4.73 | 4.81 | 5.01 | 5.73 | 6.65 |
| Dortmund | 816 | 608 | 4.59 | 4.53 | 4.58 | 4.82 | – |
| SRM | 152 | 110 | 5.01 | 4.96 | 8.55 | 6.83 | – |
| CHBP | 250 | 250 | 7.45 | 7.34 | 7.57 | 9.97 | – |

### Table 12.2. Change against the plain scoring

Change (11.2) of each re-centred scoring against the plain scoring of the same model, years, with its
95 % interval (11.3) over people; positive = re-centring is worse. Sets as in Table 12.1.

| Set | cov | cov + mean | recording |
|---|---|---|---|
| Test, all | +0.10 [+0.07, +0.13] | +0.10 [+0.08, +0.13] | +1.59 [+1.48, +1.70] |
| Harvard, all | +0.10 [+0.07, +0.13] | +0.10 [+0.07, +0.13] | +1.58 [+1.47, +1.69] |
| Harvard, normal report | +0.07 [+0.01, +0.13] | +0.08 [+0.03, +0.13] | +1.54 [+1.31, +1.78] |
| Harvard, abnormal report | +0.12 [+0.06, +0.18] | +0.11 [+0.06, +0.17] | +1.77 [+1.56, +1.97] |
| Harvard, no report | +0.10 [+0.06, +0.15] | +0.11 [+0.07, +0.15] | +1.48 [+1.33, +1.64] |
| Temple, all | +0.11 [−0.04, +0.27] | +0.11 [−0.02, +0.24] | +1.69 [+1.08, +2.30] |
| Temple, normal report | +0.09 [−0.06, +0.23] | +0.10 [−0.03, +0.22] | +2.01 [+1.32, +2.71] |
| Temple, abnormal report | +0.14 [−0.12, +0.41] | +0.12 [−0.10, +0.35] | +1.30 [+0.29, +2.39] |
| TDBRAIN | +1.14 [+0.92, +1.36] | +1.40 [+1.16, +1.63] | – |
| TDBRAIN, healthy controls | +0.78 [+0.24, +1.27] | +1.01 [+0.43, +1.54] | – |
| TDBRAIN, patients | +1.21 [+0.96, +1.45] | +1.47 [+1.20, +1.72] | – |
| LEMON | +0.19 [+0.01, +0.39] | +0.91 [+0.56, +1.27] | +1.84 [+1.38, +2.28] |
| Dortmund | +0.04 [−0.01, +0.10] | +0.29 [+0.14, +0.43] | – |
| SRM | +3.59 [+2.70, +4.42] | +1.87 [+1.26, +2.46] | – |
| CHBP | +0.24 [+0.12, +0.36] | +2.63 [+2.11, +3.16] | – |

### Table 12.3. Mean signed error

Mean real age of the set and bias (12.4) of each scoring, years. Sets and scorings as in Table 12.1.

| Set | Mean age | Plain | cov | cov + mean | recording |
|---|---|---|---|---|---|
| Test, all | 53.9 | −0.01 | −1.10 | −0.70 | −1.20 |
| Harvard, all | 54.1 | −0.01 | −1.10 | −0.71 | −1.22 |
| Harvard, normal report | 48.8 | +0.16 | −0.80 | −0.30 | −1.16 |
| Harvard, abnormal report | 58.8 | −0.02 | −1.22 | −0.91 | −1.93 |
| Harvard, no report | 53.3 | −0.08 | −1.16 | −0.75 | −0.80 |
| Temple, all | 50.7 | −0.03 | −0.97 | −0.50 | −0.71 |
| Temple, normal report | 44.6 | −0.20 | −0.91 | −0.36 | +0.48 |
| Temple, abnormal report | 58.0 | +0.17 | −1.05 | −0.67 | −2.15 |
| TDBRAIN | 45.2 | −0.22 | +3.83 | +4.24 | – |
| TDBRAIN, healthy controls | 40.3 | −0.36 | +3.38 | +3.76 | – |
| TDBRAIN, patients | 46.2 | −0.20 | +3.91 | +4.34 | – |
| LEMON | 39.2 | +0.82 | +2.07 | +3.70 | +1.65 |
| Dortmund | 46.1 | +0.12 | +0.51 | +1.87 | – |
| SRM | 38.8 | +0.98 | +7.41 | +4.84 | – |
| CHBP | 31.7 | +2.95 | +3.63 | +8.08 | – |

### Table 12.4. Correlation of predicted and real age

Pearson $r$ (12.5) of each scoring. Sets and scorings as in Table 12.1.

| Set | Plain | cov | cov + mean | recording |
|---|---|---|---|---|
| Test, all | 0.92 | 0.92 | 0.91 | 0.88 |
| Harvard, all | 0.92 | 0.92 | 0.92 | 0.88 |
| Harvard, normal report | 0.92 | 0.92 | 0.92 | 0.88 |
| Harvard, abnormal report | 0.89 | 0.89 | 0.89 | 0.84 |
| Harvard, no report | 0.92 | 0.92 | 0.92 | 0.89 |
| Temple, all | 0.89 | 0.89 | 0.89 | 0.84 |
| Temple, normal report | 0.93 | 0.93 | 0.93 | 0.88 |
| Temple, abnormal report | 0.79 | 0.79 | 0.79 | 0.73 |
| TDBRAIN | 0.92 | 0.91 | 0.91 | – |
| TDBRAIN, healthy controls | 0.92 | 0.91 | 0.91 | – |
| TDBRAIN, patients | 0.92 | 0.91 | 0.91 | – |
| LEMON | 0.95 | 0.95 | 0.95 | 0.94 |
| Dortmund | 0.92 | 0.92 | 0.92 | – |
| SRM | 0.88 | 0.87 | 0.87 | – |
| CHBP | 0.53 | 0.52 | 0.52 | – |

**Result.** No variant improves any set (Table 12.1), and none is adopted. Against the plain scoring
(Table 12.2), `cov` costs 0.10 years on the test split, 0.24 on CHBP, the cohort it was meant for,
1.14 on TDBRAIN and 3.59 on SRM; only Dortmund is level (+0.04, interval including 0). `cov+mean` is the
same on the test split and worse than `cov` on every external cohort except SRM (CHBP +2.63). The
`recording` variant costs 1.59 years on the test split and 1.84 on LEMON; with those two results the
other cohorts were not scored.

**Why.** The cohort variants move each cohort as a whole and leave the order of its recordings as it
was: $r$ changes by at most 0.02 (Table 12.4), while the bias of the external cohorts moves by +0.4 to
+6.4 years with `cov` and by +1.8 to +5.1 years with `cov+mean` (Table 12.3). All five external cohorts are younger
than the training recordings on average (mean age 32 to 46 against 54 on the test split) and all are
predicted older after re-centring than before it. A cohort's mean covariance carries its device, but also its age mix
and its recording state and population (resting protocols, mostly healthy volunteers); a label-free reference cannot
separate the three and removes them together. The origin is where the model met the average training
window, a hospital recording of a patient of about 54, so a younger and healthier cohort mapped onto it
comes out older. The method rests on the scored and the training set differing by the recording chain
only, which does not hold for these cohorts.

On the test split, which has the training devices, re-centring is not neutral either: the bias moves
by −1.1 years (Table 12.3). The reference of the test sample is not the training reference; two differences that
could cause this are the share of Harvard recordings (96 % of the test split, 67 % of the
training recordings) and the windows used (the first five minutes of a test recording, any part of a
training recording). Neither was tested separately.

The `recording` variant removes more: a recording's own mean covariance is the stable spatial pattern
of that person, which is what distinguishes people of different age, so the order of the recordings
degrades as well ($r$ 0.92 to 0.88 on the test split, Table 12.4).

**Decision.** The features are scored with the training references, as in Sections 5 and 7. The option
stays in the code, off by default. A version that re-centres every site during training as well would
remove the mismatch between training and scoring, but not the loss of a cohort's age mix, and is not
planned.

## 13. Frozen REVE embeddings as a further window feature (checked, not pursued)

A further candidate for the feature vector is the embedding a pretrained encoder gives a window,
computed once and stored like the handcrafted features. Only a frozen encoder qualifies: the embeddings
of a fine-tuned fold model have already fitted the age of its training recordings, and a head trained
on them would rely on that. Two checks on fold 0, neither of which retrains an encoder, ask whether the
frozen REVE embedding carries age information the fine-tuned models lack: a linear one with one vector
per recording (Section 13.1) and one per window through a trained projection, the way the model would
read it (Section 13.2). Both find nothing.

### 13.1 One vector per recording, linear model

From the saved predictions of fold 0 (`scripts/frozen_encoder_stack.py`, output
`docs/data/fm_encoders/frozen_stack/REVE.csv`). Inputs, all of fold 0 and all from the frozen-encoder probe of `docs/fm_encoder_onboarding.md`
(`scripts/external_runs/fm_probe.sh`): the released REVE-base weights, each window as the mean of its
patch tokens per channel (19 × 512 values). Per recording $i$:

- $g_i \in \mathbb{R}^{512}$: the embedding averaged over channels and over the recording's windows;
- $p_i$: the age the probe predicts, a ridge regression on the recording's mean per-channel embedding
  (9,728 values) fitted on 20,000 training recordings (test MAE 9.30 years);
- $\hat{a}_i$: the prediction of a base model, P4 fold 0, REVE fold 0 (`RV5_L1`, fine-tuned) or their mean.

Three models are fitted on the probe's 5,000 validation recordings (4,255 people; in the validation fold
of fold 0, on which no fold model was trained) and scored on the 7,610 adult test recordings. The
control recalibrates the base model, because any stacking also does that:

$$ \hat{a}^{\mathrm{rc}}_i = \alpha_0 + \alpha_1\, \hat{a}_i \tag{13.1} $$

$$ \hat{a}^{\mathrm{p}}_i = \gamma_0 + \gamma_1\, \hat{a}_i + \gamma_2\, p_i \tag{13.2} $$

$$ \hat{a}^{\mathrm{e}}_i = \hat{a}^{\mathrm{rc}}_i + \beta_0 + \beta^\top \tilde{g}_i \tag{13.3} $$

(13.1) and (13.2) by ordinary least squares. In (13.3) $\tilde{g}_i$ is $g_i$ standardised with the mean
and standard deviation of the validation recordings, and $(\beta_0, \beta)$ a ridge regression of the
residual $\mathrm{age}_i - \hat{a}^{\mathrm{rc}}_i$ on it, with the penalty chosen among 13 values from
$10^0$ to $10^6$ by the MAE over five folds of people. The change of (13.2) or (13.3) is (11.2) against
(13.1), with its interval (11.3) over people; negative = the embedding helps.

### Table 13.1. Frozen REVE embedding on top of the fold-0 models

Test MAE (11.1) in years of the base model as predicted, after the recalibration (13.1), with the
probe's age (13.2) and with the embedding (13.3), and the change of the last two against (13.1) with
its 95 % interval.

| Base model | As predicted | (13.1) | (13.2) | (13.3) | Change, (13.2) | Change, (13.3) |
|---|---|---|---|---|---|---|
| P4 fold 0 | 6.05 | 6.07 | 6.07 | 6.07 | +0.01 [−0.01, +0.02] | −0.00 [−0.00, +0.00] |
| REVE fold 0 | 5.81 | 5.82 | 5.84 | 5.81 | +0.02 [+0.01, +0.03] | −0.01 [−0.02, +0.00] |
| P4 + REVE fold 0 | 5.73 | 5.71 | 5.71 | 5.70 | +0.00 [+0.00, +0.00] | −0.01 [−0.01, +0.00] |

The frozen embedding adds nothing to any base model (Table 13.1): at most −0.01 years, against the 0.05
years asked of a new input, and nothing to P4, which has no REVE in it. The chosen penalties are at or
next to the top of the range ($10^{6}$, $10^{5.5}$, $10^{5.5}$), i.e. cross-validation shrinks the
embedding's weights to almost zero, and the probe's age gets a weight of 0.09 or less in (13.2). What
REVE contributes comes from fine-tuning it: the fine-tuned REVE model lowers the test MAE of P4 by 0.32
years when the two are averaged (6.05 to 5.73), the frozen one by nothing.

This check is linear and uses one vector per recording, while the model would read one per window
through a trained projection; Section 13.2 removes both limits. For the handcrafted features the same
kind of check gave −0.07 years on P4 (`scripts/feature_stack.py`) and the trained model −0.14
(Table 11.1; −0.06 in a second, identical run).

### 13.2 One vector per window, through a trained projection

This check trains the part of the model the embedding would enter and nothing else
(`scripts/frozen_encoder_bag_check.py`, output `docs/data/fm_encoders/frozen_stack/REVE_bag_check.csv`).
The encoder of P4 fold 0 stays frozen: its window vectors $c_k \in \mathbb{R}^{200}$ (8.1) are read from
a cache (`scripts/mil_cache.py --run`), and the projection of the REVE embedding, the attention pool
and the head are trained from their initial values.

For window $k$ the frozen REVE gives the mean patch token of each channel, 19 × 512 values. Two inputs
$g_k$ are tried: their mean over the 19 channels (512 values) and all 9,728 values. The input is
standardised and projected as the handcrafted features are ((7.2), (7.4)), with the layer norm (LN) of
`P4F_LN_L1`, and joined to P4's window vector:

$$ \tilde{g}_{k,j} = \mathrm{clip}\left( \frac{g_{k,j} - \mu_j}{\sigma_j},\, -6,\, 6 \right) \tag{13.4} $$

$$ q_k = \mathrm{Dropout}_{0.1}\left( \mathrm{LN}\left( W_g\, \tilde{g}_k + b_g \right) \right) \in \mathbb{R}^{64} \tag{13.5} $$

$$ h_k = \left[\, c_k \;;\; q_k \,\right] \in \mathbb{R}^{264} \tag{13.6} $$

where $\mu_j$ and $\sigma_j$ are the mean and the sample standard deviation of value $j$ over 30,000
windows drawn from the fit recordings, and $W_g$ starts from $\mathcal{N}(0, 1/d)$ with $d$ the number
of input values. Attention, pool, head and age are Eqs. (8.3)–(8.8) on this $h_k$. A training step takes
$B$ = 32 recordings and $K_b$ = 8 windows of each, drawn at random from its first 30 (minutes 1–6; all
of them if it has fewer than 8), and minimises the Huber loss (9.1) of the recording prediction plus
P4's attention-entropy term:

$$ \mathcal{L} = \bar{\ell}(\hat{y}, y) + 0.01 \cdot \frac{1}{B} \sum_{b=1}^{B} \left( \log K_b + \sum_{k=1}^{K_b} \alpha_{b,k} \log \alpha_{b,k} \right) \tag{13.7} $$

with $y$ the z-scored age and $\alpha_{b,k}$ the attention weights (8.4) of recording $b$ (the term is 0
for uniform weights; `labram/layers/bag_pool.py::attention_entropy_gap`). AdamW, learning rate
$10^{-3}$ falling to 0 on a cosine, weight decay 0.05. Unlike the training of P4 (9.2) there is no mixup
and no per-window loss term. Scoring uses all of a recording's first 30 windows. Every variant is
trained with three seeds; each seed keeps the epoch with the lowest MAE on the selection recordings,
and a recording's prediction is the mean of the three seeds' predictions.

Variants:

- **base**: $h_k = c_k$, P4's own pool and head trained again in this setting, the control every change
  is measured against;
- **+ mean**: (13.6) with the channel-averaged embedding (512 values);
- **+ channels**: (13.6) with all 9,728 values;
- **REVE alone**: $h_k = q_k$ from the channel-averaged embedding, without P4: what the trained branch
  reads out of the frozen encoder by itself.

Two fit sets bracket a training run, both taken from the recordings of the frozen-encoder probe:

- **T**: 20,000 training recordings of fold 0, 12 epochs, the epoch chosen on 2,000 validation
  recordings. This is what a training run sees, except that P4's encoder was trained on these
  recordings: its vectors already fit their ages, which leaves a new input less to explain than on
  new recordings.
- **V**: 5,000 validation recordings, on which no fold-0 model was trained, split by people into 4,003
  to fit and 997 to choose the epoch, 40 epochs. This is stacking per window: nothing is fitted
  already, but there is a fifth of the data.

All are scored on the 7,610 adult test recordings with the MAE (11.1); the change of a variant is (11.2)
against base of the same fit set, with its interval (11.3) over people.

### Table 13.2. Frozen REVE embedding per window on top of P4 fold 0

Per fit set and input: the MAE on the selection recordings (mean of the three seeds), the test MAE of a
single seed (mean of the three, and the range between them), the test MAE of the seed-mean prediction,
and its change against base with the 95 % interval. All in years.

| Fit set | Input | Selection MAE | Test MAE, one seed (range) | Test MAE | Change against base |
|---|---|---|---|---|---|
| T | base | 6.55 | 6.04 (0.02) | 6.03 | |
| T | + mean | 6.55 | 6.04 (0.04) | 6.03 | −0.01 [−0.02, +0.00] |
| T | + channels | 6.55 | 6.04 (0.02) | 6.03 | −0.00 [−0.02, +0.01] |
| T | REVE alone | 10.16 | 10.26 (0.04) | 10.26 | |
| V | base | 6.55 | 6.23 (0.04) | 6.21 | |
| V | + mean | 6.55 | 6.26 (0.11) | 6.20 | −0.01 [−0.04, +0.01] |
| V | + channels | 6.72 | 6.28 (0.12) | 6.17 | −0.04 [−0.08, −0.00] |
| V | REVE alone | 10.80 | 10.58 (0.07) | 10.56 | |

For reference on the same recordings: P4 fold 0 as trained 6.05, the mean of P4 and the fine-tuned REVE
of fold 0 5.73, and a constant prediction of the training mean age 16.92.

Result. Trained on the recordings a training run uses (fit set T), the embedding changes nothing: −0.01
years as the channel mean and −0.00 with all channels, both intervals within ±0.02 (Table 13.2). Base
reproduces P4 as trained there (6.03 against 6.05), so the setting stands in well for P4's bag part,
and the selection MAE on 2,000 recordings P4 never saw is the same with and without the embedding (6.55).

On recordings P4 was not trained on (fit set V) a single model does not improve either: 6.26 and 6.28
with the embedding against 6.23 for base. Only the mean of the three seeds gains, 0.01 and 0.04 years,
because the three seeds with the embedding differ more from each other (range between seeds 0.12
against 0.04) and so gain more from being averaged; no single model predicts better.
Every change is below the 0.05 years asked of a new input.

The branch itself works. From the frozen embedding alone it reaches 10.3 years (10.6 on the smaller fit
set), against 16.9 for a constant prediction and 9.30 for the probe's ridge of Section 13.1. The frozen
embedding carries age, but nothing that P4's window vector does not already hold. What REVE contributes
comes from fine-tuning it (6.05 to 5.73 when the fine-tuned model is averaged with P4), which the
ensemble P4ens + REVEens already has.

Decision. Both checks find nothing, so no training run with frozen REVE embeddings is planned. What they
cannot show is a P4 encoder trained together with the embedding from the first epoch. For the
handcrafted features the stacking check (−0.07 years) and the trained model (−0.14, and −0.06 in a
second, identical run) agreed within the difference between two runs, so a check at −0.00 to −0.04
leaves little to expect from a run of about 35–40 hours.

## 14. Five folds: the feature ensemble against the P4 and REVE ensembles

`P4F_LN_L1` (the features with a layer norm after the projection) was trained on all five folds of
the cross-validation split that `P4_L1` and `RV5_L1` use, on SageMaker: fold 0 on 22–23 Nov 2026,
folds 1–4 on 6–7 Dec 2026 from the same code (commit `3084709`). Every fold model is taken at its best
validation epoch and scored on the test split and the five external cohorts by
`scripts/mil_runs/eval_feature_folds.sh`; `scripts/feature_pair_compare.py` writes the tables to
`docs/data/window_features/P4F_LN_L1_cv/`.

Units are those of the reports: adults only; a recording of the test split; a session of TDBRAIN and
Dortmund, its prediction being the mean over the session's files. MAE is Eq. (11.1), a change is
Eq. (11.2) against the model named in the table, and its 95 % interval is Eq. (11.3) with people
resampled. An ensemble predicts the mean of its $F = 5$ fold models, each de-normalised with its own
statistics (8.8):

$$ \widehat{\mathrm{age}}^{\,\mathrm{ens}}_i = \frac{1}{F} \sum_{k=0}^{F-1} \widehat{\mathrm{age}}^{\,(k)}_i \tag{14.1} $$

and the mean of two ensembles A and B gives each ensemble the same weight:

$$ \widehat{\mathrm{age}}^{\,\mathrm{A+B}}_i = \tfrac{1}{2} \left( \widehat{\mathrm{age}}^{\,\mathrm{A}}_i + \widehat{\mathrm{age}}^{\,\mathrm{B}}_i \right) \tag{14.2} $$

The mean signed error of a set of $n$ units, in years (positive: predicted older than the real age):

$$ \mathrm{ME} = \frac{1}{n} \sum_{i=1}^{n} \left( \widehat{\mathrm{age}}_i - \mathrm{age}_i \right) \tag{14.3} $$

Names: P4ens = the five `P4_L1` folds, P4Fens = the five `P4F_LN_L1` folds, REVEens = the five
`RV5_L1` folds. P4ens + REVEens, Eq. (14.2), is the best model of the reports so far (5.64 years on
test). The rule fixed before the runs: the features are adopted if the interval of the change on the
test split excludes 0 and no cohort is significantly worse.

### Table 14.1. Each fold model against the P4 and REVE models of the same fold

Columns: validation MAE of the best epoch from the training logs (the fold's own validation fold; no
interval, the logs hold no per-recording predictions); test MAE (11.1) of the P4, REVE and feature
model of the fold; change (11.2) of the feature model against the P4 model; change of the mean (14.2)
of the feature and REVE models against the mean of the P4 and REVE models. Test split, 7,610 adult
recordings of 6,133 people. Source: `single_f<k>.csv`, `pair_with_reve_f<k>.csv`.

| Fold | Val, P4 | Val, + features | Test, P4 | Test, REVE | Test, + features | Change against P4 [95 % CI] | Averaged with REVE: change [95 % CI] |
|---|---|---|---|---|---|---|---|
| 0 | 6.59 | 6.38 | 6.05 | 5.81 | 5.86 | −0.19 [−0.25, −0.12] | −0.10 [−0.14, −0.07] |
| 1 | 6.66 | 6.43 | 6.05 | 5.86 | 5.89 | −0.16 [−0.22, −0.09] | −0.06 [−0.10, −0.03] |
| 2 | 6.59 | 6.39 | 6.09 | 5.85 | 5.91 | −0.18 [−0.24, −0.11] | −0.09 [−0.12, −0.05] |
| 3 | 6.50 | 6.29 | 6.12 | 5.92 | 5.93 | −0.19 [−0.25, −0.12] | −0.09 [−0.13, −0.06] |
| 4 | 6.57 | 6.41 | 6.11 | 5.89 | 5.93 | −0.18 [−0.24, −0.12] | −0.10 [−0.13, −0.07] |

The gain of fold 0 repeats on every fold (Table 14.1): 0.16–0.19 years against the P4 model, with
every interval excluding 0, and 0.06–0.10 years when the REVE model of the fold is averaged in. A
single feature model is within 0.01–0.06 years of the single REVE model of its fold. The signed test
errors of the feature model correlate with those of the P4 model at 0.92–0.93 and with those of the
REVE model at 0.85–0.86, the same as P4 with REVE (0.85–0.86; `error_correlation_f<k>.csv`): the
features do not move the LaBraM model towards REVE.

### Table 14.2. Change against the P4 model of the same fold, per set and fold

Change (11.2) of the feature model of a fold against the P4 model of that fold, in years. Bold: the
95 % interval (11.3) excludes 0; the intervals are in `single_f<k>.csv`. Sets and their sizes as in
Table 14.3.

| Set | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Test, all | **−0.19** | **−0.16** | **−0.18** | **−0.19** | **−0.18** |
| Harvard | **−0.18** | **−0.16** | **−0.18** | **−0.20** | **−0.18** |
| Temple | −0.26 | −0.04 | +0.09 | +0.15 | −0.16 |
| TDBRAIN | **−0.23** | **−0.30** | **−0.21** | **−0.21** | **−0.23** |
| Dortmund | −0.05 | −0.14 | −0.10 | −0.07 | −0.17 |
| LEMON | +0.08 | +0.00 | +0.03 | +0.26 | +0.03 |
| SRM | −0.05 | **−0.64** | −0.35 | −0.14 | +0.40 |
| CHBP | −0.11 | −0.22 | +0.60 | **−1.17** | −0.55 |

Harvard and TDBRAIN improve on every fold (Table 14.2). Dortmund leans better and LEMON level or
worse on every fold, never with an interval that excludes 0. The small sets (Temple 272 recordings,
SRM 152 sessions, CHBP 250 recordings) move in both directions from fold to fold, CHBP between −1.17
and +0.60 years, so one fold says nothing about them.

### Table 14.3. The feature ensemble against the P4 ensemble

Five models on both sides, Eq. (14.1). Columns: units and people of the set, MAE (11.1) of P4ens and
P4Fens, change (11.2) with its interval (11.3), mean signed error (14.3) of each. Source:
`ensemble.csv`.

| Set | Units | People | P4ens | P4Fens | Change [95 % CI] | ME, P4ens | ME, P4Fens |
|---|---|---|---|---|---|---|---|
| Test, all | 7,610 | 6,133 | 5.94 | 5.77 | −0.17 [−0.22, −0.12] | −0.15 | −0.14 |
| Harvard, all | 7,338 | 5,884 | 5.94 | 5.76 | −0.18 [−0.23, −0.13] | −0.15 | −0.13 |
| Harvard, normal report | 1,518 | 1,413 | 5.70 | 5.56 | −0.13 [−0.22, −0.04] | +0.00 | +0.13 |
| Harvard, abnormal report | 2,253 | 1,818 | 6.49 | 6.34 | −0.15 [−0.24, −0.05] | −0.06 | −0.15 |
| Harvard, no report | 3,567 | 2,976 | 5.70 | 5.48 | −0.21 [−0.28, −0.14] | −0.26 | −0.22 |
| Temple, all | 272 | 249 | 5.87 | 5.85 | −0.01 [−0.28, +0.24] | −0.37 | −0.49 |
| Temple, normal report | 149 | 147 | 4.53 | 4.38 | −0.15 [−0.43, +0.14] | −0.37 | −0.41 |
| Temple, abnormal report | 123 | 102 | 7.49 | 7.64 | +0.15 [−0.32, +0.59] | −0.38 | −0.58 |
| TDBRAIN, all | 1,113 | 1,062 | 4.92 | 4.68 | −0.24 [−0.36, −0.12] | −0.76 | −0.71 |
| TDBRAIN, healthy controls | 179 | 179 | 4.96 | 4.86 | −0.10 [−0.40, +0.19] | −0.45 | −0.48 |
| TDBRAIN, patients | 934 | 883 | 4.92 | 4.65 | −0.27 [−0.40, −0.15] | −0.82 | −0.76 |
| Dortmund | 816 | 608 | 4.53 | 4.42 | −0.11 [−0.26, +0.04] | −1.14 | −0.04 |
| LEMON | 214 | 214 | 4.67 | 4.77 | +0.10 [−0.23, +0.42] | −0.76 | +0.71 |
| SRM | 152 | 110 | 4.84 | 4.70 | −0.14 [−0.64, +0.33] | −1.05 | +0.15 |
| CHBP | 250 | 250 | 7.95 | 7.61 | −0.34 [−0.79, +0.12] | +3.76 | +3.53 |

### Table 14.4. Averaged with the REVE ensemble: ten models on both sides

The mean (14.2) of P4Fens and REVEens against the mean of P4ens and REVEens, so the two sides differ
only in the features. Columns: MAE (11.1) of REVEens and of the two means, change (11.2) with its
interval (11.3), mean signed error (14.3) of the two means. Sets and sizes as in Table 14.3. Source:
`ensemble.csv`.

| Set | REVEens | P4ens + REVEens | P4Fens + REVEens | Change [95 % CI] | ME, P4ens + REVEens | ME, P4Fens + REVEens |
|---|---|---|---|---|---|---|
| Test, all | 5.64 | 5.64 | 5.55 | −0.09 [−0.11, −0.06] | −0.11 | −0.10 |
| Harvard, all | 5.62 | 5.64 | 5.55 | −0.09 [−0.12, −0.07] | −0.10 | −0.09 |
| Harvard, normal report | 5.41 | 5.44 | 5.36 | −0.08 [−0.12, −0.03] | +0.04 | +0.10 |
| Harvard, abnormal report | 6.18 | 6.18 | 6.11 | −0.08 [−0.12, −0.03] | −0.02 | −0.07 |
| Harvard, no report | 5.36 | 5.38 | 5.27 | −0.11 [−0.14, −0.07] | −0.20 | −0.18 |
| Temple, all | 6.12 | 5.82 | 5.79 | −0.02 [−0.16, +0.10] | −0.39 | −0.45 |
| Temple, normal report | 4.66 | 4.42 | 4.35 | −0.06 [−0.21, +0.08] | −0.39 | −0.41 |
| Temple, abnormal report | 7.90 | 7.52 | 7.54 | +0.02 [−0.21, +0.24] | −0.40 | −0.50 |
| TDBRAIN, all | 4.88 | 4.67 | 4.58 | −0.09 [−0.15, −0.03] | −0.73 | −0.71 |
| TDBRAIN, healthy controls | 5.04 | 4.75 | 4.71 | −0.04 [−0.21, +0.12] | −0.26 | −0.27 |
| TDBRAIN, patients | 4.85 | 4.66 | 4.56 | −0.10 [−0.17, −0.03] | −0.82 | −0.79 |
| Dortmund | 4.63 | 4.37 | 4.38 | +0.01 [−0.07, +0.08] | −0.60 | −0.05 |
| LEMON | 4.95 | 4.63 | 4.68 | +0.05 [−0.13, +0.21] | −0.69 | +0.04 |
| SRM | 5.19 | 4.47 | 4.52 | +0.06 [−0.19, +0.29] | +0.66 | +1.26 |
| CHBP | 8.24 | 7.58 | 7.44 | −0.14 [−0.36, +0.09] | +5.02 | +4.91 |

As a LaBraM ensemble the features give 0.17 years on the test split and 0.24 on TDBRAIN, in every
Harvard report group; the other cohorts are level (Table 14.3). With REVE in the mean the gain is
half of that, 0.09 years on the test split (5.55 against 5.64) and on TDBRAIN, and LEMON, Dortmund
and SRM are level (Table 14.4). The estimate made from five fold-0 models (5.55 against 5.64, −0.09
[−0.12, −0.06]) is reproduced by the five folds. No set is significantly worse in either table.

The mean signed error shows what happens on the healthy research cohorts. The feature ensemble
predicts LEMON, Dortmund and SRM 1.1–1.5 years older than P4ens does (−0.76 → +0.71, −1.14 → −0.04,
−1.05 → +0.15; Table 14.3), while the test split, TDBRAIN and CHBP keep their level (changes of
+0.01, +0.05 and −0.23 years). The shift is a level, not a better ordering by age: it helps the
older and harms the younger people of these cohorts, as the age groups show.

### Table 14.5. By age group

Age groups of the test split and of the four external cohorts pooled (TDBRAIN, LEMON, Dortmund, SRM;
CHBP is left out as in the reports' age tables). Columns: units, MAE (11.1) and change (11.2) with its
interval (11.3) for P4Fens against P4ens, then for P4Fens + REVEens against P4ens + REVEens. Source:
`ensemble_bands.csv`.

| Set | Age | Units | P4ens | P4Fens | Change [95 % CI] | P4ens + REVEens | P4Fens + REVEens | Change [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Test | 18–29 | 1,246 | 4.32 | 4.35 | +0.03 [−0.06, +0.11] | 4.24 | 4.24 | +0.00 [−0.05, +0.05] |
| Test | 30–39 | 846 | 5.96 | 5.76 | −0.21 [−0.34, −0.07] | 5.67 | 5.55 | −0.11 [−0.18, −0.04] |
| Test | 40–49 | 899 | 6.56 | 6.33 | −0.23 [−0.38, −0.09] | 6.03 | 5.90 | −0.12 [−0.20, −0.05] |
| Test | 50–59 | 1,212 | 5.91 | 5.65 | −0.26 [−0.38, −0.13] | 5.53 | 5.41 | −0.12 [−0.19, −0.06] |
| Test | 60–69 | 1,456 | 5.66 | 5.48 | −0.18 [−0.30, −0.06] | 5.21 | 5.10 | −0.11 [−0.17, −0.04] |
| Test | 70+ | 1,951 | 6.90 | 6.70 | −0.20 [−0.29, −0.10] | 6.75 | 6.66 | −0.09 [−0.14, −0.04] |
| External | 18–29 | 554 | 3.09 | 3.56 | +0.47 [+0.31, +0.63] | 3.30 | 3.59 | +0.29 [+0.20, +0.37] |
| External | 30–39 | 413 | 4.57 | 4.39 | −0.19 [−0.38, +0.00] | 4.31 | 4.30 | −0.02 [−0.12, +0.08] |
| External | 40–49 | 403 | 5.42 | 5.12 | −0.30 [−0.53, −0.09] | 5.02 | 4.93 | −0.09 [−0.20, +0.03] |
| External | 50–59 | 459 | 5.03 | 4.62 | −0.42 [−0.62, −0.22] | 4.41 | 4.20 | −0.20 [−0.31, −0.10] |
| External | 60–69 | 331 | 5.71 | 5.12 | −0.59 [−0.85, −0.34] | 5.39 | 5.13 | −0.26 [−0.39, −0.14] |
| External | 70+ | 135 | 6.86 | 6.59 | −0.27 [−0.65, +0.10] | 7.37 | 7.28 | −0.09 [−0.30, +0.12] |
| External | all | 2,295 | 4.75 | 4.60 | −0.16 [−0.24, −0.07] | 4.55 | 4.51 | −0.03 [−0.08, +0.01] |

### Table 14.6. Mean signed error by age group

Mean signed error (14.3) in years for the sets of Table 14.5. Source: `ensemble_bands.csv`.

| Set | Age | P4ens | P4Fens | P4ens + REVEens | P4Fens + REVEens |
|---|---|---|---|---|---|
| Test | 18–29 | +3.52 | +3.58 | +3.53 | +3.56 |
| Test | 30–39 | +2.79 | +2.65 | +2.95 | +2.89 |
| Test | 40–49 | +2.44 | +2.30 | +2.50 | +2.43 |
| Test | 50–59 | +1.70 | +1.51 | +1.66 | +1.57 |
| Test | 60–69 | −0.61 | −0.55 | −0.53 | −0.51 |
| Test | 70+ | −5.78 | −5.57 | −5.74 | −5.63 |
| External | 18–29 | +1.46 | +2.42 | +2.08 | +2.56 |
| External | 30–39 | +0.19 | +0.87 | +0.87 | +1.21 |
| External | 40–49 | −0.21 | +0.39 | +0.27 | +0.57 |
| External | 50–59 | −1.90 | −1.43 | −1.64 | −1.41 |
| External | 60–69 | −3.67 | −3.20 | −3.88 | −3.64 |
| External | 70+ | −6.01 | −5.90 | −6.88 | −6.83 |
| External | all | −0.91 | −0.29 | −0.59 | −0.27 |

On the test split the features lower the MAE by 0.18–0.26 years in every age group from 30 up and
leave 18–29 unchanged (Table 14.5); the signed errors hardly move (Table 14.6). On the external
cohorts the groups from 40 to 69 gain 0.30–0.59 years, but **18–29 is 0.47 years worse** (3.56
against 3.09), and still 0.29 years worse with REVE in the mean, both with intervals that exclude 0.
These young adults were already predicted too old (+1.46 years), and the level shift of the feature
ensemble adds about one year (+2.42; Table 14.6). Over all ages of the four cohorts the result with
REVE is level (−0.03 [−0.08, +0.01]). Section 14.1 repeats the comparison after the reports'
age-bias corrections.

### Table 14.7. Ages 18–29 per external cohort

The 18–29 group of each external cohort. Columns: units, MAE (11.1) of P4ens and P4Fens with the
change (11.2) and its interval (11.3), mean signed error (14.3) of each, and the change of P4Fens +
REVEens against P4ens + REVEens. Source: `ensemble_bands.csv`, which holds every age group of every
cohort (groups under 30 units or 10 people are left empty).

| Cohort | Units | P4ens | P4Fens | Change [95 % CI] | ME, P4ens | ME, P4Fens | With REVE: change [95 % CI] |
|---|---|---|---|---|---|---|---|
| LEMON | 132 | 3.54 | 4.32 | +0.78 [+0.39, +1.16] | +1.65 | +3.21 | +0.45 [+0.24, +0.65] |
| Dortmund | 142 | 2.91 | 3.62 | +0.71 [+0.40, +1.00] | +1.49 | +2.87 | +0.46 [+0.29, +0.62] |
| SRM | 42 | 2.91 | 4.13 | +1.23 [+0.46, +2.18] | +1.45 | +3.56 | +0.74 [+0.34, +1.24] |
| TDBRAIN | 238 | 2.98 | 3.00 | +0.02 [−0.16, +0.20] | +1.33 | +1.50 | +0.01 [−0.08, +0.11] |
| CHBP | 107 | 8.56 | 8.29 | −0.27 [−0.92, +0.37] | +7.70 | +7.43 | −0.15 [−0.47, +0.17] |

The loss sits in the three healthy research cohorts (Table 14.7): their young adults are predicted
1.4–2.1 years older by the feature ensemble and are 0.7–1.2 years worse, 0.45–0.74 with REVE in the
mean. TDBRAIN, a clinical cohort, and CHBP do not change. The same shift is what improves the older
groups of LEMON and Dortmund (`ensemble_bands.csv`).

### Table 14.8. Training of the five folds

One row per fold run. Best epoch, validation and test MAE at that epoch come from the training log
(epochs counted from 0, 17 epochs). Two selection checks, with $\mathrm{MAE}^{\mathrm{test}}_t$ the
test MAE after epoch $t$ and $t^{*}$ the best validation epoch:

$$ \mathrm{regret} = \mathrm{MAE}^{\mathrm{test}}_{t^{*}} - \min_t \mathrm{MAE}^{\mathrm{test}}_t \tag{14.4} $$

and $\rho$, the Spearman correlation of the validation and test MAE over the epochs. The gap between
training and validation at the last epoch $T$, as a share of the validation error:

$$ \mathrm{gap} = 100 \cdot \frac{\mathrm{MAE}^{\mathrm{val}}_T - \mathrm{MAE}^{\mathrm{train}}_T}{\mathrm{MAE}^{\mathrm{val}}_T} \tag{14.5} $$

where $\mathrm{MAE}^{\mathrm{train}}_T$ is the logged training MAE of that epoch (bags with mixup and
dropout). "Hours" is the training time of the SageMaker job (folds 1–4 on demand, fold 0 on spot
capacity). Computed by `scripts/overfit_report.py` (`labram/eval/overfit.py`); "Gap, P4" is the same
value for the `P4_L1` run of the fold.

| Fold | Machine | Hours | Best epoch | Val MAE | Test MAE at best | Regret (14.4) | ρ | Gap (14.5), + features | Gap, P4 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `ml.g5.2xlarge` | 22.3 | 15 | 6.38 | 5.87 | 0.00 | 1.00 | 42 % | 42 % |
| 1 | `ml.g5.4xlarge` | 17.0 | 16 | 6.43 | 5.89 | 0.00 | 1.00 | 42 % | 42 % |
| 2 | `ml.g5.8xlarge` | 17.1 | 16 | 6.39 | 5.92 | 0.00 | 0.99 | 41 % | 41 % |
| 3 | `ml.g5.2xlarge` | 23.0 | 16 | 6.29 | 5.93 | 0.00 | 1.00 | 40 % | 41 % |
| 4 | `ml.g5.2xlarge` | 22.9 | 16 | 6.41 | 5.94 | 0.00 | 1.00 | 41 % | 41 % |

Reading of the runs (Table 14.8):

- Headroom: the last epoch is the best on four folds, but it changes the validation MAE by at most
  0.03 years, at the end of the cosine schedule. The runs have converged; a longer schedule is not
  planned.
- Selection: the best validation epoch is also the best test epoch on every fold (regret 0.00,
  $\rho \ge 0.99$), so choosing the epoch on validation costs nothing.
- Over-fitting: the gap (14.5) is 40–42 % with and without features. The bag recipe fits the
  training recordings far better than the validation fold in both cases (3.4–3.7 years on the
  sampled training recordings), and the features do not add to it.
- Cost: 80 instance-hours for folds 1–4, all billed. A run takes 17 hours on `ml.g5.4xlarge` or
  `ml.g5.8xlarge` (24 and 16 loader workers) and 22–23 hours on `ml.g5.2xlarge` (10 workers); why the
  smaller instance is slower was not examined.

Result against the rule. On the test split the interval excludes 0 on every fold, for the ensemble
(−0.17 [−0.22, −0.12]) and for the ensemble averaged with REVE (−0.09 [−0.11, −0.06]); no cohort and
no report group is significantly worse. The rule is met: P4Fens + REVEens is the best model on the
test split (5.55 years against 5.64) and on TDBRAIN (4.58 against 4.67), and level with P4ens +
REVEens on LEMON, Dortmund, SRM and CHBP. What the rule does not cover is an age group: the adults
under 30 of LEMON, Dortmund and SRM are 0.45–0.74 years worse with the features (Table 14.7), which
the gains of their older groups cancel in each cohort's MAE. After each of the reports' age-bias
corrections this loss is gone and the three cohorts improve (Section 14.1). Since 8 Dec 2026 the
summary report (`docs/fm_encoder_summary.md`) and Section 6.8 of the technical report name P4Fens and
P4Fens + REVEens; P4ens appears there only as the reference for what the features add (summary
report Tables 3.6 and 3.7).

### 14.1 After the reports' age-bias corrections

The reports give every MAE also after an age-bias correction, so the comparisons of Tables 14.3–14.7
are repeated after each correction of the technical report (`scripts/feature_bias_compare.py`, tables
in `docs/data/window_features/P4F_LN_L1_cv/`). The units are those of Section 14; a correction is
applied to each recording before the files of a session are averaged.

With the gap of a prediction

$$ g_i = \widehat{\mathrm{age}}_i - \mathrm{age}_i \tag{14.6} $$

a correction fits a polynomial $q_S$ of degree $d$ of the gap (14.6) on the real age on a fit set $S$
by least squares (`fm_compare.bias_curve`, `np.polyfit`) and subtracts it:

$$ q_S = \arg\min_{q \in \mathcal{P}_d} \sum_{j \in S} \left( g_j - q(\mathrm{age}_j) \right)^2 \tag{14.7} $$

$$ \widehat{\mathrm{age}}^{\,\mathrm{corr}}_i = \widehat{\mathrm{age}}_i - q_S(\mathrm{age}_i) \tag{14.8} $$

where $\mathcal{P}_d$ are the polynomials of degree $d$. Table 14.9 lists the five corrections with
their degree and fit set. Each ensemble has its own curve. A corrected
prediction uses the real age of the person, so a corrected MAE compares models after their
age-dependent bias is removed; it is not the error of a prediction for a person of unknown age. MAE,
change and interval are Eqs. (11.1)–(11.3) on the corrected predictions, the mean signed error is
Eq. (14.3).

### Table 14.9. The corrections and their fit sets

The corrections of `labram/eval/fm_compare.py::report_corrections`, named as in the reports (lin-all
is Eq. (2.5) of `docs/fm_encoder_summary.md`, the correction the reports use; quad-norm is that of
Gemein et al., Eqs. (2.6)–(2.7) there; quad-norm-H its Eq. (4.4); quad-ref its Eqs. (6.4)–(6.5)).
"Out of fold": every recording of a validation fold, predicted by the model that held it out — the
feature model of the fold for P4Fens, and the mean of the feature and the REVE model of the fold for
P4Fens + REVEens. Recordings = size of the fit set.

| Correction | Degree $d$ | Fit set $S$ | Recordings |
|---|---|---|---|
| none | | | |
| lin-all | 1 | adult test split; a test recording is corrected with the line of the other four of five parts of the people, an external cohort with the line of the whole split | 7,610 |
| quad-norm | 2 | out-of-fold recordings with a normal report | 25,058 |
| quad-norm-H | 2 | out-of-fold recordings of Harvard with a normal report | 12,944 |
| quad-ref | 2 | out-of-fold reference set (healthy reference, no report, or headache only; no other pathology group): per source for the test split, both sources together for the external cohorts | 23,860 Harvard, 12,832 Temple |

The out-of-fold predictions of the five feature models are their validation files of the best epoch
(`analysis/val_bag_weights_epochNN.parquet` of each run); their MAE per fold reproduces the logged
validation MAE of Table 14.8 (6.38, 6.43, 6.39, 6.29, 6.41 years). For P4ens, REVEens and P4ens +
REVEens the script reproduces the corrected values of the technical report's Tables 33 and 34 exactly.

### Table 14.10. The feature ensemble against the P4 ensemble after each correction

MAE (11.1) of P4ens → P4Fens in years, after the correction (14.8) named in the column. Bold: the
95 % interval (11.3) of the change excludes 0. Sets and sizes as in Table 14.3. Source:
`corrected.csv`.

| Set | none | lin-all | quad-norm | quad-norm-H | quad-ref |
|---|---|---|---|---|---|
| Test, all | **5.94→5.77** | **5.52→5.38** | **5.52→5.41** | **5.35→5.24** | **5.28→5.16** |
| Harvard, all | **5.94→5.76** | **5.53→5.38** | **5.54→5.42** | **5.36→5.25** | **5.27→5.15** |
| Harvard, normal report | **5.70→5.56** | **5.47→5.31** | **5.32→5.18** | **5.18→5.06** | **5.23→5.08** |
| Harvard, abnormal report | **6.49→6.34** | 5.85→5.78 | 6.01→5.96 | 5.82→5.76 | 5.59→5.55 |
| Harvard, no report | **5.70→5.48** | **5.35→5.16** | **5.33→5.18** | **5.15→5.00** | **5.09→4.93** |
| Temple, all | 5.87→5.85 | 5.38→5.39 | 5.14→5.11 | 5.11→5.12 | 5.38→5.34 |
| Temple, normal report | 4.53→4.38 | 4.52→4.33 | 4.28→4.08 | 4.18→4.01 | 4.62→4.42 |
| Temple, abnormal report | 7.49→7.64 | 6.43→6.66 | 6.19→6.36 | 6.23→6.47 | 6.30→6.44 |
| TDBRAIN, all | **4.92→4.68** | **5.34→4.97** | **5.11→4.75** | **4.97→4.65** | **5.26→4.92** |
| TDBRAIN, healthy controls | 4.96→4.86 | **5.74→5.34** | **5.33→4.97** | 5.13→4.88 | **5.45→5.16** |
| TDBRAIN, patients | **4.92→4.65** | **5.26→4.90** | **5.07→4.71** | **4.94→4.61** | **5.22→4.88** |
| Dortmund | 4.53→4.42 | **4.65→4.16** | **4.44→4.03** | **4.37→4.02** | **4.68→4.17** |
| LEMON | 4.67→4.77 | **5.05→4.24** | **4.55→3.98** | **4.44→3.97** | **4.68→4.04** |
| SRM | 4.84→4.70 | **5.80→4.96** | **5.50→4.82** | **5.31→4.70** | **5.70→5.00** |
| CHBP | 7.95→7.61 | 7.21→6.88 | 7.28→6.97 | 7.34→7.03 | 7.40→7.14 |

### Table 14.11. Averaged with the REVE ensemble, after each correction

MAE (11.1) of P4ens + REVEens → P4Fens + REVEens, Eq. (14.2), as in Table 14.10. Source:
`corrected.csv`.

| Set | none | lin-all | quad-norm | quad-norm-H | quad-ref |
|---|---|---|---|---|---|
| Test, all | **5.64→5.55** | **5.20→5.14** | **5.22→5.16** | **5.03→4.96** | **4.95→4.89** |
| Harvard, all | **5.64→5.55** | **5.20→5.13** | **5.23→5.17** | **5.03→4.96** | **4.93→4.87** |
| Harvard, normal report | **5.44→5.36** | **5.19→5.10** | **5.05→4.95** | **4.89→4.81** | **4.95→4.85** |
| Harvard, abnormal report | **6.18→6.11** | 5.50→5.48 | 5.69→5.66 | 5.46→5.43 | 5.21→5.19 |
| Harvard, no report | **5.38→5.27** | **5.02→4.93** | **5.01→4.94** | **4.81→4.74** | **4.75→4.68** |
| Temple, all | 5.82→5.79 | 5.29→5.27 | 5.05→5.01 | 5.01→4.99 | 5.31→5.30 |
| Temple, normal report | 4.42→4.35 | 4.38→4.26 | **4.18→4.03** | 4.09→3.95 | 4.54→4.44 |
| Temple, abnormal report | 7.52→7.54 | 6.38→6.49 | 6.10→6.19 | 6.12→6.24 | 6.24→6.33 |
| TDBRAIN, all | **4.67→4.58** | **4.86→4.71** | **4.63→4.49** | **4.54→4.42** | **4.83→4.72** |
| TDBRAIN, healthy controls | 4.75→4.71 | **5.00→4.83** | 4.67→4.59 | 4.59→4.54 | 4.83→4.81 |
| TDBRAIN, patients | **4.66→4.56** | **4.84→4.68** | **4.62→4.47** | **4.53→4.39** | **4.84→4.70** |
| Dortmund | 4.37→4.38 | **4.32→4.09** | **4.13→3.94** | **4.09→3.93** | **4.36→4.10** |
| LEMON | 4.63→4.68 | **4.69→4.26** | **4.19→3.85** | **4.09→3.79** | **4.36→3.96** |
| SRM | 4.47→4.52 | **4.71→4.41** | **4.53→4.28** | 4.40→4.24 | **4.65→4.41** |
| CHBP | 7.58→7.44 | 6.09→5.94 | 6.26→6.14 | 6.41→6.31 | 6.38→6.28 |

### Table 14.12. Changes after lin-all and quad-norm-H

Change (11.2) with its interval (11.3) after lin-all (the reports' correction) and after quad-norm-H
(the best of the summary report's four corrections on the test split): P4Fens against P4ens, and
P4Fens + REVEens against P4ens + REVEens ("with REVE"). The other corrections are in `corrected.csv`.

| Set | Units | lin-all: P4Fens against P4ens | lin-all: with REVE | quad-norm-H: P4Fens against P4ens | quad-norm-H: with REVE |
|---|---|---|---|---|---|
| Test, all | 7,610 | −0.14 [−0.19, −0.10] | −0.07 [−0.09, −0.04] | −0.11 [−0.16, −0.06] | −0.06 [−0.08, −0.03] |
| Harvard, all | 7,338 | −0.15 [−0.20, −0.10] | −0.07 [−0.09, −0.05] | −0.12 [−0.17, −0.07] | −0.06 [−0.09, −0.04] |
| Harvard, normal report | 1,518 | −0.17 [−0.26, −0.07] | −0.09 [−0.14, −0.05] | −0.12 [−0.21, −0.03] | −0.08 [−0.13, −0.04] |
| Harvard, abnormal report | 2,253 | −0.07 [−0.15, +0.03] | −0.02 [−0.07, +0.02] | −0.06 [−0.15, +0.03] | −0.03 [−0.08, +0.02] |
| Harvard, no report | 3,567 | −0.19 [−0.26, −0.12] | −0.09 [−0.13, −0.06] | −0.15 [−0.21, −0.08] | −0.07 [−0.11, −0.04] |
| Temple, all | 272 | +0.00 [−0.28, +0.27] | −0.02 [−0.16, +0.11] | +0.01 [−0.27, +0.28] | −0.02 [−0.16, +0.11] |
| Temple, normal report | 149 | −0.18 [−0.47, +0.10] | −0.12 [−0.27, +0.02] | −0.18 [−0.46, +0.11] | −0.14 [−0.28, +0.01] |
| Temple, abnormal report | 123 | +0.23 [−0.25, +0.70] | +0.10 [−0.14, +0.34] | +0.24 [−0.25, +0.73] | +0.12 [−0.11, +0.36] |
| TDBRAIN, all | 1,113 | −0.37 [−0.49, −0.25] | −0.16 [−0.22, −0.10] | −0.32 [−0.44, −0.21] | −0.12 [−0.18, −0.06] |
| TDBRAIN, healthy controls | 179 | −0.41 [−0.71, −0.12] | −0.17 [−0.33, −0.02] | −0.25 [−0.55, +0.03] | −0.05 [−0.22, +0.11] |
| TDBRAIN, patients | 934 | −0.36 [−0.49, −0.24] | −0.15 [−0.22, −0.09] | −0.34 [−0.46, −0.21] | −0.14 [−0.20, −0.07] |
| Dortmund | 816 | −0.49 [−0.64, −0.34] | −0.23 [−0.30, −0.15] | −0.35 [−0.50, −0.20] | −0.16 [−0.24, −0.08] |
| LEMON | 214 | −0.81 [−1.12, −0.48] | −0.43 [−0.61, −0.25] | −0.47 [−0.78, −0.17] | −0.31 [−0.48, −0.14] |
| SRM | 152 | −0.84 [−1.30, −0.43] | −0.30 [−0.56, −0.07] | −0.61 [−1.08, −0.16] | −0.16 [−0.41, +0.07] |
| CHBP | 250 | −0.33 [−0.78, +0.11] | −0.15 [−0.37, +0.08] | −0.31 [−0.75, +0.14] | −0.10 [−0.32, +0.12] |

### Table 14.13. Ages 18–29 per external cohort, after each correction

The 18–29 group of each external cohort, as Table 14.7 with one row per correction (LEMON 132,
Dortmund 142, SRM 42, TDBRAIN 238 and CHBP 107 units). Columns: MAE (11.1) of P4ens and P4Fens, their
change (11.2) with its interval (11.3), and the change of P4Fens + REVEens against P4ens + REVEens.
Source: `corrected_bands.csv`, which holds every age group of every cohort.

| Cohort | Correction | P4ens | P4Fens | Change [95 % CI] | With REVE: change [95 % CI] |
|---|---|---|---|---|---|
| LEMON | none | 3.54 | 4.32 | +0.78 [+0.39, +1.16] | +0.45 [+0.24, +0.65] |
| LEMON | lin-all | 4.63 | 3.95 | −0.67 [−1.10, −0.25] | −0.36 [−0.60, −0.12] |
| LEMON | quad-norm | 4.02 | 3.64 | −0.38 [−0.78, +0.01] | −0.26 [−0.51, −0.03] |
| LEMON | quad-norm-H | 3.77 | 3.60 | −0.16 [−0.52, +0.22] | −0.16 [−0.39, +0.07] |
| LEMON | quad-ref | 4.07 | 3.69 | −0.38 [−0.78, +0.01] | −0.25 [−0.50, −0.02] |
| Dortmund | none | 2.91 | 3.62 | +0.71 [+0.40, +1.00] | +0.46 [+0.29, +0.62] |
| Dortmund | lin-all | 4.31 | 3.34 | −0.97 [−1.28, −0.66] | −0.42 [−0.58, −0.27] |
| Dortmund | quad-norm | 3.54 | 2.96 | −0.58 [−0.89, −0.28] | −0.22 [−0.39, −0.06] |
| Dortmund | quad-norm-H | 3.22 | 2.90 | −0.32 [−0.64, −0.01] | −0.10 [−0.27, +0.06] |
| Dortmund | quad-ref | 3.62 | 3.01 | −0.61 [−0.92, −0.31] | −0.23 [−0.39, −0.07] |
| SRM | none | 2.91 | 4.13 | +1.23 [+0.46, +2.18] | +0.74 [+0.34, +1.24] |
| SRM | lin-all | 4.54 | 3.56 | −0.98 [−1.61, −0.29] | −0.19 [−0.61, +0.34] |
| SRM | quad-norm | 3.61 | 3.22 | −0.38 [−1.16, +0.48] | +0.05 [−0.38, +0.57] |
| SRM | quad-norm-H | 3.25 | 3.09 | −0.16 [−0.98, +0.73] | +0.29 [−0.14, +0.80] |
| SRM | quad-ref | 3.67 | 3.27 | −0.40 [−1.16, +0.45] | +0.06 [−0.36, +0.58] |
| TDBRAIN | none | 2.98 | 3.00 | +0.02 [−0.16, +0.20] | +0.01 [−0.08, +0.11] |
| TDBRAIN | lin-all | 4.77 | 4.45 | −0.32 [−0.49, −0.15] | −0.12 [−0.21, −0.03] |
| TDBRAIN | quad-norm | 3.77 | 3.60 | −0.17 [−0.33, −0.00] | −0.01 [−0.11, +0.08] |
| TDBRAIN | quad-norm-H | 3.38 | 3.30 | −0.08 [−0.24, +0.09] | +0.01 [−0.08, +0.10] |
| TDBRAIN | quad-ref | 3.79 | 3.65 | −0.13 [−0.29, +0.03] | +0.01 [−0.08, +0.10] |
| CHBP | none | 8.56 | 8.29 | −0.27 [−0.92, +0.37] | −0.15 [−0.47, +0.17] |
| CHBP | lin-all | 6.56 | 5.95 | −0.62 [−1.24, −0.03] | −0.37 [−0.69, −0.06] |
| CHBP | quad-norm | 6.75 | 6.26 | −0.49 [−1.12, +0.14] | −0.29 [−0.60, +0.00] |
| CHBP | quad-norm-H | 6.95 | 6.51 | −0.44 [−1.09, +0.18] | −0.25 [−0.57, +0.05] |
| CHBP | quad-ref | 6.79 | 6.29 | −0.51 [−1.13, +0.12] | −0.30 [−0.62, −0.00] |

### Table 14.14. Mean signed error at ages 18–29, after each correction

Mean signed error (14.3) in years of the units of Table 14.13, per ensemble and correction (positive:
predicted older than the real age). Source: `corrected_bands.csv`.

| Cohort | Ensemble | none | lin-all | quad-norm | quad-norm-H | quad-ref |
|---|---|---|---|---|---|---|
| LEMON | P4ens | +1.65 | −3.28 | −2.06 | −1.38 | −2.17 |
| LEMON | P4Fens | +3.21 | −1.60 | −0.39 | +0.24 | −0.54 |
| LEMON | P4ens + REVEens | +2.08 | −2.89 | −1.77 | −1.05 | −1.83 |
| LEMON | P4Fens + REVEens | +2.86 | −2.05 | −0.93 | −0.24 | −1.02 |
| Dortmund | P4ens | +1.49 | −3.37 | −2.20 | −1.53 | −2.33 |
| Dortmund | P4Fens | +2.87 | −1.86 | −0.71 | −0.09 | −0.88 |
| Dortmund | P4ens + REVEens | +2.07 | −2.84 | −1.76 | −1.05 | −1.85 |
| Dortmund | P4Fens + REVEens | +2.76 | −2.09 | −1.02 | −0.33 | −1.12 |
| SRM | P4ens | +1.45 | −3.77 | −2.28 | −1.58 | −2.29 |
| SRM | P4Fens | +3.56 | −1.52 | −0.07 | +0.58 | −0.13 |
| SRM | P4ens + REVEens | +2.98 | −2.28 | −0.89 | −0.14 | −0.85 |
| SRM | P4Fens + REVEens | +4.03 | −1.16 | +0.21 | +0.94 | +0.23 |
| TDBRAIN | P4ens | +1.33 | −3.80 | −2.40 | −1.70 | −2.44 |
| TDBRAIN | P4Fens | +1.50 | −3.49 | −2.12 | −1.48 | −2.20 |
| TDBRAIN | P4ens + REVEens | +1.92 | −3.25 | −1.94 | −1.20 | −1.93 |
| TDBRAIN | P4Fens + REVEens | +2.01 | −3.10 | −1.80 | −1.09 | −1.81 |
| CHBP | P4ens | +7.70 | +2.55 | +3.97 | +4.67 | +3.94 |
| CHBP | P4Fens | +7.43 | +2.42 | +3.81 | +4.45 | +3.73 |
| CHBP | P4ens + REVEens | +8.44 | +3.25 | +4.58 | +5.32 | +4.60 |
| CHBP | P4Fens + REVEens | +8.31 | +3.18 | +4.50 | +5.21 | +4.49 |

### Table 14.15. Age groups after lin-all

As Table 14.5, after lin-all. Test = Temple + Harvard; External = TDBRAIN, LEMON, Dortmund and SRM
pooled. Source: `corrected_bands.csv`.

| Set | Age | Units | P4ens | P4Fens | Change [95 % CI] | P4ens + REVEens | P4Fens + REVEens | Change [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Test | 18–29 | 1,246 | 4.70 | 4.65 | −0.06 [−0.15, +0.04] | 4.69 | 4.67 | −0.03 [−0.07, +0.02] |
| Test | 30–39 | 846 | 6.11 | 5.85 | −0.26 [−0.39, −0.13] | 5.66 | 5.56 | −0.11 [−0.17, −0.04] |
| Test | 40–49 | 899 | 6.35 | 6.14 | −0.21 [−0.36, −0.07] | 5.82 | 5.71 | −0.11 [−0.19, −0.04] |
| Test | 50–59 | 1,212 | 5.98 | 5.73 | −0.26 [−0.38, −0.13] | 5.59 | 5.46 | −0.13 [−0.19, −0.07] |
| Test | 60–69 | 1,456 | 5.80 | 5.66 | −0.15 [−0.27, −0.03] | 5.36 | 5.27 | −0.09 [−0.15, −0.02] |
| Test | 70+ | 1,951 | 4.92 | 4.88 | −0.04 [−0.13, +0.05] | 4.69 | 4.68 | −0.01 [−0.05, +0.04] |
| Test | all | 7,610 | 5.52 | 5.38 | −0.14 [−0.19, −0.10] | 5.20 | 5.14 | −0.07 [−0.09, −0.04] |
| External | 18–29 | 554 | 4.60 | 3.98 | −0.62 [−0.79, −0.46] | 4.17 | 3.91 | −0.26 [−0.35, −0.17] |
| External | 30–39 | 413 | 5.50 | 4.97 | −0.53 [−0.74, −0.33] | 5.00 | 4.77 | −0.23 [−0.34, −0.13] |
| External | 40–49 | 403 | 5.61 | 5.18 | −0.43 [−0.65, −0.21] | 5.14 | 4.96 | −0.18 [−0.30, −0.07] |
| External | 50–59 | 459 | 4.96 | 4.55 | −0.41 [−0.61, −0.21] | 4.33 | 4.12 | −0.21 [−0.31, −0.11] |
| External | 60–69 | 331 | 5.02 | 4.55 | −0.47 [−0.72, −0.22] | 4.61 | 4.38 | −0.24 [−0.36, −0.11] |
| External | 70+ | 135 | 5.03 | 4.78 | −0.25 [−0.65, +0.12] | 5.16 | 5.05 | −0.11 [−0.31, +0.08] |
| External | all | 2,295 | 5.10 | 4.61 | −0.48 [−0.57, −0.40] | 4.64 | 4.43 | −0.22 [−0.26, −0.17] |

### Table 14.16. Age groups after quad-norm-H

As Table 14.15, after quad-norm-H. Source: `corrected_bands.csv`.

| Set | Age | Units | P4ens | P4Fens | Change [95 % CI] | P4ens + REVEens | P4Fens + REVEens | Change [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Test | 18–29 | 1,246 | 3.80 | 3.84 | +0.04 [−0.05, +0.13] | 3.73 | 3.74 | +0.01 [−0.04, +0.05] |
| Test | 30–39 | 846 | 5.96 | 5.73 | −0.23 [−0.36, −0.10] | 5.55 | 5.45 | −0.11 [−0.17, −0.04] |
| Test | 40–49 | 899 | 6.35 | 6.14 | −0.21 [−0.36, −0.06] | 5.81 | 5.70 | −0.11 [−0.19, −0.04] |
| Test | 50–59 | 1,212 | 5.96 | 5.72 | −0.25 [−0.37, −0.12] | 5.55 | 5.43 | −0.12 [−0.18, −0.05] |
| Test | 60–69 | 1,456 | 5.89 | 5.75 | −0.14 [−0.26, −0.02] | 5.45 | 5.36 | −0.08 [−0.14, −0.02] |
| Test | 70+ | 1,951 | 4.84 | 4.84 | −0.00 [−0.09, +0.08] | 4.62 | 4.61 | −0.01 [−0.05, +0.04] |
| Test | all | 7,610 | 5.35 | 5.24 | −0.11 [−0.16, −0.06] | 5.03 | 4.96 | −0.06 [−0.08, −0.03] |
| External | 18–29 | 554 | 3.42 | 3.25 | −0.17 [−0.32, −0.01] | 3.20 | 3.16 | −0.04 [−0.12, +0.05] |
| External | 30–39 | 413 | 5.19 | 4.72 | −0.48 [−0.68, −0.28] | 4.75 | 4.54 | −0.20 [−0.31, −0.10] |
| External | 40–49 | 403 | 5.62 | 5.18 | −0.44 [−0.66, −0.22] | 5.17 | 4.98 | −0.19 [−0.30, −0.08] |
| External | 50–59 | 459 | 4.98 | 4.56 | −0.42 [−0.63, −0.22] | 4.37 | 4.15 | −0.22 [−0.33, −0.12] |
| External | 60–69 | 331 | 4.93 | 4.48 | −0.45 [−0.70, −0.21] | 4.51 | 4.29 | −0.22 [−0.34, −0.09] |
| External | 70+ | 135 | 4.74 | 4.51 | −0.23 [−0.64, +0.14] | 4.62 | 4.57 | −0.06 [−0.26, +0.14] |
| External | all | 2,295 | 4.73 | 4.37 | −0.37 [−0.45, −0.28] | 4.33 | 4.17 | −0.16 [−0.20, −0.11] |

### Table 14.17. The curve each correction subtracts

The fitted curve $q_S$ (14.7) of each ensemble, as the gap in years it subtracts at ages 25, 45 and 70.
For lin-all the row is the line of the whole adult test split (it corrects the external cohorts; the
five cross-fitted lines of the test split differ from it only by their fit sample). For quad-ref the
row is the curve of both sources together; the curves per source and the coefficients are in
`bias_curves.csv`.

| Correction | Fit set | Recordings | Ensemble | Gap at 25 | Gap at 45 | Gap at 70 |
|---|---|---|---|---|---|---|
| lin-all | adult test split | 7,610 | P4ens | +4.88 | +1.40 | −2.95 |
| lin-all | adult test split | 7,610 | P4Fens | +4.75 | +1.37 | −2.86 |
| lin-all | adult test split | 7,610 | P4ens + REVEens | +4.92 | +1.45 | −2.90 |
| lin-all | adult test split | 7,610 | P4Fens + REVEens | +4.86 | +1.43 | −2.85 |
| quad-norm | out-of-fold normal reports | 25,058 | P4ens | +3.72 | +1.67 | −4.74 |
| quad-norm | out-of-fold normal reports | 25,058 | P4Fens | +3.60 | +1.53 | −4.60 |
| quad-norm | out-of-fold normal reports | 25,058 | P4ens + REVEens | +3.86 | +1.79 | −4.73 |
| quad-norm | out-of-fold normal reports | 25,058 | P4Fens + REVEens | +3.80 | +1.72 | −4.66 |
| quad-norm-H | Harvard out-of-fold normal reports | 12,944 | P4ens | +3.04 | +1.47 | −3.88 |
| quad-norm-H | Harvard out-of-fold normal reports | 12,944 | P4Fens | +2.98 | +1.38 | −3.72 |
| quad-norm-H | Harvard out-of-fold normal reports | 12,944 | P4ens + REVEens | +3.14 | +1.61 | −3.80 |
| quad-norm-H | Harvard out-of-fold normal reports | 12,944 | P4Fens + REVEens | +3.11 | +1.56 | −3.72 |
| quad-ref | out-of-fold reference set, both sources | 36,692 | P4ens | +3.85 | +2.60 | −3.58 |
| quad-ref | out-of-fold reference set, both sources | 36,692 | P4Fens | +3.78 | +2.47 | −3.49 |
| quad-ref | out-of-fold reference set, both sources | 36,692 | P4ens + REVEens | +3.94 | +2.76 | −3.47 |
| quad-ref | out-of-fold reference set, both sources | 36,692 | P4Fens + REVEens | +3.91 | +2.69 | −3.43 |

Reading (Tables 14.10–14.17):

- **Test split.** The gain of the features holds after every correction: 0.11–0.14 years for P4Fens
  against P4ens (0.17 as predicted) and 0.06–0.07 years with REVE in the mean (0.09 as predicted),
  every interval excluding 0 (Tables 14.10–14.12). It sits in the Harvard recordings with a normal
  report or without a report. In the abnormal-report group it is within its interval of zero after a
  correction (0.04–0.07 years, 0.02–0.03 with REVE). By age it is 0.21–0.26 years from 30 to 59,
  0.14–0.15 at 60–69 and level at 18–29 and 70+ (Tables 14.15, 14.16).
- **External cohorts.** After each correction P4Fens is better than P4ens on TDBRAIN (0.32–0.37
  years), Dortmund (0.35–0.52), LEMON (0.47–0.81) and SRM (0.61–0.84), every interval excluding 0, and
  leans better on CHBP (0.26–0.33, intervals including 0; Table 14.10). With REVE in the mean the gain
  is 0.12–0.16 years on TDBRAIN, 0.16–0.26 on Dortmund and 0.31–0.43 on LEMON after every correction,
  and 0.24–0.30 on SRM after lin-all, quad-norm and quad-ref (after quad-norm-H 0.16 with an interval
  that includes 0); CHBP is level (0.10–0.15; Tables 14.11, 14.12). As predicted, LEMON, Dortmund and
  SRM were level.
- **Nothing is worse.** After each of the four corrections no set and no age group is significantly
  worse with the features, alone or with REVE (15 sets and 33 scored age groups per correction in
  `corrected.csv` and `corrected_bands.csv`). As predicted, four age groups are: the 18–29 group of
  LEMON, of Dortmund, of SRM and of the four pooled cohorts (Tables 14.5, 14.7).
- **Young adults.** The loss of the adults under 30 of LEMON, Dortmund and SRM turns into a gain or a
  level result (Table 14.13): after lin-all −0.67, −0.97 and −0.98 years, after quad-norm-H −0.16,
  −0.32 and −0.16. With REVE in the mean LEMON and Dortmund gain after lin-all, quad-norm and quad-ref
  and are level after quad-norm-H; SRM's 42 units are level after every correction.
- **Why.** On the hospital data both ensembles predict young adults about 3.5 years too old
  (Table 14.6), so the curves fitted there are the same within 0.2 years for the two ensembles
  (Table 14.17): each correction takes the same amount from both. On the healthy cohorts LEMON,
  Dortmund and SRM, P4ens predicts the adults under 30 only 1.45–1.65 years too old and P4Fens
  2.87–3.56 years (Table 14.14, column "none"), which is close to its error on the hospital data. A
  curve from the hospital data therefore takes too much from P4ens there (mean signed error −3.3 to
  −3.8 years after lin-all) and less from P4Fens (−1.5 to −1.9). The features make the age bias of the LaBraM ensemble more alike between the
  hospital data and the healthy cohorts; whether that helps or harms the young adults depends on
  whether a correction is applied.
- **Best model.** After each correction P4Fens + REVEens has the lowest MAE of the five ensembles, or
  is within 0.02 years of it, on the test split, Harvard and every external cohort. The one group
  where it is not is Temple with an abnormal report (123 recordings; 0.09–0.12 years above P4ens +
  REVEens, intervals including 0).

Result. The decision rule is met as predicted (Section 14) and after every correction of the reports.
The one loss, the adults under 30 of three healthy cohorts, exists only for uncorrected predictions.
On 8 Dec 2026 P4Fens replaced P4ens in the summary report and in Section 6.8 of the technical
report, with this caveat stated there.

## 15. Where in the code

### Table 15.1. Code map

Each step of this document and the function that implements it.

| Step | Equations | Code |
|---|---|---|
| Units, reference, Welch cross-spectra | (2.1)–(3.4) | `labram/layers/window_features.py::HandcraftedWindowFeatures._spectra`, `WindowFeatureBranch._signal` |
| Per-channel features | (4.1)–(4.18) | `HandcraftedWindowFeatures._core` |
| Band covariances, reference, tangent vectors | (5.1)–(5.6) | `_cov`, `riemann_mean`, `_tangent`, `fit` |
| Connectivity | (6.1)–(6.3) | `_conn` |
| Standardisation, projection | (7.1)–(7.4) | `HandcraftedWindowFeatures.fit` / `forward`, `WindowFeatureBranch.forward` |
| Fit on training windows | (5.4), (7.3) | `labram/train/train_mil.py::fit_window_features` |
| Joined vector, wider head | (8.1), (8.2), (8.9) | `labram/train/train_mil.py::attach_mil`, `labram/models/bag_forward.py::BagForwardMixin.join_window_features` (called by `NeuralTransformer.forward`, `FoundationRegressor.forward` and `forward_bag`) |
| Attention pool | (8.3)–(8.7) | `labram/layers/bag_pool.py::GatedAttentionPool` |
| Training phases, losses | (9.1)–(9.4) | `labram/train/train_mil.py`, `labram/train/train_finetune.py` |
| Example figures (Dortmund) | Figures 2.1–7.3, (4.19), (5.7) | `scripts/window_feature_figures.py` |
| Usage diagnostics | (10.1)–(10.6) | `scripts/window_feature_usage.py` |
| Evaluation and comparison | (11.1)–(11.3) | `scripts/mil_runs/eval_p4_features.sh`, `scripts/mil_runs/compare_runs.py` |
| Re-centring at evaluation (not adopted) | (12.1)–(12.5) | `HandcraftedWindowFeatures.whitener` / `recenter_on` / `set_recentering`, `scripts/eval_age_by_cohort.py --recenter` (`_recenter_features`), `scripts/recenter_compare.py` |
| Frozen REVE embedding per recording on top of the fold models (not pursued) | (13.1)–(13.3) | `scripts/frozen_encoder_stack.py` |
| Frozen REVE embedding per window on top of P4 fold 0 (not pursued) | (13.4)–(13.7) | `scripts/frozen_encoder_bag_check.py` (`BagNet`, `Runner.train`); caches: `scripts/mil_cache.py --run`, `scripts/external_runs/fm_probe.sh` |
| REVE with features, fold 0 (stopped) | (8.9), (8.10) | `scripts/mil_runs/run_local_fm.sh` (`ENCODER=reve5f`), job `RV5F_LN_L1` of `scripts/mil_runs/submit_grid.sh` |
| Five folds: fetch, score, compare with the P4 and REVE ensembles | (14.1)–(14.3) | `scripts/mil_runs/eval_feature_folds.sh`, `scripts/feature_pair_compare.py` (`table`, `signed`) |
| Training diagnostics of the folds (Table 14.8) | (14.4), (14.5) | `scripts/overfit_report.py`, `labram/eval/overfit.py::analyze` |
| The ensembles after the reports' age-bias corrections | (14.6)–(14.8) | `scripts/feature_bias_compare.py` (`add_fold_models`, `tables`, `curves`), `labram/eval/fm_compare.py::report_corrections` |
| Checkpoint checks of the REVE run with features (Table 8.2) | (8.11), (8.12) | `scripts/checkpoint_drift.py` |
| Reference numpy implementation (tested equal) | Sections 4–6 | `labram/features/extractors.py`, `tests/test_window_features.py` |

Run settings: `mil.window_features=handcrafted`, `mil.feature_dim=64`, `mil.feature_dropout=0.1`,
`mil.feature_fit_batches=50`, on top of the P4_L1 fold-0 configuration
(`scripts/mil_runs/run_local_p4_features.sh`).
