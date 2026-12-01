<div align="center">

# Xinye Cup 2026: Multimodal Dialogue Turn-Taking Prediction

**7-Source Multimodal Ensemble · REF Top-K Calibration · Acoustic Overlap & Backchannel Post-Processing**

<p>
  <img src="https://img.shields.io/badge/Competition-Xinye_Cup_2026-1d4ed8?style=flat-square" alt="Competition"/>
  <img src="https://img.shields.io/badge/Macro_F1-0.668080-16a34a?style=flat-square" alt="Macro F1"/>
  <img src="https://img.shields.io/badge/Audio-Whisper--large--v3-f97316?style=flat-square" alt="Whisper-large-v3"/>
  <img src="https://img.shields.io/badge/Text-Qwen3--0.6B-7c3aed?style=flat-square" alt="Qwen3-0.6B"/>
  <img src="https://img.shields.io/badge/Python-PyTorch_CUDA_12-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <a href="NOTICE.md"><img src="https://img.shields.io/badge/Notice-Source_%26_Terms-64748b?style=flat-square" alt="Notice"/></a>
</p>

<p>
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

<p>
  <a href="#task--inputs">Task & Inputs</a> ·
  <a href="#multimodal-architecture">Architecture</a> ·
  <a href="#temporal--activity-branches">Temporal & Activity</a> ·
  <a href="#training-objectives">Objectives</a> ·
  <a href="#seven-ensemble-members">7 Members</a> ·
  <a href="#ensemble--calibration">Fusion & Calibration</a> ·
  <a href="#post-processing-rules">Post-Processing</a> ·
  <a href="#quickstart--code-map">Code Map</a>
</p>

</div>

---

A pause in a phone call can mean the current speaker is about to continue, or the listener is ready to respond. The **Xinye Cup 2026 "Dialogue Turn-Taking Interaction Modeling"** semi-final asks models to read the past **30 seconds** of dual-channel audio, ASR transcripts, and historical event labels to predict which turn-taking events occur in the next **2 seconds**.

This solution models speech and text with **Whisper-large-v3 + Qwen3-0.6B**, combined with historical event states and an independent **Activity TCN** branch to produce seven probability predictions. Predictions are fused with per-class weights, thresholded via **REF top-k**, and refined with backchannel history and acoustic overlap rules. The final configuration **`v161_bc104`** achieves **0.668080 macro F1** on the semi-final evaluation.

| Item | Final Solution |
|---|---|
| History / Prediction Window | 30 s / 2 s |
| Time Grid | 80 ms per frame (375 history frames, 25 future frames) |
| Model Inputs | Dual-channel audio, ASR transcript, historical event labels |
| Model Outputs | 5 independent probabilities (`c`, `na`, `i`, `bc`, `t`) |
| Ensemble Members | 6 multimodal models + 1 Activity TCN |
| Decision Pipeline | Per-class weighted fusion → REF top-k → BC rule → I rule |
| Semi-Final Score | **0.668080 macro F1** (`v161_bc104`) |

> [!NOTE]
> This repository publishes solution code, configurations, and documentation only; competition datasets and model weights are not distributed. See [NOTICE.md](NOTICE.md) for provenance and third-party license notices.

---

## Task & Inputs

### Target Events in the 2-Second Future Window

| Output Column | Event | Meaning |
|---|---|---|
| `c` | Continue | Current speaker continues speaking |
| `na` | No Action | No dialogue event occurs |
| `i` | Incomplete Interruption | Listener attempts to interrupt without taking the turn |
| `bc` | Backchannel | Short listener feedback / acknowledgement |
| `t` | Turn Shift | Speaking turn transitions to the other speaker |

<div align="center">
  <img src="assets/conversation-timeline.svg" alt="30s history window and 2s future prediction timeline" width="95%"/>
</div>

Because multiple events can occur sequentially within the 25 future frames, the primary task predicts five independent binary targets via sigmoid:

$$
y_c=\mathbb{1}\left[\exists k\in\{0,\ldots,24\}:\ell_{t+k}=c\right].
$$

> [!IMPORTANT]
> Training labels are indexed as `C=0, T=1, BC=2, I=3, NA=4`, whereas exported probabilities and submission CSV columns follow **`c, na, i, bc, t`**. Always map by event name.

### Three Complementary Modalities

- **Dual-Channel Audio**: 8 kHz telephony audio resampled to 16 kHz (480,000 samples per 30 s channel), encoded separately by a shared Whisper-large-v3 encoder.
- **ASR Transcripts**: Time-windowed utterances with speaker tags, up to 256 tokens fed into `Qwen3-0.6B` with attention pooling over the trailing 30% of the sequence.
- **Historical Event Labels**: Regular models encode both the full 375-frame history and the final 50 frames (4 s) via 1D CNNs into a 128-dim representation.

---

## Multimodal Architecture

<div align="center">
  <img src="assets/multimodal-architecture.svg" alt="Multimodal member architecture combining audio, text, and history state" width="95%"/>
</div>

Each 30 s channel yields ~1,500 frames × 1,280 dims from the LoRA-adapted Whisper-large-v3 encoder. Regular members aggregate dual channels in two ways:

- `main`: frame-wise average across channels followed by attention pooling over the trailing 300 frames (6 s).
- `stride5`, `textlora`, `s123_heavy`, `s124_aggressive`: pool each channel's trailing 300 frames independently into $u_0, u_1$, then concatenate mean and absolute difference:

$$
u_{\mathrm{mean}}=\frac{u_0+u_1}{2},\qquad
u_{\mathrm{diff}}=|u_0-u_1|,\qquad
a=\mathrm{GELU}\left(\mathrm{LayerNorm}\left(W_a[u_{\mathrm{mean}};u_{\mathrm{diff}}]+b_a\right)\right).
$$

The concatenated vector $f=[a;t;h]\in\mathbb{R}^{2432}$ passes through a `2432 → 512 → 128 → 5` GELU MLP with dropout to output five logits.

---

## Temporal & Activity Branches

<div align="center">
  <img src="assets/temporal-branches.svg" alt="Two temporal branches: tail25 Transformer and Activity TCN" width="95%"/>
</div>

- **`tail25`**: Downsamples each channel's 1,500 Whisper frames (conv1d `k=4, s=4`) to align with the 375-frame label grid, concatenates both channels, their absolute difference, and frame-level history embeddings, runs a 2-layer 6-head Transformer (384-dim), and applies a learnable cross-attention query over the final 25 frames (2 s) before fusing with the 1,024-dim text vector.
- **`activity_tcn`**: Operates purely on **62-dim frame-level activity features** (dual-channel energy, peak, VAD masks, overlap/silence states, ASR activity, short responses, character density) without historical event labels, using 6 residual dilated TCN blocks (`dilation = 1, 2, 4, 8, 16, 32`) and four-way temporal pooling (`512-dim`).

---

## Training Objectives

Multimodal members optimize a composite objective:

$$
\mathcal{L}=\mathcal{L}_{\mathrm{ASL}}+
\lambda_{\mathrm{chunk}}\mathcal{L}_{\mathrm{chunk}}+
\lambda_{\mathrm{future}}\mathcal{L}_{\mathrm{future}}+
\lambda_{\mathrm{extra}}\mathcal{L}_{\mathrm{extra}}.
$$

- **Robust Asymmetric Loss ($\mathcal{L}_{\mathrm{ASL}}$)**: Negative focusing exponent `4`, positive `0`, margin `0.05`, negative scale `1.5`, with optional per-class positive weights.
- **ChunkAux ($\mathcal{L}_{\mathrm{chunk}}$)**: Frame-level CE (label smoothing `0.1`) over the 375 historical frames, decayed `0.5 → 0.3 → 0.1` at epochs 5 and 15.
- **FutureAux ($\mathcal{L}_{\mathrm{future}}$)**: Enabled on `textlora` and `tail25` (weight `0.3`) to predict frame labels at `+400, +800, +1200, +2000 ms`.
- **Member-Specific Losses & Mix2**: `textlora` adds weighted BC BCE (`pos_weight=20`); `tail25` adds single-positive CE; fused features use Mix2 (`p=0.5`, `alpha=0.4`, up to 3 samples).

---

## Seven Ensemble Members

Full member specifications are recorded in [member-architecture.json](docs/member-architecture.json) and [configuration.md](docs/configuration.md).

| Member | Audio / Temporal Backbone | Text Backbone | Stride | Extra Training Terms |
|---|---|---|---|---|
| `main` | Dual-channel frame mean, tail pooling | Frozen | 25 frames (2 s) | ChunkAux |
| `stride5` | Per-channel pooling, mean + abs-diff | Frozen | 5 frames (0.4 s) | ChunkAux |
| `textlora` | Per-channel pooling, mean + abs-diff | LoRA (`r=8, α=16`) | 25 frames (2 s) | ChunkAux, FutureAux, BC BCE |
| `tail25` | 375-frame Transformer + tail-25 query | Frozen | 25 frames (2 s) | ChunkAux, FutureAux, single-pos CE |
| `activity_tcn` | 62-dim activity features, 6 dilated TCN blocks | ASR activity features | 25 frames (2 s) | Multi-horizon auxiliary head |
| `s123_heavy` | Per-channel pooling, mean + abs-diff (`q/v` LoRA) | Frozen | 25 frames (2 s) | ChunkAux, class positive weights |
| `s124_aggressive` | Per-channel pooling, mean + abs-diff (`q/v` LoRA) | Frozen | 25 frames (2 s) | ChunkAux, stronger class weights |

---

## Ensemble & Calibration

<div align="center">
  <img src="assets/ensemble-and-calibration.svg" alt="Per-class seven-source fusion weights and calibration overview" width="95%"/>
</div>

### Per-Class Weighted Fusion

$$
p_{i,c}=\sum_{m=1}^{7}w_{m,c}p_{i,c}^{(m)},\qquad \sum_{m=1}^{7}w_{m,c}=1.
$$

| Member | `c` | `na` | `i` | `bc` | `t` |
|---|---:|---:|---:|---:|---:|
| `main` | 0.16 | 0.00 | 0.05 | 0.07 | 0.20 |
| `stride5` | 0.50 | 0.20 | 0.20 | 0.10 | 0.50 |
| `textlora` | 0.00 | 0.00 | 0.10 | 0.10 | 0.00 |
| `tail25` | 0.00 | 0.36 | 0.00 | 0.05 | 0.00 |
| `activity_tcn` | 0.14 | 0.14 | 0.05 | 0.04 | 0.10 |
| `s123_heavy` | 0.10 | 0.20 | 0.25 | 0.32 | 0.10 |
| `s124_aggressive` | 0.10 | 0.10 | 0.35 | 0.32 | 0.10 |

### REF Top-K Binarization

For each class $c$ over $N$ segments, the top $K_c = \mathrm{round}(N \cdot \mathrm{REF}_c)$ samples by fused probability are set to `1`:

| Class | `c` | `na` | `i` | `bc` | `t` |
|---|---:|---:|---:|---:|---:|
| `REF` | 0.987 | 0.780 | 0.150 | **0.104** | 0.450 |

---

## Post-Processing Rules

<div align="center">
  <img src="assets/calibration-example.svg" alt="Example of filtering BC predictions from fused probability" width="95%"/>
</div>

Two precision-oriented rules filter low-confidence `bc` and `i` candidates sequentially without adding back new positives:

- **BC Rule** ([`bc_refractory_rule.json`](rules/bc_refractory_rule.json)): Flip `bc = 1 → 0` when historical BC frame ratio `>= 0.05` AND fused BC probability `<= 0.6496687978506088`.
- **I Rule** ([`i_overlap_rule.json`](rules/i_overlap_rule.json)): Extract frame-level overlapped-speech probability with `callhome-zho` and flip `i = 1 → 0` when trailing 5 s mean overlap `ov_last5s <= 0.07141737639904025` AND fused I probability `<= 0.7409622341394421`.

---

## Quickstart & Code Map

### Environment Setup

Install dependencies inside a **PyTorch + CUDA 12.x** environment (e.g., `pytorch:2.8.0-cuda12.4-cudnn9`):

```bash
git clone https://github.com/Past-Tang/xinye-best-solution.git
cd xinye-best-solution
pip install -r requirements.txt
```

### Run 7-Source Fusion

```bash
python code/tools_fusion_to_csv.py \
  --test_probs main.npy stride5.npy textlora.npy tail25.npy activity.npy s123.npy s124.npy \
  --test_ids main_ids.txt stride5_ids.txt textlora_ids.txt tail25_ids.txt activity_ids.txt s123_ids.txt s124_ids.txt \
  --weights_json rules/fusion_weights_7src_v30_nospecaug.json \
  --out_probs fused.npy \
  --out_csv submission_base.csv \
  --out_ids fused_ids.txt
```

Then run [`tools_bc_refractory_rule.py`](code/tools_bc_refractory_rule.py) and [`tools_i_overlap_rule.py`](code/tools_i_overlap_rule.py) sequentially on `submission_base.csv`. Model checkpoint inventory is listed in [model-files.json](docs/model-files.json).

### Repository Modules

| Module | File | Highlights |
|---|---|---|
| Dataset & Targets | [dataset.py](code/_lib/src/data/dataset.py) | 30 s / 2 s windowing & 5-class mapping |
| Multimodal Model | [model.py](code/model/model.py) | Dual-channel Whisper, Qwen3, history fusion |
| Temporal Model | [temporal_model.py](code/model/temporal_model.py) | 375-frame Transformer & tail-25 cross-attention |
| Activity TCN | [tools_activity_tcn_train.py](code/tools_activity_tcn_train.py) | 62-dim activity features & dilated residual TCN |
| Loss & Augmentation | [losses.py](code/model/losses.py), [mix2.py](code/model/mix2.py) | ASL, auxiliary heads, fused-feature Mix2 |
| Train / Infer | [train.py](code/train.py), [infer.py](code/infer.py) | Training loop & per-member inference |
| Fusion & Rules | [tools_fusion_to_csv.py](code/tools_fusion_to_csv.py), [tools_acoustic_overlap.py](code/tools_acoustic_overlap.py) | Weighted fusion, REF top-k, acoustic overlap |
| Configs & Rules | [configuration.md](docs/configuration.md), [fusion_weights_7src_v30_nospecaug.json](rules/fusion_weights_7src_v30_nospecaug.json) | Member configs & calibrated rule thresholds |
