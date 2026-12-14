<h1 align="center">CrackConcord</h1>

<h3 align="center">
[AAAI 2027] CrackConcord: Evidence-Negotiated Semi-Supervised Vision-RWKV for Lightweight Multimodal Crack Segmentation
</h3>

<p align="center">
  Hanxu Zhang, Chen Jia, Hui Liu, Xu Cheng*, Fan Shi<br>
  Tianjin University of Technology, China
</p>

<p align="center">
  🖐😭🤚 🌟 If this work is useful to you, please give this repository a Star! 🌟 🖐😭🤚
</p>

<p align="center">
  <a href="https://github.com/zhxhzy/CrackConcord">
    <img src="https://img.shields.io/badge/Code-GitHub-black" alt="GitHub">
  </a>
  <img src="https://img.shields.io/badge/Conference-AAAI%202027-blue" alt="AAAI 2027">
  <img src="https://img.shields.io/badge/Parameters-0.80M-brightgreen" alt="Parameters">
  <img src="https://img.shields.io/badge/FLOPs-17.77G-orange" alt="FLOPs">
  <!-- Add the official paper/arXiv and license badges once confirmed. -->
</p>

---

## 📜 News

- 🎉 We are delighted to announce that our paper has been accepted by **AAAI 2027**!
- 📦 Code and usage instructions will be released in this repository.

<!-- Add the exact acceptance date, code release date, and paper link when available. -->

---

## 🔥 Overview

<div align="center">
  <img src="figures/Overview.png" width="850" alt="Overall framework of CrackConcord">
</div>

Achieving robust pixel-level crack segmentation with limited annotated multimodal data and low computational cost remains challenging in structural inspection. Existing semi-supervised methods typically propagate pseudo labels from a single fused prediction, making them vulnerable to cross-modal noise, unreliable auxiliary responses, and confirmation bias in sparse crack regions. To address these limitations, we propose **CrackConcord**, a lightweight semi-supervised Vision-RWKV framework for multimodal crack segmentation.

CrackConcord consists of three main components:

- **Conservation-Guided Topology Navigator (CGTN):** A two-stage encoder that integrates Flow-Consistent Topology Regularization (FCTR) into Vision-RWKV. Flow-aware directional diffusion and recovery encourage long-range crack continuity while preserving thin structural details.
- **Reliability-Guided Cross-Modal Purification (RGCP):** An RGB-anchored decoder that employs Reliability-Gated Wavelet Dynamic Convolution (RGWDConv) to verify, refine, and selectively inject reliable auxiliary responses while suppressing cross-modal noise.
- **Evidence-Negotiated Pseudo-Label Consensus (ENPC):** A semi-supervised learning strategy that reconciles fused, RGB, and representative auxiliary predictions, allowing confident modality-specific evidence to correct uncertain fused pseudo labels and mitigate confirmation bias.

Extensive experiments on IRTCrack, CrackDepth, and CrackPolar demonstrate the effectiveness of CrackConcord under limited-label settings. With only **25% labeled training data**, CrackConcord achieves an F1 score of **0.8724** and an mIoU of **0.8643** on IRTCrack, and an F1 score of **0.8225** and an mIoU of **0.8481** on CrackDepth, using only **0.80M parameters** and **17.77G FLOPs** for dual-modal inputs.

---

## 🛠️ Installation

The experiments were conducted on Ubuntu 22.04 LTS with PyTorch 2.1.2 and an NVIDIA RTX 4090 GPU.

Create a dedicated environment and install PyTorch:

```bash
conda create -n crackconcord -y
conda activate crackconcord
# Install a Python version supported by the released project dependencies.
# Then install PyTorch 2.1.2 and its matching CUDA build.
```

The remaining dependencies and RWKV operator setup instructions will be provided with the code release.

<!-- Maintainers: add the verified Python/CUDA versions, pip commands, requirements.txt and RWKV build instructions before release. -->

---

## 📁 Dataset Preparation

CrackConcord is evaluated on three multimodal crack segmentation datasets:

| Dataset | Modalities | Number of samples |
| :--- | :--- | ---: |
| IRTCrack | RGB + Infrared | 448 |
| CrackDepth | RGB + Depth | 655 |
| CrackPolar | RGB + Four-angle polarization + AOP + DOP | 986 |

Create a `data/` directory to store the datasets. A suggested top-level organization is:

```text
data/
├── IRTCrack/
├── CrackDepth/
└── CrackPolar/
```

The exact image, mask, and labeled/unlabeled split structure will be specified with the released data loaders. Please configure the dataset root paths before training.

---

## 🚀 Training

CrackConcord adopts an EMA teacher–student framework. The teacher processes weakly augmented unlabeled samples, while the student receives strongly augmented samples. ENPC negotiates multimodal evidence to generate reliable unlabeled supervision.

The default experimental settings in the paper are:

| Configuration | Setting |
| :--- | :--- |
| Input resolution | 512 × 512 |
| Batch size | 1 |
| Training epochs | 65 |
| Optimizer | AdamW |
| Initial learning rate | 1e-3 |
| Final learning rate | 1e-6 |
| Weight decay | 0.01 |
| Learning rate scheduler | PolyLR |
| Default labeled data ratio | 25% |
| GPU | NVIDIA RTX 4090 |

The training commands and configuration files will be provided with the code release.

<!-- Maintainers: insert the actual training entry point and supported command-line arguments here. -->

---

## 📊 Evaluation

We use four metrics to evaluate segmentation performance: Optimal Dataset Scale (ODS), Optimal Image Scale (OIS), F1 Score, and mean Intersection over Union (mIoU).

Inference commands, pretrained checkpoints, and evaluation scripts will be documented with the code release.

<!-- Maintainers: insert verified inference/evaluation commands and checkpoint links here. -->

---

## 🖼️ Visualization

Some qualitative visualization results are shown below.

<div align="center">
  <img src="figures/visual.png" width="850" alt="Qualitative comparison on IRTCrack, CrackDepth, and CrackPolar">
</div>

Visual comparison of typical crack segmentation results under dual-modal and multimodal inputs. Red boxes highlight critical regions, and green boxes mark noisy regions. CrackConcord preserves thin crack structures and reduces unreliable responses across different sensing modalities.

---

## 🏗️ Quantitative Results

### 🟢 Part 1: IRTCrack & CrackDepth

Comparison with 13 state-of-the-art methods. Fully supervised (FS) methods use 100% of the training labels, while semi-supervised (SSL) methods use only 25%.

| Type | Method | IRT ODS | IRT OIS | IRT F1 | IRT mIoU | Depth ODS | Depth OIS | Depth F1 | Depth mIoU | FLOPs | Params | Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FS | CMNeXT | 0.8256 | 0.8299 | 0.8406 | 0.8508 | 0.8031 | 0.8063 | 0.8026 | 0.8352 | 44.76G | 57.63M | 660MB |
| FS | CMX | 0.8184 | 0.8244 | 0.8468 | 0.8463 | 0.8017 | 0.8032 | 0.8032 | 0.8336 | 56.99G | 66.56M | 762MB |
| FS | CAINet | 0.8216 | 0.8294 | 0.8367 | 0.8453 | 0.8054 | 0.8080 | 0.8044 | 0.8358 | 37.28G | 10.31M | 138MB |
| FS | PrimKD | 0.8271 | 0.8345 | 0.8457 | 0.8518 | 0.8010 | 0.8082 | 0.8013 | 0.8338 | 114.42G | 139.85M | 1597MB |
| FS | SSRS | 0.8198 | 0.8274 | 0.8420 | 0.8441 | 0.8143 | 0.8158 | 0.8133 | 0.8425 | 679.09G | 615.64M | 7322MB |
| FS | Sigma | 0.8260 | 0.8322 | 0.8545 | 0.8513 | 0.8168 | 0.8176 | 0.8147 | 0.8437 | 63.43G | 41.68M | 553MB |
| FS | LIDAR | 0.8305 | 0.8316 | 0.8625 | 0.8548 | 0.8213 | 0.8237 | 0.8204 | 0.8465 | 33.33G | 5.35M | 78MB |
| SSL | CorrMatch | 0.8253 | 0.8416 | 0.8518 | 0.8493 | 0.8117 | 0.8135 | 0.8079 | 0.8402 | 102.14G | 63.85M | 1127MB |
| SSL | RankMatch | 0.8312 | 0.8466 | 0.8591 | 0.8540 | 0.8189 | 0.8264 | 0.8180 | 0.8447 | 297.54G | 64.10M | 770MB |
| SSL | S4Former | 0.8071 | 0.8253 | 0.8339 | 0.8361 | 0.7733 | 0.7856 | 0.7723 | 0.8126 | 37.68G | 48.92M | 588MB |
| SSL | Dycon | 0.7574 | 0.7792 | 0.7913 | 0.8040 | 0.6803 | 0.7012 | 0.7061 | 0.7634 | 18.72G | 3.14M | 41MB |
| SSL | RD-Net | 0.7330 | 0.7560 | 0.7741 | 0.7850 | 0.6850 | 0.7085 | 0.7077 | 0.7597 | 61.71G | 49.73M | 598MB |
| SSL | UniMatch-V2 | 0.8177 | 0.8321 | 0.8407 | 0.8439 | 0.7837 | 0.7949 | 0.7813 | 0.8196 | 72.92G | 46.14M | 565MB |
| SSL | **CrackConcord (Ours)** | **0.8450** | **0.8603** | **0.8724** | **0.8643** | **0.8240** | **0.8318** | **0.8225** | **0.8481** | **17.77G** | **0.80M** | **38MB** |

---

### 🔵 Part 2: CrackPolar

Comparison across four polarization modality configurations. FS and SSL denote fully supervised and semi-supervised learning, respectively. Let P4 denote the four polarization images at 0°, 45°, 90°, and 135°.

#### RGB + P4

| Method | ODS | OIS | F1 | mIoU | FLOPs | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CorrMatch (SSL) | 0.7173 | 0.7395 | 0.7064 | 0.7763 | 200.21G | 134.38M |
| RD-Net (SSL) | 0.7540 | 0.7781 | 0.7429 | 0.7992 | 154.27G | 124.33M |
| Dycon (SSL) | 0.6426 | 0.6748 | 0.6475 | 0.7390 | **31.93G** | 6.68M |
| S4Former (SSL) | 0.7349 | 0.7552 | 0.7230 | 0.7866 | 86.95G | 121.51M |
| LIDAR (FS) | 0.7503 | 0.7543 | 0.7383 | 0.8015 | 83.34G | 13.35M |
| **CrackConcord (Ours)** | **0.7720** | **0.7960** | **0.7607** | **0.8119** | 46.62G | **1.94M** |

#### RGB + P4 + AOP

| Method | ODS | OIS | F1 | mIoU | FLOPs | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CorrMatch (SSL) | 0.7660 | 0.7814 | 0.7501 | 0.8077 | 232.91G | 157.89M |
| RD-Net (SSL) | 0.7333 | 0.7576 | 0.7223 | 0.7858 | 185.12G | 149.19M |
| Dycon (SSL) | 0.6290 | 0.6661 | 0.6424 | 0.7314 | **36.34G** | 7.86M |
| S4Former (SSL) | 0.7337 | 0.7527 | 0.7234 | 0.7862 | 103.37G | 145.70M |
| LIDAR (FS) | 0.7576 | 0.7647 | 0.7467 | 0.8023 | 100.01G | 16.01M |
| **CrackConcord (Ours)** | **0.7738** | **0.7825** | **0.7606** | **0.8132** | 56.23G | **2.33M** |

#### RGB + P4 + DOP

| Method | ODS | OIS | F1 | mIoU | FLOPs | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CorrMatch (SSL) | 0.7672 | 0.7818 | 0.7521 | 0.8084 | 232.91G | 157.89M |
| RD-Net (SSL) | 0.7525 | 0.7724 | 0.7431 | 0.7988 | 185.12G | 149.19M |
| Dycon (SSL) | 0.6735 | 0.7041 | 0.6768 | 0.7545 | **36.34G** | 7.86M |
| S4Former (SSL) | 0.7172 | 0.7383 | 0.7093 | 0.7764 | 103.37G | 145.70M |
| LIDAR (FS) | 0.7608 | 0.7633 | 0.7476 | 0.8044 | 100.01G | 16.01M |
| **CrackConcord (Ours)** | **0.7730** | **0.7828** | **0.7609** | **0.8129** | 56.23G | **2.33M** |

#### RGB + P4 + AOP + DOP

| Method | ODS | OIS | F1 | mIoU | FLOPs | Params |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CorrMatch (SSL) | 0.7682 | 0.7810 | 0.7551 | 0.8083 | 265.60G | 181.39M |
| RD-Net (SSL) | 0.7399 | 0.7616 | 0.7291 | 0.7900 | 215.97G | 174.06M |
| Dycon (SSL) | 0.6217 | 0.6564 | 0.6278 | 0.7291 | **40.75G** | 9.04M |
| S4Former (SSL) | 0.7368 | 0.7575 | 0.7275 | 0.7882 | 119.80G | 169.90M |
| LIDAR (FS) | 0.7588 | 0.7668 | 0.7479 | 0.8031 | 116.68G | 18.68M |
| **CrackConcord (Ours)** | **0.7739** | **0.7839** | **0.7609** | **0.8132** | 65.84G | **2.71M** |

---

### 🟣 Part 3: Performance under Different Labeled Data Ratios

CrackConcord maintains competitive performance on CrackDepth across six labeled data ratios, ranging from 5% to 90%. It achieves the highest mIoU at all six ratios among the methods compared in the paper and the highest or tied-highest F1.

| Labeled ratio | ODS | OIS | F1 | mIoU |
| :---: | ---: | ---: | ---: | ---: |
| 5% | 0.7961 | 0.8106 | 0.7940 | 0.8282 |
| 10% | 0.8043 | 0.8167 | 0.8042 | 0.8341 |
| **25%** | **0.8240** | **0.8318** | **0.8225** | **0.8481** |
| 50% | 0.8219 | 0.8295 | 0.8195 | 0.8468 |
| 70% | 0.8242 | 0.8311 | 0.8228 | 0.8481 |
| 90% | 0.8252 | 0.8323 | 0.8239 | 0.8491 |

The bold row indicates the default 25% labeled setting.

---

## 📜 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhang2027crackconcord,
  title={CrackConcord: Evidence-Negotiated Semi-Supervised Vision-RWKV for Lightweight Multimodal Crack Segmentation},
  author={Zhang, Hanxu and Jia, Chen and Liu, Hui and Cheng, Xu and Shi, Fan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## 📄 License

The code license will be specified in the `LICENSE` file upon release.

---

## 🙏 Acknowledgements

We sincerely thank the researchers whose work on Vision-RWKV, multimodal segmentation, and semi-supervised learning has inspired this research. We also thank the authors of the IRTCrack, CrackDepth, and CrackPolar datasets.

- [Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV)
- [SCRWKV](https://github.com/zhxhzy/SCRWKV)

This work was supported by the Beijing-Tianjin-Hebei Natural Science Foundation Cooperation Project under Grant 25JJJJC0009 and by the National Natural Science Foundation of China under Grants 62603498, 62603497, 62272342, and U23A20481.

---

## 📟 Contact

If you have any other questions, feel free to contact us at [zhanghanxu@stud.tjut.edu.cn](mailto:zhanghanxu@stud.tjut.edu.cn).

*Corresponding author: Xu Cheng ([xu.cheng@ieee.org](mailto:xu.cheng@ieee.org)).*
