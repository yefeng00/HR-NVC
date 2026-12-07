<div align="center">

# **HR-NVC** - **H**igh **R**esolution **N**eural **V**ideo **C**oding

</div>

<br>

<div align="center">

This repository contains our series of works on **HR-NVC**.

</div>

<br>

---

<br>

#### **DVC-SHBMM**: Deep Video Compression with Scaled Hierarchical Bi-directional Motion Model, MM24
- Proposes **scaled hierarchical motion compression** with parameter-shared motion codecs.
- Introduces the concept of **trustworthy motion modeling** to characterize the effectiveness of reference information.
#### **HR-NVC**: High Resolution Neural Video Coding with Bi-directional Confidence-Guided Reference Information Modeling, CVPR26, Highlight
- Systematically organizes and models reference signals across both temporal directions, enabling interpretable and efficient B-frame compression.
- Presents **the first NVC evaluated on 4K-resolution videos**.
- [Code](HR-NVC/)

<br>

---

<br>

## **Results**

Fidelity-oriented compression (PSNR):

<div align="center">
  <a href="figures/rd_3x3.pdf">
    <img src="figures/rd_3x3.png" alt="PSNR rate-distortion curves" width="900">
  </a>
</div>

Perceptual-quality-oriented compression (LPIPS and DISTS):

<div align="center">
  <a href="figures/rd_perc_3x4.pdf">
    <img src="figures/rd_perc_3x4.png" alt="Perceptual rate-distortion curves" width="1100">
  </a>
</div>

<br>

---

<br>

## **Citation**

If you find **DVC-SHBMM**, **HR-NVC**, or **HR-NVC++** helpful in your research, we kindly ask you to consider citing the following papers:

- **DVC-SHBMM**
  ```bibtex
  @inproceedings{ye2024shbmm,
    title={Deep Video Compression with Scaled Hierarchical Bi-directional Motion Model},
    author={Feng, Ye and Li, Zhang and Chuanmin, Jia},
    booktitle={In Proceedings of the 32nd ACM International Conference on Multimedia},
    year={2024}
  }
  ```

- **HR-NVC (CVPR 2026)**
  ```bibtex
  @inproceedings{ye2026hrnvc,
    title={High Resolution Neural Video Coding with Bi-directional Confidence-Guided Reference Information Modeling},
    author={Feng, Ye and Kai, Zhang and Li, Zhang and Chuanmin, Jia},
    booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year={2026}
  }
  ```

- **HR-NVC++ ([arXiv 2026](https://arxiv.org/abs/2611.15670))**
  ```bibtex
  @article{ye2026hrnvcpp,
    title={HR-NVC++: Unified Ultra-High-Resolution Neural Video Coding with Confidence-Guided Spatial-Temporal Cues},
    author={Feng Ye and Lijiong Chen and Kai Zhang and Li Zhang and Chuanmin Jia},
    journal={arXiv preprint arXiv:2611.15670},
    year={2026},
    url={https://arxiv.org/abs/2611.15670}
  }
  ```
