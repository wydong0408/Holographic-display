
# Holographic Display

Official implementation of the Nature Communications paper:

> **End-to-end design for full-color and large field-of-view computational holographic displays**
> Yongdong Wang, Tong Yang, Dewen Cheng, Yongtian Wang
> *Nature Communications* 17, 11095 (2026). https://doi.org/10.1038/s41467-026-78029-3

This repository provides the source code for the end-to-end design of computational holographic displays, jointly optimizing the hologram phase, eyepiece optics, and component positions to correct chromatic dispersion, aberrations, and distortions for full-color, large-field-of-view near-eye holographic displays.

**Maintainer:** Yongdong Wang (first author), Beijing Institute of Technology. Issues and questions about reproducing the paper are welcome.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{wang2026endtoend,
    title   = {End-to-end design for full-color and large field-of-view computational holographic displays},
    author  = {Wang, Yongdong and Yang, Tong and Cheng, Dewen and Wang, Yongtian},
    journal = {Nature Communications},
    volume  = {17},
    pages   = {11095},
    year    = {2026},
    doi     = {10.1038/s41467-026-78029-3}
}
```

## Contents

- `hologram_synthesis.py` — complex hologram synthesis (2D/3D) from amplitude and depth maps
- `holo_display.py` — complete holographic display workflow
- `wave_propagation.py` — angular-spectrum wave propagation
- `baseline_algorithm.py` — conventional baselines (Gerchberg-Saxton, SGD, hybrid GS-SGD)

## Requirements

Python 3 with NumPy, SciPy, Pillow, and PyTorch (CUDA optional but recommended).
