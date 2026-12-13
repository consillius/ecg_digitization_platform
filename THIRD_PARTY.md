# Third-party material

This project's own code is licensed under Apache-2.0 (see LICENSE). It builds on the software and data below. Each keeps its own licence. The table says
where each part is used, and whether any of it is in this repository or in the published model.

| Component | How this project uses it | In this repository? | Licence |
|---|---|---|---|
| [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer), commit `345f44e` (v1.9.4), code and U-Net weights | Digitizes every page, at training time (to make the error labels) and at run time | No. `make setup` fetches it into `vendor/` (`scripts/fetch_digitizer.sh`) | CC BY-SA 4.0 |
| [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) (v2; subsets D0 and D1) | Training, calibration and test images | 5 unchanged images in `demo/inputs/`. Images made from its pages: `docs/images/`, overlays in `evidence/`, `research_paper/runtime_examples/` and figures (see the note below) | CC BY-ND 4.0, as given in the dataset's Kaggle metadata |
| [PTB-XL](https://physionet.org/content/ptb-xl/) | Ground-truth signals of subset D0. Synthetic test pages printed from its records (`tests/synth_pages.py`, `tests/golden/`) | Golden test renders made from PTB-XL records | CC BY 4.0 (PhysioNet) |
| [timm](https://github.com/huggingface/pytorch-image-models) and its `convnext_tiny.fb_in22k_ft_in1k` weights | The inspector's backbone; training started from these ImageNet weights | No. Installed from PyPI; the pretrained weights are downloaded by timm | timm: Apache-2.0. Weights: see the timm model card |
| Python packages in `requirements/*.txt` (PyTorch, NumPy, OpenCV, LightGBM, wfdb and others) | Runtime and training dependencies | No. Installed by `make setup` | Each package's own licence |

## Open question: derived images under CC BY-ND

CC BY-ND 4.0 allows sharing the material unchanged, with attribution. It does not allow
distributing adapted material. Resized copies, overlays and figures made from ECG-Image-Database
pages may count as adapted material. So may a model trained on those pages; that question is not
settled. Before this repository or the model is made public, either obtain permission from the
dataset's authors, or replace the derived example images with pages from a source that allows
adaptation, such as synthetic pages printed from PTB-XL.

## Citations

**Open-ECG-Digitizer.** E. Stenhede, A. M. Bjørnstad and A. Ranjbar, "Digitizing Paper ECGs at
Scale: An Open-Source Algorithm for Clinical Research," *npj Digital Medicine*, 2026.
doi:[10.1038/s41746-025-02327-1](https://doi.org/10.1038/s41746-025-02327-1)

**ECG-Image-Database.** M. A. Reyna, Deepanshi, J. Weigle, Z. Koscova, K. Campbell,
K. K. Shivashankara, S. Saghafi, S. Nikookar, M. Motie-Shirazi, Y. Kiarashi, S. Seyedi,
G. D. Clifford and R. Sameni, "ECG-Image-Database: A Dataset of ECG Images with Real-World Imaging
and Scanning Artifacts; A Foundation for Computerized ECG Image Digitization and Analysis,"
arXiv:2409.16612, 2024. doi:[10.48550/arXiv.2409.16612](https://doi.org/10.48550/arXiv.2409.16612)

**PTB-XL.** P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek and
T. Schaeffter, "PTB-XL, a Large Publicly Available Electrocardiography Dataset," *Scientific Data*,
vol. 7, p. 154, 2020. doi:[10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)

**PhysioNet.** A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a
New Research Resource for Complex Physiologic Signals," *Circulation*, vol. 101, no. 23,
pp. e215–e220, 2000. doi:[10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215)

**ConvNeXt.** Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the
2020s," *CVPR*, 2022, pp. 11976–11986. doi:[10.1109/CVPR52688.2022.01167](https://doi.org/10.1109/CVPR52688.2022.01167)

**Learn then Test** (the calibration method). A. N. Angelopoulos, S. Bates, E. J. Candès,
M. I. Jordan and L. Lei, "Learn Then Test: Calibrating Predictive Algorithms to Achieve Risk
Control," *The Annals of Applied Statistics*, vol. 19, no. 2, pp. 1641–1662, 2025.
doi:[10.1214/24-AOAS1998](https://doi.org/10.1214/24-AOAS1998)
