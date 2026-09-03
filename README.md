# VLOD-TTA: Test-Time Adaptation of Vision-Language Object Detectors

This is the repository for our paper: 

**VLOD-TTA: Test-Time Adaptation of Vision-Language Object Detectors**<br>
Atif Belal, Heitor R. Medeiros, Marco Pedersoli, Eric Granger

[arXiv](https://arxiv.org/pdf/2510.00458)

<p align="center">
<img src="vlodtta.png" width="95%" alt="Method overview">
</p>

## TL;DR
VLOD-TTA adapts VL-ODs (e.g., YOLO-World, Grounding DINO) at inference with IoU-weighted entropy and image-conditioned prompt selection, optimizing lightweight adapters while preserving zero-shot capability.

## News

 - Code for YOLO-World is released. Code for Grounding DINO will be released soon.

## Installation

Please follow the YOLO-World repository for installation and for downloading the pre-trained weights.

## Dataset Download

Please download the datasets and place them in the `dataset` folder.

## TTA

python tools/test.py configs/watercolor/vlodtta.py pretrained_models/yolo_world_s.pth

## Benchmarking

<p align="center">
<img src="results.png" width="95%" alt="Benchmarking results">
</p>

<p align="center">
<img src="det_viz.png" width="95%" alt="Detection visualizations">
</p>

## Citation

If you find our work helpful for your research, please consider citing the following BibTeX entry.

```bibtex
@misc{belal2025vlodtta,
      title={VLOD-TTA: Test-Time Adaptation of Vision-Language Object Detectors}, 
      author={Atif Belal and Heitor R. Medeiros and Marco Pedersoli and Eric Granger},
      year={2025},
      eprint={2510.00458},
      archivePrefix={arXiv},
}
```