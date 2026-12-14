# SrRuO₃ Thin Film Deposition using Pulsed Laser Deposition (PLD)

This repository contains the source code, notebooks, and data analysis for the **deposition of Strontium Ruthenate (SRO) thin films on Strontium Titanate (STO)** substrates. It integrates structural analysis results obtained from **X-ray Diffraction (XRD)**, **Atomic Force Microscopy (AFM)**, and **plume dynamics imaging(PDI)** to correlate growth conditions with material quality. The project emphasizes the study of plume behavior during deposition, using **in-situ plume dynamic imaging** tools.

---

## Overview

The study focuses on:
- **Depositing SRO films on STO substrates** using the PLD technique.
- **Characterizing the film's structure and quality** through XRD, AFM, and PFM analysis.
- **Analyzing in-situ plume dynamics** to understand the relationship between plume behavior and film quality.

This repository provides:
- **Source code and Jupyter notebooks** for data visualization and analysis.
- **Scripts and examples for XRD and AFM data processing**, including domain structure and film quality assessment. Related package: (https://github.com/m3-learning/AFM-Learn.git, https://github.com/m3-learning/XRD-Learn.git)
- **Tools for analysis of plume dynamics imaging**. Related package: (https://github.com/m3-learning/Plume-Learn.git)

---

## Project Structure

```
/SrRuO3_Plume_Dynamics
│
├── notebooks/               # Jupyter notebooks for analysis and visualization
│   ├── xrd_analysis.ipynb   # XRD analysis of SRO thin films
│   ├── afm_analysis.ipynb   # AFM imaging and domain structure analysis
│   └── plume_analysis.ipynb # Plume dynamics and growth process analysis
│
├── data/                    # Raw and processed data from experiments
│   ├── AFM_PFM/             # AFM image data (.ibw, .png)
│   └── XRD_RSM/             # XRD data files (.xrdml)
│   └── Plumes/              # Plume imaging data (.tiff, .png)
│
├── figures/                 # Generated figures for result demonstration and visualization.
│
├── src/                     # Source code for data processing and analysis
│
├── requirements.txt         # Python dependencies
├── README.md                # Project overview (this file)
└── LICENSE                  # License information
```

## G5 growth parameters

The [corrected G5 record](metadata/G5_growth_parameters.csv) uses a laser
repetition rate of 5 Hz, confirmed by the person who recorded the run.
The growth log gives a thickness of 71.8 nm for 12,357 deposition pulses.
The corresponding average growth rate is 1.74 nm/min (71.8 × 5 × 60 / 12,357).
This calculation uses the thickness in the growth log. The Laue-fringe
estimate in the manuscript is reported separately.

## Rerun Notebook 3

Notebook 3 reads the paper dataset from `../data` by default. Set
`SRO_DATA_DIR` to a local directory containing `XRD_RSM/` and `AFM/` if
the Synology link is unavailable. The raw scans and AFM files are required
to rerun the notebook.

Set `SRO_FIGURES_DIR` to a writable export directory for the 600 dpi PNG,
SVG, and TIFF files. The default is `../figures/generated` from the notebook
directory. Git stores the compact paper [Figure 2 preview](jupyterbook/_build/html/_images/Figure2-XRD_RSM.png)
used by the published HTML. Keep full-resolution exports in external storage.
