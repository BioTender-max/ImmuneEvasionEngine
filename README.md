# ImmuneEvasionEngine

Pure Python tumor immune evasion analysis pipeline.

## Features
- Immune checkpoint expression scoring
- MHC-I/II antigen presentation analysis
- T cell exclusion signature (TGFb, VEGF, IDO1)
- Tumor mutational burden (TMB) estimation
- Immune evasion classification
- ICI response prediction

## Usage
```bash
pip install numpy scipy matplotlib
python immune_evasion_engine.py
```

## Results (300 tumors, 1500 genes)
- TMB-high: 60 tumors (20%)
- MHC-I loss: 41 tumors (13.7%)
- ICI predicted responders: 75 (25%)
