# Dataset Attribution

## Original Dataset

- Title: PCoE Turbofan Engine Degradation Simulation
- Creator: National Aeronautics and Space Administration (NASA)
- Publisher: NASA Diagnostics and Prognostics Group
- Year: 2008
- Version: v2
- DOI: 10.5281/zenodo.15346912
- Source: https://zenodo.org/records/15346912
- License: Creative Commons Attribution 4.0 International
- License URL: https://creativecommons.org/licenses/by/4.0/

## Dataset Verification

The original FD001 training, test and RUL files were
verified to be byte-identical to the Zenodo reference.

## Data Processing

This project uses the FD001 subset with:

- Engine-level training and validation splitting
- Feature selection
- Min-Max normalization
- Sliding windows of 30 cycles
- 16 input features
- RUL capping at 125 cycles

The processed dataset, scaler and trained model
checkpoints are derived from the original dataset.

## Disclaimer

This project is intended for educational and research
purposes. It is not certified for operational aviation
maintenance or safety-critical decisions.

NASA does not endorse this project.

The dataset license does not automatically determine
the license of the project source code or model weights.
