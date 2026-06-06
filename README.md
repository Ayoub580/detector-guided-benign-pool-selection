# Detector-Guided Benign Pool Selection for Malware Evasion

This repository contains the core code used for the paper:

**Detector-Guided Benign Pool Selection for Black-Box Malware Evasion: A Comparative Study on MalConv and EMBER**

The code implements detector-guided benign pool construction inside a
GAMMA-style black-box malware evasion attack. The attack mechanism, genetic
optimizer, query budgets, and payload regularization are kept fixed; only the
benign section pool construction strategy is changed.

## Repository Contents

```text
src/
  attack_paper_sweep.py          # MalConv attack sweep
  attack_paper_sweep_ember.py    # EMBER-GBDT attack sweep
  reproducibility_check.py       # Dependency check and example commands

requirements.txt
```

## Safety Notice

This repository does not include malware samples, benign PE files, generated
adversarial binaries, model weights, or VirusTotal API keys.

Run experiments only in an isolated malware-analysis environment. Do not
execute unknown PE files on a host machine.

## Installation

```bash
pip install -r requirements.txt
```

Some dependencies, especially `secml-malware`, `lief`, EMBER, PyTorch/CUDA,
and `python-magic`, may require system-specific installation.

## Reproducibility Check

```bash
python src/reproducibility_check.py
```

This checks whether the required Python modules can be imported and prints the
canonical commands used for the MalConv and EMBER-GBDT experiments.

## MalConv Experiment

```bash
python src/attack_paper_sweep.py \
  --benign-dir /path/to/benign_pe_files \
  --malware-dir /path/to/malconv_malware_300 \
  --output-dir paper_sweep_results \
  --threshold 0.5 \
  --population-size 10 \
  --subsets random75,top75,top50,top20,top10 \
  --lambda-values 1e-3,1e-5,1e-7,1e-9 \
  --query-budgets 10,50,100,200 \
  --seed 42 \
  --save-evaded
```

## EMBER-GBDT Experiment

```bash
EMBER_MODEL_PATH=/path/to/ember_model_2018.txt \
python src/attack_paper_sweep_ember.py \
  --benign-dir /path/to/ember_valid_benign_1855 \
  --malware-dir /path/to/ember_valid_malware_300 \
  --output-dir paper_sweep_ember_results \
  --threshold-mode fixed \
  --threshold 0.0060 \
  --population-size 10 \
  --subsets random75,top75,top50,top25,top10 \
  --lambdas 1e-3,1e-5,1e-7,1e-9 \
  --query-budgets 10,50,100,200 \
  --seed 42 \
  --save-evaded
```

## Data Availability

The paper uses Windows PE malware and benign files. These files are not
redistributed in this repository for legal, ethical, and safety reasons.

To reproduce the experiments, prepare local folders containing:

```text
/path/to/benign_pe_files
/path/to/malconv_malware_300
/path/to/ember_valid_benign_1855
/path/to/ember_valid_malware_300
```

## Notes

The repository is intended to support reproducibility of the attack
implementation and experimental protocol. Exact numerical reproduction also
depends on the local dataset, model files, package versions, CUDA
availability, and PE parsing behavior.
