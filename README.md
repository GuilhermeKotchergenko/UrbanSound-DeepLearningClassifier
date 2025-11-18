# UrbanSound-DeepLearningClassifier
Project for the course "Machine Learning 2" @ University of Porto, Bachelors in Artificial Intelligence and Data Science

## Quick Start

1) Environment (choose one)

- Using pip
```bash
# from the repo root
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

- Using conda
```bash
conda create -n us8k python=3.11 -y
conda activate us8k
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

2) Dataset location

Place UrbanSound8K at:
```
dataset/
  UrbanSound8K/
    audio/
    metadata/UrbanSound8K.csv
```
Note: `dataset/` is ignored by Git and won’t be pushed.

3) Run the notebook

Open `trabalhoAC2.ipynb` and run cells.
- In VS Code: pick the interpreter/kernel that matches your environment (e.g., the virtualenv or `us8k`).
- Or launch JupyterLab from your environment:
```bash
jupyter lab
```

4) Deactivate the environment (when finished)

- Virtualenv (.venv):
```bash
deactivate
```
- Conda (us8k or base):
```bash
conda deactivate
```
If both were active (e.g., prompt shows `(.venv) (us8k)`), execute `deactivate` first, then `conda deactivate` (repeat until no env appears in the prompt).
