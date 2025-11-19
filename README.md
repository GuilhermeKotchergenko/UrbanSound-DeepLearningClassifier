# UrbanSound-DeepLearningClassifier
Project for the course "Machine Learning 2" @ University of Porto, Bachelors in Artificial Intelligence and Data Science

Open in Colab: https://colab.research.google.com/github/GuilhermeKotchergenko/UrbanSound-DeepLearningClassifier/blob/main/trabalhoAC2.ipynb

## Run on Google Colab

1) Clone the repo and install dependencies (run in a new Colab cell):

```bash
!git clone https://github.com/GuilhermeKotchergenko/UrbanSound-DeepLearningClassifier.git
%cd UrbanSound-DeepLearningClassifier
!pip install -r requirements.txt
```

2) Make the dataset available at `dataset/UrbanSound8K/`

Mount Google Drive and symlink your copy:
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
# Adjust the source path if your Drive location differs
mkdir -p dataset
ln -s \
  "/content/drive/MyDrive/dataset/UrbanSound8K" \
  "dataset/UrbanSound8K"

# Quick check
ls -lah dataset/UrbanSound8K/metadata/UrbanSound8K.csv
```

3) Open and run the notebook

- Direct link: https://colab.research.google.com/github/GuilhermeKotchergenko/UrbanSound-DeepLearningClassifier/blob/main/trabalhoAC2.ipynb
- Ensure the current working directory in Colab is the repo root (use `%pwd` / `%cd`).
- The notebook expects the dataset at `dataset/UrbanSound8K/` as prepared above.
