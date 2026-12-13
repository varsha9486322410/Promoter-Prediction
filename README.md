# Bacterial Promoter Prediction

A web app that predicts promoter regions across a bacterial genome using pretrained ProkBERT-based models.

## How it works

1. Upload a genome sequence (`.fasta`) and its gene annotations (`.gff` / `.gff3`).
2. The app takes the region upstream of each gene and scans it in 81 bp windows.
3. The selected model scores every window.
4. Positive windows are merged per gene, shown on screen and downloadable as text.

**Models:** general, *Escherichia coli*, *Staphylococcus* and *Acinetobacter*.

## Installation

```bash
git clone https://github.com/Varsha-Tamilselvan/Promoter-Prediction.git
cd Promoter-Prediction
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. Sample inputs are included: `Escherichia_coli.fasta` and `ecoli_gene.gff`.

If the model files download as small pointer files, install [Git LFS](https://git-lfs.com) and run `git lfs pull`.

## Tech stack

Python, Flask, PyTorch, Hugging Face Transformers, ProkBERT, Biopython, pandas

## License

[MIT](LICENSE)
