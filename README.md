# Adversarial Crypto

**Research notebooks for *The Humble Model II: Adversarial AI in Crypto***  
By [Maedeh Torkian](https://medium.com/@maedeh.torkian)

> When a Bitcoin screening model starts getting things wrong, does its warning still help an analyst find the misses?

This series studies how machine-learning screening models behave when transaction patterns change and human review is limited. Each experiment links an essay to an executable notebook so readers can trace the claims back to the data, code, and saved results. It continues the questions about uncertainty and model awareness from [The Humble Model Series](https://github.com/Maee127/Adversarial-Notebooks).

## Start here

| Essay | What it covers | Read or run |
| --- | --- | --- |
| **1. When the warning stays quiet** | Introduces the series and asks when a model's warning can be trusted. | [Read on Medium](https://medium.com/@maedeh.torkian/when-the-warning-stays-quiet-adversarial-ai-in-crypto-markets-d72d57473c) |
| **2. The first detector** | Evaluates a Bitcoin screening model across two time windows and measures what its warnings recover under a fixed review budget. | [Browse the author's Medium essays](https://medium.com/@maedeh.torkian) · [Notebook with saved results](./%232/02_baseline_and_gate.ipynb) · [Open in Colab](https://colab.research.google.com/github/Maee127/Adversarial-Crypto/blob/main/%232/02_baseline_and_gate.ipynb) |

## What the first experiment found

The notebook uses the public **Elliptic Bitcoin transaction dataset**. It trains a 300-tree random forest on steps 1–29, selects the classifier's decision threshold on steps 30–34, and evaluates on steps 35–42 and 43–49. It compares two review rankings, confidence margin and tree disagreement, using approximately 10% of labelled cases in each test window. A logistic regression run provides a separate baseline check.

| Random forest, mean across five seeds | Steps 35–42 | Steps 43–49 |
| --- | ---: | ---: |
| Labelled illicit transactions | 914 | 169 |
| Illicit recall without referral | 84.3% | 1.8% |
| Silent miss rate without referral | 15.7% | 98.2% |
| Silent miss rate with either review ranking | 11.3% | 94.3% |

A **silent miss** is a transaction labelled illicit that gets a licit prediction and is left out of the review queue. The rate uses all labelled illicit transactions in the window as its denominator. In the later window, both rankings surfaced some of the forest's misses for review, while most misses remained outside the queue.

The review rate is set by design in each window. The results describe performance at that review budget on one labelled benchmark. A frozen review threshold would answer a separate question about how referral volume and usefulness change over time. Step 43 marks the shutdown reported by the dataset authors and serves as a comparison boundary.

## Reproduce the notebook

1. [Open Essay 2 in Colab](https://colab.research.google.com/github/Maee127/Adversarial-Crypto/blob/main/%232/02_baseline_and_gate.ipynb) and run the repository setup cell.
2. Download the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and use the notebook's upload cell. Place `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, and `elliptic_txs_edgelist.csv` together under `data/`.
3. Run the remaining cells in order. The notebook includes a compatibility cell for the raw features CSV and checks the published dataset counts before splitting the data.
4. Look in the runtime's `outputs/` directory for the metrics tables, run metadata, and figures.

The notebook includes a synthetic-data mode for development checks. Use the real dataset for comparisons with the essay.

## Repository layout

- [`#2/`](./%232/) contains the executed notebook for Essay 2.
- [`src/data.py`](./src/data.py) loads and validates the data and builds the time splits.
- [`src/experiment.py`](./src/experiment.py) builds the classifiers and runs the evaluation.
- [`src/gate.py`](./src/gate.py) computes bootstrap intervals.
- [`src/plots.py`](./src/plots.py) creates the experiment figures.
- [`src/synthetic.py`](./src/synthetic.py) generates synthetic data for development checks.

## References and license

- Weber et al. (2019), [*Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*](https://arxiv.org/abs/1908.02591).
- Repository code and documentation are available under the [MIT License](./LICENSE). The external dataset has its own terms.
