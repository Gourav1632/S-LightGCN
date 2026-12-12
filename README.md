# S-LightGCN

### Semantic-Aware LightGCN: When Do Textual Semantic Priors Help Graph Collaborative Filtering?

S-LightGCN is an extension of LightGCN that incorporates textual semantic information from item reviews into graph-based collaborative filtering.

The framework uses Sentence-BERT to generate semantic representations of item reviews, projects them into the collaborative embedding space, and integrates them with trainable item embeddings before standard LightGCN graph propagation.

This repository contains the implementation and experimental code associated with our research on the effectiveness of textual semantic priors in recommendation systems.

## Overview

Traditional graph-based collaborative filtering models such as LightGCN derive user and item representations primarily from user-item interaction topology.

Although effective, this approach may provide limited information for items with sparse interactions.

S-LightGCN explores whether textual information from item reviews can provide useful semantic priors for item representations.

The approach consists of:

- Extracting textual representations from item training reviews using Sentence-BERT.
- Projecting semantic representations into the collaborative embedding space.
- Integrating semantic priors with trainable item embeddings.
- Applying standard LightGCN graph propagation.

An important objective of this work is to investigate not only whether semantic information improves recommendation performance, but also the conditions under which it is beneficial.

## Model Architecture

```text
Item Training Reviews
         |
         v
Sentence-BERT Embeddings
         |
         v
Linear Projection
         |
         v
Semantic Item Prior
         |
         v
Integration with Trainable Item Embeddings
         |
         v
LightGCN Graph Propagation
         |
         v
Recommendation Prediction
```

## Key Features

- Semantic-aware item embedding initialization.
- LightGCN-based graph collaborative filtering.
- Sentence-BERT textual feature extraction.
- Bayesian Personalized Ranking (BPR) optimization.
- Validation-based hyperparameter selection.
- Shuffled-text control experiments.
- Evaluation across different item interaction frequencies.
- Recall@K and NDCG@K evaluation metrics.

## Datasets

Experiments are conducted using two datasets from the Amazon Reviews collection:

- Amazon Movies & TV, using the first 300,000 rows of the dataset file (a file
  prefix, not a random sample).
- Amazon Video Games 5-core, using the complete dataset file.

After preprocessing, the Movies & TV data has 47,755 users, 3,813 items, and
183,355 interactions; Video Games has 53,120 users, 17,356 items, and 373,556
interactions. Ratings of 4 or higher are treated as positive implicit feedback.
Duplicate user-item pairs are deduplicated by retaining the first positive
review, and users with fewer than two positive interactions are removed. Review
text is built from training reviews only.

## Experimental Protocol

The experiments use a standardized evaluation protocol involving:

- Deduplication of user-item interactions.
- Validation-based model and hyperparameter selection.
- Three independent training seeds.
- Training-only review text for semantic representation generation.
- Paired bootstrap confidence intervals.
- Shuffled-text controls to examine the contribution of item-specific semantic information.

## Results

The following values are reported in the manuscript submitted on December 12,
2026. Test metrics are means ± sample standard deviations across seeds 42, 43,
and 44. They are transcribed from the manuscript; the saved notebook outputs
have not been independently rerun to reproduce them.

### Overall test performance

#### Amazon Movies & TV

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Cold Recall@10 | Cold Recall@20 |
|---|---:|---:|---:|---:|---:|---:|
| BPR-MF | 0.0232 ± 0.0005 | 0.0377 ± 0.0014 | 0.0118 ± 0.0003 | 0.0155 ± 0.0003 | 0.0000 ± 0.0000 | 0.0003 ± 0.0006 |
| NGCF | 0.0642 ± 0.0003 | 0.0992 ± 0.0003 | 0.0344 ± 0.0008 | 0.0432 ± 0.0007 | 0.0065 ± 0.0006 | 0.0084 ± 0.0006 |
| LightGCN | 0.0742 ± 0.0005 | 0.1069 ± 0.0017 | 0.0430 ± 0.0004 | 0.0512 ± 0.0006 | 0.0074 ± 0.0015 | 0.0103 ± 0.0015 |
| S-LightGCN | **0.0884 ± 0.0023** | **0.1281 ± 0.0007** | **0.0503 ± 0.0012** | **0.0603 ± 0.0007** | **0.0103 ± 0.0015** | **0.0210 ± 0.0006** |
| Shuffled text | 0.0574 ± 0.0020 | 0.0840 ± 0.0015 | 0.0325 ± 0.0009 | 0.0392 ± 0.0008 | 0.0003 ± 0.0006 | 0.0006 ± 0.0011 |
| Adaptive S-LightGCN | 0.0859 ± 0.0006 | 0.1226 ± 0.0004 | 0.0495 ± 0.0003 | 0.0587 ± 0.0003 | 0.0065 ± 0.0020 | 0.0194 ± 0.0026 |

#### Amazon Video Games

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Cold Recall@10 | Cold Recall@20 |
|---|---:|---:|---:|---:|---:|---:|
| BPR-MF | 0.0469 ± 0.0009 | 0.0694 ± 0.0022 | 0.0268 ± 0.0004 | 0.0325 ± 0.0007 | 0.0007 ± 0.0004 | 0.0014 ± 0.0003 |
| NGCF | 0.0820 ± 0.0003 | 0.1258 ± 0.0004 | 0.0440 ± 0.0004 | 0.0550 ± 0.0002 | **0.0023 ± 0.0003** | **0.0042 ± 0.0003** |
| LightGCN | **0.0982 ± 0.0002** | **0.1473 ± 0.0009** | **0.0538 ± 0.0004** | **0.0662 ± 0.0004** | 0.0012 ± 0.0001 | 0.0023 ± 0.0003 |
| S-LightGCN | 0.0959 ± 0.0006 | 0.1443 ± 0.0013 | 0.0524 ± 0.0005 | 0.0645 ± 0.0007 | 0.0012 ± 0.0003 | 0.0025 ± 0.0005 |
| Shuffled text | 0.0949 ± 0.0006 | 0.1434 ± 0.0006 | 0.0517 ± 0.0006 | 0.0639 ± 0.0005 | 0.0016 ± 0.0004 | 0.0034 ± 0.0001 |
| Adaptive S-LightGCN | 0.0822 ± 0.0010 | 0.1238 ± 0.0012 | 0.0444 ± 0.0005 | 0.0548 ± 0.0006 | 0.0010 ± 0.0008 | 0.0027 ± 0.0006 |

Cold Recall is computed only over test targets with 1–4 training interactions.

### Paired bootstrap comparisons

Per-user scores are averaged across seeds, then 2,000 test-user bootstrap samples are drawn. Intervals are 95% percentile CIs; adjusted intervals use Bonferroni correction for nine comparisons per dataset. The intervals reflect test-user sampling, not variation across data splits.

| Comparison | Dataset | Difference | 95% CI | Adjusted CI |
|---|---|---:|---:|---:|
| S-LightGCN vs LightGCN, Recall@10 | Movies & TV | +0.0142 | [0.0124, 0.0160] | [0.0116, 0.0170] |
| S-LightGCN vs LightGCN, NDCG@10 | Movies & TV | +0.0073 | [0.0063, 0.0085] | [0.0058, 0.0089] |
| S-LightGCN vs Shuffled, Recall@10 | Movies & TV | +0.0311 | [0.0293, 0.0330] | [0.0283, 0.0338] |
| S-LightGCN vs Shuffled, Recall@20 | Movies & TV | +0.0441 | [0.0418, 0.0464] | [0.0409, 0.0472] |
| S-LightGCN vs LightGCN, cold <10 Recall@20 | Movies & TV | +0.0162 | [0.0111, 0.0220] | [0.0090, 0.0244] |
| Adaptive vs LightGCN, Recall@10 | Movies & TV | +0.0116 | [0.0098, 0.0135] | [0.0088, 0.0142] |
| Adaptive vs LightGCN, cold Recall@20 | Movies & TV | +0.0090 | [0.0016, 0.0168] | [-0.0014, 0.0205] |
| Adaptive vs S-LightGCN, Recall@10 | Movies & TV | -0.0026 | [-0.0039, -0.0011] | [-0.0045, -0.0006] |
| Adaptive vs S-LightGCN, NDCG@10 | Movies & TV | -0.0009 | [-0.0016, -0.0001] | [-0.0020, 0.0003] |
| S-LightGCN vs LightGCN, Recall@10 | Video Games | -0.0023 | [-0.0034, -0.0012] | [-0.0038, -0.0008] |
| S-LightGCN vs LightGCN, NDCG@10 | Video Games | -0.0015 | [-0.0021, -0.0009] | [-0.0023, -0.0007] |
| S-LightGCN vs Shuffled, Recall@10 | Video Games | +0.0011 | [0.0002, 0.0020] | [-0.0002, 0.0024] |
| S-LightGCN vs Shuffled, Recall@20 | Video Games | +0.0009 | [-0.0002, 0.0021] | [-0.0006, 0.0026] |
| S-LightGCN vs LightGCN, cold <10 Recall@20 | Video Games | +0.0006 | [-0.0003, 0.0014] | [-0.0007, 0.0017] |
| Adaptive vs LightGCN, Recall@10 | Video Games | -0.0160 | [-0.0179, -0.0141] | [-0.0185, -0.0134] |
| Adaptive vs LightGCN, cold Recall@20 | Video Games | +0.0004 | [-0.0011, 0.0019] | [-0.0017, 0.0027] |
| Adaptive vs S-LightGCN, Recall@10 | Video Games | -0.0137 | [-0.0154, -0.0120] | [-0.0159, -0.0112] |
| Adaptive vs S-LightGCN, NDCG@10 | Video Games | -0.0080 | [-0.0089, -0.0069] | [-0.0094, -0.0066] |

### Cold-item Recall@20 by threshold

| Dataset | Threshold | Test cases | BPR-MF | NGCF | LightGCN | S-LightGCN | Shuffled | Adaptive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Movies & TV | <5 | 1,033 | 0.0003 | 0.0084 | 0.0103 | **0.0210** | 0.0006 | 0.0194 |
| Movies & TV | <10 | 2,647 | 0.0026 | 0.0160 | 0.0205 | **0.0368** | 0.0035 | 0.0348 |
| Video Games | <5 | 4,481 | 0.0014 | **0.0042** | 0.0023 | 0.0025 | 0.0034 | 0.0027 |
| Video Games | <10 | 10,392 | 0.0070 | 0.0101 | 0.0095 | 0.0101 | **0.0111** | 0.0084 |

The figures used in the manuscript are included in [`results/figures/`](results/figures/):

- [Recall@10 and Recall@20](results/figures/recall.png)
- [NDCG@10 and NDCG@20](results/figures/ndcg.png)
- [Cold-item recall](results/figures/coldrecall.png)
- [Recall by item degree](results/figures/degreebins.png)
- [Validation sensitivity to semantic weight](results/figures/alphasensitivity.png)
- [Training loss](results/figures/trainingloss.png)
- [t-SNE of item embeddings](results/figures/tsne.png)

## Tech Stack

- Python
- PyTorch
- Sentence-Transformers
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Repository Structure

```text
S-LightGCN/
├── README.md
├── requirements.txt
├── .gitignore
├── SlightGCN.ipynb
└── results/
    └── figures/
```

The notebook currently contains the data preparation, model implementations,
training, evaluation, and analysis code. Experiment outputs are generated in a
local `slightgcn_v3_<dataset>.../` directory. The curated manuscript figures
above are included; raw datasets, checkpoints, and cached embeddings are not.

## Run the experiment

The notebook was written for Google Colab but also has a local execution path.
For local use, install the dependencies and launch the notebook:

```bash
git clone https://github.com/Gourav1632/S-LightGCN.git
cd S-LightGCN
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab SlightGCN.ipynb
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
The notebook downloads the selected Amazon Reviews data file using `wget`;
install `wget` if it is not already available. It downloads the Sentence-
Transformer model the first time embeddings are generated. A CUDA-enabled
PyTorch install is recommended for practical training speed; CPU execution may
be considerably slower.

Before running all cells, check the configuration cell in the notebook.
Currently, it selects `Video_Games_5`, `unique_pairs`, and three seeds. Change
`DATASET`, `PROTOCOL`, or `MAX_LINES` there to run a different experiment. Data,
embeddings, checkpoints, and result tables are written to a local
`slightgcn_v3_<dataset>.../` directory (or Google Drive in Colab). Use a fresh
output directory when changing data-affecting settings so cached embeddings
and checkpoints from another run are not reused.

The notebook contains saved cell outputs from previous runs. Treat those as
illustrative only: rerun the notebook with the intended configuration before
using any values as paper results. In particular, record the dataset,
protocol, configuration, and generated result files for each reported table.

## Paper

**Semantic-Aware LightGCN: When Do Textual Semantic Priors Help Graph Collaborative Filtering?**

Authors: Gourav Kumar, Arijit Ajay Kumar, Rahul Sharma, and Veena Khandelwal.

The manuscript source in `../Research Paper/main.tex` does not state a
publication year or DOI. The paper was submitted to *Knowledge and Information
Systems* on December 12, 2026; no status update has been received yet.

## Citation

No complete citation is available yet because the publication year, volume,
pages, and DOI are not available. Add the final citation here when those details
are confirmed.

## License

This repository currently has no `LICENSE` file. Until the authors select and
add a license, the code is not explicitly licensed for reuse, modification, or
redistribution. Add a license only after confirming that all authors agree on
the terms.
