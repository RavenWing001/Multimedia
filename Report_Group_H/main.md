# Multimodal Music Information Retrieval: Evaluating Unimodal, Fusion, and Neural Approaches

**José Antonio Espinosa Aragonés** (<k12630889@students.jku.at>)\
**Teammate 2 Name** (<k12340334@students.jku.at>)\
**Issa Sayegh** (<k11904028@students.jku.at>)\
**Sarah Mayr** (<k12310136@students.jku.at>)

*Johannes Kepler University Linz, Linz, Austria*

# Abstract

*\[TODO: Abstract to be completed once results for RQ1 and RQ3 are ready.\]*

# Introduction

Our group was tasked with answering two research questions pertaining to
the retrieval of music with varying search algorithms. To answer these
questions and run experiments, we built a Python webapp using Streamlit
and tested various algorithms and evaluation criteria on a given
dataset. The research questions are as follows:

**RQ1 (mandatory):** How do different single- and multimodal music
retrievers perform in terms of accuracy and beyond-accuracy metrics?

**RQ3:** Investigate hubness (k-occurrence, skewness) on all unimodal IR
systems; both at individual track-level and aggregated over genre
(optionally, over content features or clusters of content features).

# Methodology

## Part 1: Relevance Definition and Evaluation Metrics

The efficacy of all tested retrieval algorithms was tested and compared
using a variety of evaluation metrics. Metrics can be divided into
Accuracy Metrics and Beyond-Accuracy Metrics. All of these metrics can
be averaged out across a large number of queries to get a more global
read; below are the per-query versions.

### Accuracy Metrics

**Precision@k.** Measures the fraction of items in the top-k results
that are relevant to the query. An item, here, is either relevant or not
relevant based on some pre-defined criteria. In our case, an item is
relevant if its genre matches the query's genre.
$$\text{Precision@}k = \frac{\text{relevant items in top } k}{k}$$

**Recall@k.** Measures what percentage of total relevant items can be
found in the top k results, using the same criteria for relevance as
above.
$$\text{Recall@}k = \frac{\text{relevant items in top } k}{\text{total relevant items}}$$

**MRR@k.** Measures how quickly the first relevant item appears in the
top k results. If none appears, the rank is 0.
$$\text{MRR@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q\text{ (first relevant in top } k\text{)}}$$

**nDCG@k.** DCG measures the quality of the returned results based on
graded relevance. Where before, items were either relevant or not, here,
relevance is graded across a sliding scale - for example, 1-2-3-\...
Furthermore, the further down a relevant item is, the more it is
discounted (logarithmically).

For the nDCG, the normalized version of the DCG, we then divide the DCG
by the hypothetical ideal score for a given query. This shows how close
to optimal our results were.
$$\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$

### Beyond-Accuracy Metrics

**Coverage@k.** Coverage@k measures how many of all unique items in the
catalog have appeared at least once in the top k results across all
queries. Higher values mean that more of the catalog is surfaced by the
algorithm.
$$\text{Coverage@}k = \frac{\left| \bigcup_{q \in Q} R_q@k \right|}{|I|}$$

**Pop@k.** Pop@k measures the average popularity of the top k returned
items, across all queries. Higher values mean that the ranker favors
popular items.
$$\text{Pop@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{k} \sum_{i \in R_q@k} \text{pop}(i)$$

## Part 2: Unimodal Retrievers and Random Baseline

*\[TODO: Part 2 --- Unimodal retrievers and random baseline.\]*

## Part 3: Multimodal Fusion and Neural Representations

To exploit complementary signals across audio, lyrical, and visual
representations, we implement two multimodal fusion retrievers alongside
shared feature-handling utilities (`multimodal_utils.py`,
`algo_early_fusion.py`, `algo_late_fusion.py`, and `algos_enums.py`).
Given a query track $q$ and candidate items
$i \in \mathcal{C} \setminus \{q\}$, let $M$ denote the subset of active
modality columns present in the catalog (by default: audio, lyrics, and
video), and $\mathbf{x}_{i,m} \in \mathbb{R}^{d_m}$ denote the feature
vector of item $i$ in modality $m \in M$.

### Early Fusion (Feature-Level Concatenation)

Early fusion combines representations prior to similarity computation.
Each available modality vector for a track is first $L_2$-normalized so
that modalities with distinct scales or dimensionalities do not
disproportionately dominate the joint representation:
$$\tilde{\mathbf{x}}_{i,m} = \frac{\mathbf{x}_{i,m}}{\|\mathbf{x}_{i,m}\|_2 + \varepsilon}$$
where $\varepsilon > 0$ prevents division by zero on zero-norm vectors.
Each normalized modality vector is then scaled by its non-negative
modality weight $w_m \ge 0$ (uniform when unspecified) and concatenated
into a single joint vector:
$$\mathbf{z}_i = \bigoplus_{m \in M} \left( w_m \, \tilde{\mathbf{x}}_{i,m} \right)$$
Similarity between the query track $q$ and each candidate item $i$ is
then computed via cosine similarity, which $L_2$-normalizes the joint
vectors:
$$s_{\text{EF}}(q, i) = \frac{\mathbf{z}_q^\top \mathbf{z}_i}{\|\mathbf{z}_q\|_2 \|\mathbf{z}_i\|_2 + \varepsilon}$$
Candidates are ranked in descending order of $s_{\text{EF}}(q, i)$ and
truncated to `top_n` items, excluding $q$ itself. Missing modality
columns in the catalog are safely skipped, while missing or empty
modality vectors for individual tracks are zero-padded to maintain fixed
joint vector dimensions; if no usable feature vectors are available for
the query, the retriever returns `None` so the UI can warn the user
gracefully rather than crashing.

### Late Fusion (Score-Level Aggregation)

Late fusion computes similarity independently per modality before
combining relevance scores. For each available modality $m \in M$,
cosine similarity is computed between the query and candidate vectors:
$$\text{sim}_m(q, i) = \frac{\mathbf{x}_{q,m}^\top \mathbf{x}_{i,m}}{\|\mathbf{x}_{q,m}\|_2 \|\mathbf{x}_{i,m}\|_2 + \varepsilon}$$
The per-modality similarities are then aggregated into a single score
using non-negative modality weights $w_m \ge 0$ (uniform weights when
none are specified):
$$s_{\text{LF}}(q, i) = \frac{\sum_{m \in M_{\text{valid}}} w_m \, \text{sim}_m(q, i)}{\sum_{m \in M_{\text{valid}}} w_m + \varepsilon}$$
where $M_{\text{valid}} \subseteq M$ denotes the modalities present and
valid for the comparison. As in early fusion, the query track is
excluded, missing modality columns are ignored safely, and candidate
tracks are ranked by descending score up to `top_n`.

### Pre-trained Neural Representations

**Unimodal Neural Retrieval.** We use the supplied embeddings without
additional training. For each modality (audio, lyrics, or video), we
compare the query and candidate tracks using embeddings from the
corresponding unimodal model.

**Cross-Modal Neural Retrieval.** We evaluate the Audio–Lyrics,
Audio–Video, and Lyrics–Video models in both directions. For example,
Audio $\to$ Lyrics compares the query's audio embedding with each
candidate's lyrics embedding from the same paired model.

Let $\mathbf{e}_{i,m} \in \mathbb{R}^{128}$ denote the embedding of
track $i$ in modality $m$ for the selected model. We compute cosine
similarity between query $q$ and candidate $i$ as
$$s_{a \to b}(q,i) = \frac{\mathbf{e}_{q,a}^{\top}\mathbf{e}_{i,b}}{\|\mathbf{e}_{q,a}\|_2 \|\mathbf{e}_{i,b}\|_2}$$
where $a=b$ for unimodal retrieval and $a \neq b$ for cross-modal
retrieval. We assign a score of zero if either embedding is a zero
vector and rank candidates in descending order of similarity.

# Part 4: Experimental Protocol and Setup

## Dataset

All experiments are conducted on the *Music4All-Onion* subset provided
for the retrieval task, comprising $4,148$ music tracks indexed by
unique alphanumeric identifiers. Each track is associated with three
pre-extracted content modalities:

- **Audio:** 500-dimensional acoustic features capturing timbral
  properties via Mel-Frequency Cepstral Coefficients
  (`id_mfcc_bow_mmsr.tsv`).

- **Lyrics:** 768-dimensional contextual text embeddings extracted via
  BERT (`id_lyrics_bert_mmsr.tsv`).

- **Visual:** 8,192-dimensional visual representations extracted from
  music video clips using a VGG19 architecture with max and mean pooling
  (`id_vgg19_mmsr.tsv`).

Additionally, track metadata (`id_metadata_mmsr.tsv`, along with
supplementary metadata and genre/popularity/listen tables under
`data/raw/`) provides genre annotations and popularity attributes used
for relevance and beyond-accuracy evaluation, while YouTube URLs
(`id_url_mmsr.tsv`) support audiovisual inspection in the user
interface. Because raw `.tsv` files are loaded locally via
`data_retrieval.py` and not tracked in version control, local
environments require the expected `data/raw/` directory structure to be
populated before running the full catalog.

We join the embeddings from six pre-trained models to the catalog by
track ID. Each unimodal model provides two identical outputs, so we
load one file per unimodal model and both files per cross-modal model
(nine files in total).

## Evaluation Protocol

To ensure reproducibility and fair comparison across all retrieval
models, we enforce the following experimental protocol:

1.  **Query Exclusion:** For every query track $q \in \mathcal{T}$, the
    query item itself is strictly excluded from the candidate pool
    $\mathcal{T} \setminus \{q\}$ prior to ranking, normalizing track
    identifiers to strings so numeric and string IDs never cause
    accidental self-matches.

2.  **Cutoff Thresholds ($k$):** While the interactive user interface
    allows configuring the number of displayed results and cutoff $k$,
    offline experiments evaluate ranked lists across multiple cutoff
    thresholds $k \in \{5, 10, 20, 50, 100, 200\}$ to examine
    performance sensitivity as list length increases.

3.  **Deterministic Evaluation and State Reset:** Aggregate
    beyond-accuracy metrics (`Coverage@k` and `Pop@k`) are reset
    whenever the selected algorithm changes in the interface, and
    deterministic tie-breaking (`mergesort`) is used across
    similarity-based retrievers to guarantee consistent rankings across
    runs.

4.  **Cross-Modal Evaluation.** We retain only positive similarity
    scores to avoid ranking zero-score ties by catalog order. Empty
    rankings contribute zero to the accuracy metrics and add no tracks
    to coverage. We average Pop@k over queries with results.

## Implementation and Verification Setup

The retrieval algorithms and Streamlit application (`main/ui/app.py`)
are implemented in Python using `pandas` and `NumPy`. During
development, code integrity was verified via bytecode compilation
(`compileall`), static type diagnostics (Pylance), and live Streamlit
server checks, alongside defensive guards for missing `.tsv` files,
empty or `None` result tables, and edge cases in metric denominators
(such as $k=0$ or empty genre sets).

::: table*
  **Category**   **Model**                      **Accuracy**         **Beyond-Acc.**           **Notes**
  -------------- ------------------------ ------------------------- ----------------- ----------------------------
  Baseline       Random                    P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k       Uniform random ranking
  Unimodal       Audio / Lyrics / Video    P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k      Per-modality cosine sim.
  Fusion         Early Fusion              P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k     $L_2$-norm + concat + cos.
  Fusion         Late Fusion               P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k       Weighted per-mod. cos.
  Neural         Audio / Lyrics / Video    P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k      Within-modality cosine sim.
  Neural         Three modality pairs      P@k, R@k, MRR@k, nDCG@k    Cov@k, Pop@k      Both retrieval directions
:::

# System Architecture and User Interface

*\[TODO: Add pictures once the UI and content are final?\]*

The system was implemented in Python, using the Streamlit library to
visualize data and create a minimal UI. The .tsv metadata files are read
and combined, then fed to Streamlit for display. All algorithms and
criteria methods work on this single catalog.

The user can choose the number of results to display, as well as the
value for k and the currently desired algorithm. Some criteria, namely
Pop@k and Coverage@k, reset upon a change in algorithm, all others are
per-query. Chosen metadata of the query and results are displayed in a
table format, and the user can quickly see the criteria scores on the
left-hand side.

# Results and Discussion

# Results and Discussion

## RQ1: Single- vs. Multimodal Retrieval Performance

Table [\[tab:rq1_k10\]](#tab:rq1_k10){reference-type="ref"
reference="tab:rq1_k10"} summarizes the offline evaluation across all
4,148 query tracks at the reference cutoff $k=10$, while
Figures [1](#fig:rq1_ndcg){reference-type="ref"
reference="fig:rq1_ndcg"}
and [2](#fig:rq1_coverage){reference-type="ref"
reference="fig:rq1_coverage"} illustrate how ranking quality (`nDCG@k`)
and catalog diversity (`Coverage@k`) evolve across all tested cutoffs
$k \in \{5, 10, 20, 50, 100, 200\}$.

::: table*
  **Model**                 **Precision@10**   **Recall@10**   **MRR@10**   **nDCG@10**   **Coverage@10**   **Pop@10**
  ------------------------ ------------------ --------------- ------------ ------------- ----------------- ------------
  Random Baseline                0.4232           0.0024         0.5734       0.1499        **1.0000**        35.37
  Unimodal Video (VGG19)         0.5014           0.0036         0.6788       0.2100          0.8763          36.71
  Unimodal Lyrics (BERT)         0.5511           0.0047         0.6985       0.2288          0.8327          37.78
  Unimodal Audio (MFCC)          0.5734           0.0045         0.7153       0.2402          0.9166          36.83
  Early Fusion                 **0.6177**       **0.0052**     **0.7633**   **0.2801**        0.7353          39.99
  Late Fusion                  **0.6177**       **0.0052**     **0.7633**   **0.2801**        0.7353          39.99
  Neural Audio                   0.5423           0.0036         0.6790       0.2114          0.9711          35.50
  Neural Lyrics                  0.5204           0.0040         0.6726       0.2011          0.9665          35.47
  Neural Video                   0.4805           0.0030         0.6414       0.1836          0.9834          35.11
  Audio $\to$ Lyrics             0.2155           0.0012         0.1778       0.0666          0.0236          35.17
  Lyrics $\to$ Audio             0.3464           0.0021         0.2116       0.0893          0.0034          23.76
  Audio $\to$ Video              0.4914           0.0029         0.6713       0.1878          0.0453          30.63
  Video $\to$ Audio              0.4292           0.0029         0.5039       0.1501          0.1533          32.03
  Lyrics $\to$ Video             0.4920           0.0032         0.7271       0.2069          0.0041          28.28
  Video $\to$ Lyrics             0.4348           0.0028         0.4697       0.1477          0.0796          31.36
:::

<figure id="fig:rq1_ndcg" data-latex-placement="htbp">
<img src="./nDCG@k by Model.png" />
<figcaption>nDCG@k across cutoff thresholds <span
class="math inline"><em>k</em> ∈ {5, 10, 20, 50, 100, 200}</span> for
all evaluated models.</figcaption>
</figure>

<figure id="fig:rq1_coverage" data-latex-placement="htbp">
<img src="./Coverage@k by Model.png" />
<figcaption>Coverage@k across cutoff thresholds <span
class="math inline"><em>k</em> ∈ {5, 10, 20, 50, 100, 200}</span> for
all evaluated models.</figcaption>
</figure>

**Unimodal Comparison and Baseline Context.** All three content-based
unimodal retrievers substantially outperform the random baseline across
every accuracy metric. Notice that the random baseline already achieves
a relatively high Precision@10 (0.4232) while all models exhibit low
absolute Recall@10 (0.0024--0.0052); this is a direct consequence of
multi-label genre annotations in the catalog, where popular genres
appear across hundreds or thousands of tracks, making random genre
overlap common and capping the fraction of total relevant items that can
fit within a top-10 list. Among single modalities, *Audio (MFCC)*
achieves the strongest overall accuracy (Precision@10 = 0.5734, MRR@10 =
0.7153, nDCG@10 = 0.2402) while also surfacing the largest fraction of
the catalog (Coverage@10 = 0.9166). *Lyrics (BERT)* ranks second in
Precision@10 (0.5511) and nDCG@10 (0.2288) and slightly exceeds Audio in
Recall@10 (0.0047 vs. 0.0045), whereas *Video (VGG19)* is the weakest
unimodal representation (Precision@10 = 0.5014, nDCG@10 = 0.2100),
reflecting that music-video imagery is less tightly coupled to genre
labels than acoustic timbre or lyrical semantics.

**Multimodal Fusion Gains and Early vs. Late Equivalence.** Combining
audio, lyrical, and visual features yields consistent improvements over
every unimodal retriever across all cutoffs
$k \in \{5, 10, 20, 50, 100, 200\}$
(Figure [1](#fig:rq1_ndcg){reference-type="ref"
reference="fig:rq1_ndcg"}). At $k=10$, multimodal fusion improves upon
the best unimodal model (Audio) by $+7.7\%$ in Precision@10 (0.6177),
$+6.7\%$ in MRR@10 (0.7633), and $+16.6\%$ in nDCG@10 (0.2801),
confirming that the three modalities carry complementary genre-relevant
signals. Notably, Early Fusion and Late Fusion produce identical metrics
under uniform weights ($w_m = 1$) because all 4,148 tracks contain
complete modalities without missing blocks; when each modality vector is
$L_2$-normalized prior to concatenation, every joint vector has constant
norm $\sqrt{3}$, making cosine similarity on concatenated vectors
mathematically equivalent to the uniform average of per-modality cosine
similarities. In practice, the two strategies would only diverge in the
presence of missing modalities (where Early Fusion zero-pads missing
blocks while Late Fusion renormalizes weights over available modalities)
or under non-uniform weighting without per-modality normalization.

**Cutoff Sensitivity and Accuracy vs. Beyond-Accuracy Trade-off.**
Higher accuracy comes at a clear beyond-accuracy cost. At $k=10$, fusion
reduces catalog coverage to 0.7353 compared to 0.9166 for Audio and
1.0000 for Random, and increases popularity bias (Pop@10 = 39.99
vs. 35.37 for Random), with `Pop@k` remaining nearly invariant across
$k$ for each model. As the cutoff expands from $k=5$ to $k=200$,
Precision@k decreases gradually (e.g., from 0.6290 to 0.5532 for
fusion), MRR@k saturates beyond $k=20$ ($\approx 0.765$), and Recall@k
grows nearly linearly (reaching 0.0757 at $k=200$). Meanwhile, nDCG@k
continues to favor multimodal fusion throughout (0.3089 vs. 0.2877 for
Audio at $k=200$), and catalog coverage recovers rapidly
(Figure [2](#fig:rq1_coverage){reference-type="ref"
reference="fig:rq1_coverage"}), narrowing the gap between fusion
(0.9752) and unimodal models (over 0.987) at $k=200$.

**Unimodal Neural Retrieval.** Across all six cutoffs, each unimodal
neural retriever achieves higher coverage, lower average popularity,
and lower nDCG@k than its corresponding baseline. Neural Audio
achieves the highest Precision@10 among the neural retrievers
(0.5423). Audio (MFCC) achieves higher precision (0.5734) but lower
coverage (0.9166 vs. 0.9711).

**Cross-Modal Neural Retrieval.** Lyrics $\to$ Video achieves the
highest cross-modal nDCG@10 (0.2069), yet retrieves only 17 distinct
tracks across all queries (Coverage@10 = 0.0041). The reverse
direction retrieves 330 distinct tracks with a lower nDCG@10 (0.1477).

Audio $\to$ Lyrics returns no positive scores for 2,112 of 4,148
queries (50.92%). Of these, 187 audio embeddings are zero vectors.
The remaining 1,925 have a single non-zero component in a dimension
where all candidate lyrics embeddings are zero.

## RQ3: Hubness Analysis

*\[TODO: Results and discussion for RQ3.\]*

*\[TODO: Results and discussion for RQ3.\]*

# Conclusion

*\[TODO: Conclusion.\]*
