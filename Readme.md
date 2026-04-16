# Topic Modeling, Novelty Detection, and Graph RAG for IT Earnings Call Transcripts

- **Note:** This project builds on a prior [capstone group project](https://github.com/danishmaknojia/capstone) and extends it into a Neo4j ontology-powered GraphRAG pipeline.

This project clusters earnings call transcript sentences from large-cap Information Technology companies, measures topic drift between historical and current periods, and identifies themes that appear novel in 2025. 

Additionally, it converts GMM topics into an ontology, constructs a Neo4j knowledge graph (topics as nodes, semantic links as directed edges), and uses it for graph-grounded retrieval and question answering (GraphRAG).

The current repository is organized as a stage-based research pipeline. The core workflow is:

1. Prepare and deduplicate transcript text.
2. Generate sentence embeddings.
3. Reduce embedding dimensionality.
4. Cluster topics with Gaussian Mixture Models (GMM).
5. Evaluate entropy, topic drift, and novelty.
6. Visualize the resulting topic structure.
7. Build a topic ontology and knowledge graph

<img width="4386" height="2484" alt="Image" src="https://github.com/user-attachments/assets/4230ae90-fa2f-4733-b7c3-468bb810bb35" />

---

## About / Overview

### Objective

The goal is to identify interpretable topics from IT-sector earnings calls spanning 2023-2025, then quantify how those topics shift over time and which 2025 discussions appear meaningfully new relative to the 2023-2024 baseline, and infer semantic relationship between topics.

### Data Scope

- Industry focus: Information Technology companies
- Company coverage: 36 companies
- Source granularity: executive / presenter speech segments from earnings call transcripts
- Analysis unit: sentence-level text after cleaning, splitting, and deduplication

Current working split:

- 2023-2024 training set: 53,680 split sentences
- 2025 test set: 27,471 split sentences

### Research Questions

- What recurring themes dominate IT earnings calls in the 2023-2024 baseline?
- Which topics become more or less prevalent in 2025?
- Which 2025 statements fall outside the historical topic structure and may indicate emerging themes?
- What semantic relationships connect topics, and how do topics influence one another?

### Pipeline Summary

1. **Data Preparation**
   Filter the transcript universe to Information Technology companies, isolate presenter speech, remove transcript-version duplicates, split long sentences, and export train/test sentence files.
2. **Embedding**
   Convert each sentence into a 1024-dimensional semantic embedding using `Qwen/Qwen3-Embedding-0.6B`, then refine vectors with demeaning and L2 normalization.
3. **Dimensionality Reduction**
   Reduce 1024D embeddings to a more cluster-friendly space using PCA followed by UMAP.
4. **Clustering**
   Search over candidate GMM configurations, validate stability with bootstrapping, and fit the chosen model.
5. **Topic Drift and Novelty Detection**
   Evaluate entropy, measure distributional topic shifts, and use novelty scoring plus HDBSCAN-style post-processing for emerging-theme discovery.
6. **Visualization**
   Explore the learned topic space through notebooks and interactive plots.
7. **Ontology Building**
    Define each topic and infer semantic relationships between topics.
---

## Why This Repository Is Structured This Way

This is a research-style repo, not a packaged Python library. Most stages are executed through a mix of scripts and notebooks because the workflow combines:

- deterministic preprocessing,
- long-running embedding generation,
- parameter search,
- iterative model inspection,
- visual and statistical post-analysis.

Best practice for using this repo is to treat each stage as a checkpointed artifact pipeline. Keep intermediate outputs, do not overwrite raw data, and run each stage in order unless you intentionally want to reuse existing artifacts.

---

## Repository Layout

```text
.
├-- 0.Data/
│   ├-- 0.Raw/
│   └-- 1.Interim/
├-- 1.Data_Preprocessing/
│   ├-- 0_START_HERE.md
│   └-- pre_processing_tech_v4.py
├-- 2.Vectorization/
│   ├-- 0.Qwen3_text_embedding/
│   │   └-- embedding_generator_transcript_Jan26.py
│   └-- 1.Vector_Preprocessing(Demean, L2)/
│       └-- vector_preprocessing.ipynb
├-- 3.Dimensionality_Reduction/
│   ├-- 0.Setup/
│   │   └-- Dim_red_grid_search.ipynb
│   └-- 1.PCA+UMAP/
│       └-- Dimensionality_reduction.ipynb
├-- 4.Clustering/
│   ├-- 0.Setup/
│   │   ├-- 1.Parameter_Finder.ipynb
│   │   ├-- 2.Bootstrapping.ipynb
│   │   └-- output/
│   ├-- 1.GMM/
│   │   ├-- 1.GMM_train.ipynb
│   │   ├-- 2.GMM_test.ipynb
│   │   ├-- output_train/
│   │   └-- output_test/
│   └-- 2.Evaluation_Postprocessing/
│       ├-- 0.Entropy_evaluation.ipynb
│       ├-- 1.Drift_Testing.ipynb
│       ├-- 2.Manual_GLOSH.ipynb
│       ├-- 2.Novelty_GLOSH.ipynb
│       └-- output/
├-- 5.Visualization/
│   ├-- 1.GMM_train_visual.ipynb
│   ├-- 2.GMM_test_visual.ipynb
│   └-- streamlit_app_umap_tuning.py
├-- 6.Ontology/
│   ├-- 6.1.HDBSCAN_GLOSH.ipynb
│   ├-- 6.2.Topic_Summary.ipynb
│   ├-- 6.3.Semantic_linking.ipynb
│   ├-- 6.4.Ontology_db.ipynb
│   ├-- 6.5.Visualization.ipynb
└-- requirements.txt
```

Notes:
- Some output folders may only appear after you run the corresponding stage.
- Neo4j Desktop is required to build the ontology graph and run the GraphRAG.

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/danishmaknojia/capstone.git
cd capstone
```

### 2. Create a Virtual Environment

Using an isolated environment is strongly recommended so notebook kernels and package versions stay consistent.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Recommended Runtime Environment

- Python 3.10+ recommended
- Jupyter Notebook or JupyterLab for notebook stages
- CPU is sufficient for most stages, but embedding generation will be much faster with GPU support
- Adequate disk space for raw transcript files, intermediate CSV/JSONL outputs, reduced embeddings, and plots

---

## Data Download and Placement

### Required Inputs

1. Transcript data
   `https://duke.box.com/s/p4v7pelqwmkvyhqxkvxsfuy59422oyjz`
2. GICS / universe reference file
   `https://duke.box.com/s/dljwj8tbv4u561lej9ru9q7fro7xq1pn`

### Expected Raw Data Location

Save the raw inputs under:

```text
0.Data/0.Raw/
```

The preprocessing script expects these exact filenames:

```text
0.Data/0.Raw/snp500_transcripts23to25.csv
0.Data/0.Raw/Universe.xlsx
```

---

## Recommended Execution Order

There is no single command that runs the full pipeline end-to-end. The intended workflow is sequential and artifact-driven.

### Stage 1. Data Preparation

Primary entrypoint:

```bash
python 1.Data_Preprocessing/pre_processing_tech_v4.py
```

What it does:

- loads raw transcript data and the universe file,
- maps companies to tickers,
- filters to the `Information Technology` sector,
- keeps presenter speech records in the 2023-2025 window,
- removes duplicate transcript versions using timestamp ordering,
- tokenizes text into sentences,
- splits long sentences using an 80th-percentile word-count threshold,
- assigns stable unique IDs,
- performs final sentence-level deduplication.

Key outputs:

```text
0.Data/1.Interim/Sample_IT_Feb24/sentence_split_train_23_24.csv
0.Data/1.Interim/Sample_IT_Feb24/sentence_split_test_25.csv
```

Best practices:

- Review record counts printed at the end of the script and confirm they match expectations before moving to embeddings.
- Do not manually edit these CSVs after export; downstream stages assume their schema is stable.

### Stage 2. Embedding

Primary script:

```bash
2.Vectorization/0.Qwen3_text_embedding/embedding_generator_transcript_Jan26.py
```

What it does:

- loads one sentence CSV at a time,
- embeds each sentence using `Qwen/Qwen3-Embedding-0.6B`,
- preserves source metadata,
- writes JSONL output incrementally so interrupted runs can resume.

Important note:

- The script currently processes one file at a time.
- Update `INPUT_CSV` inside the script to point to either:

```text
0.Data/1.Interim/Sample_IT_Feb24/sentence_split_train_23_24.csv
0.Data/1.Interim/Sample_IT_Feb24/sentence_split_test_25.csv
```

Expected output pattern:

```text
<input_name>_vectorization_<date>_Qwen3_1024_<tag>.jsonl
```

### Stage 3. Vector Refinement

Notebook:

```bash
2.Vectorization/1.Vector_Preprocessing(Demean, L2)/vector_preprocessing.ipynb
```

What it does:

- applies demeaning and L2 normalization,
- uses the 2023-2024 training distribution as the reference transform,
- applies the same training-derived transform to the 2025 set.

Why this matters:

- It keeps the 2025 test set aligned with the historical baseline.
- It avoids leaking future-period statistics into the baseline representation.

### Stage 4. Dimensionality Reduction

Parameter search notebook:

```bash
3.Dimensionality_Reduction/0.Setup/Dim_red_grid_search.ipynb
```

Execution notebook:

```bash
3.Dimensionality_Reduction/1.PCA+UMAP/Dimensionality_reduction.ipynb
```

Selected preset configuration in the repo:

- PCA components: `512`
- UMAP components: `40`
- `n_neighbors=30`
- `min_dist=0.05`
- distance metric: `cosine`
- `random_state=42`

Expected reduced outputs:

```text
3.Dimensionality_Reduction/1.PCA+UMAP/output/embeddings_2324_pca512_umap40.npy
3.Dimensionality_Reduction/1.PCA+UMAP/output/embeddings_2025_pca512_umap40_FROZEN2324.npy
```

Best practices:

- Fit PCA and UMAP on the 2023-2024 baseline and freeze the transform for 2025 when the notebook is designed to do so.
- Re-run the grid search only if you intentionally want to revisit the representation space.

### Stage 5. Clustering

Parameter search:

```bash
4.Clustering/0.Setup/1.Parameter_Finder.ipynb
```

Bootstrap validation:

```bash
4.Clustering/0.Setup/2.Bootstrapping.ipynb
```

Train / test notebooks:

```bash
4.Clustering/1.GMM/1.GMM_train.ipynb
4.Clustering/1.GMM/2.GMM_test.ipynb
```

Search space described in the repo:

- candidate `K` values from `30` to `150`
- covariance types including `tied`, `diag`, and `spherical`
- evaluation based on BIC, entropy, and ARI stability

Bootstrap-validated recommendation currently stored in:

```text
4.Clustering/0.Setup/output/final_recommendation.txt
```

Current recommended model:

- `K = 150`
- covariance type: `tied`
- BIC: `-2,507,881.45`
- mean ARI: `0.8191 +/- 0.0301`
- mean entropy: `0.0458`

Note:

- `optimal_parameters.txt` lists `K=140, tied` as the best score-only configuration.
- `final_recommendation.txt` upgrades the recommendation to `K=150, tied` after bootstrap stability validation.
- When documenting final results, prefer the bootstrap-validated choice unless you have a reason to compare both models explicitly.

### Stage 6. Evaluation and Novelty Detection

Entropy notebook:

```bash
4.Clustering/2.Evaluation_Postprocessing/0.Entropy_evaluation.ipynb
```

Drift notebook:

```bash
4.Clustering/2.Evaluation_Postprocessing/1.Drift_Testing.ipynb.ipynb
```

Novelty notebooks:

```bash
4.Clustering/2.Evaluation_Postprocessing/2.Novelty_GLOSH.ipynb
4.Clustering/2.Evaluation_Postprocessing/2.Manual_GLOSH.ipynb
```

What this stage covers:

- per-topic entropy and max-probability diagnostics,
- topic share drift between baseline and 2025,
- statistical significance checks for shifted topics,
- novelty scoring for 2025 sentences outside the historical topic geometry,
- optional manual re-clustering of impure or high-drift regions.

### Stage 7. Visualization

Visualization notebooks:

```bash
5.Visualization/1. GMM_train_visual.ipynb
5.Visualization/2.GMM_test_visual.ipynb
```

Additional helper app:

```bash
5.Visualization/streamlit_app_umap_tuning.py
```

Typical visualization content:

- 2D cluster scatter views,
- topic labels and representative text,
- company overlays,
- entropy or confidence annotations.

### Stage 8. Ontology Building

Ontology building notebooks:

```bash
6.Ontology/6.1.HDBSCAN_GLOSH.ipynb
6.Ontology/6.2.Topic_Sumary.ipynb
6.Ontology/6.3.Semantic_linking.ipynb
6.Ontology/6.4.Ontology_db.ipynb
6.Ontology/6.5.Visualization.ipynb
```

What it does:

- Select representative sentences per topic (HDBSCAN/GLOSH denoising).
- Generate topic titles/descriptions using TF-IDF keywords + evidence sentences.
- Infer directed semantic relationships between topics with rationales.
- Export and load the ontology graph into Neo4j, enabling graph RAG.
---

## Outputs

The following artifacts are the main deliverables produced by the pipeline.

### Clustering Outputs

Expected under:

```text
4.Clustering/1.GMM/output_train/
4.Clustering/1.GMM/output_test/
```

Representative artifacts:

- `topic_representatives_K150.csv`: top example sentences per topic by model confidence
- `topic_keywords_K150.csv`: topic-level TF-IDF keyword summaries
- `topic_summary_K150.csv`: per-topic document count, entropy, and confidence summaries
- `gmm_soft_probabilities_K150.csv`: sentence-level hard labels plus soft probabilities and entropy

### Evaluation and Drift Outputs

Expected under:

```text
4.Clustering/2.Evaluation_Postprocessing/output/
```

Representative artifacts:

- `entropy_evaluation/cluster_entropy_stats_K100_tied.csv`: cluster quality diagnostics
- `drift_test/ai_company_dumbbell_K150.png`: company-level or theme-level drift view
- `drift_test/ai_consolidation_dot_K150.png`: drift comparison plot
- `drift_test/ai_topic_quadrant_K150.png`: quadrant-style topic movement view

### Novelty Outputs

Expected under:

```text
4.Clustering/2.Evaluation_Postprocessing/output/
```

Representative artifacts:

- `novelty_glosh_results_all.csv`: sentence-level novelty results
- `novel_glosh_result_coresentence.csv`: core sentences associated with low GLOSH scores
- `novel_cluster_{cluster_id}_glosh.html`: per-cluster novelty inspection pages
- `novel_cluster_keywords_K{n_clusters}.csv`: keywords for discovered novel clusters
- `novelty_overview.html`: summary page of detected novel themes

### Ontology Building Outputs

Expected under:

```text
/6.Ontology/Output
```

Representative artifacts:

- `hdbscan_glosh_top5_long_K150.csv`: the top 5 most representative sentences per topic
- `nodes_l2.csv`: Topic node metadata table
- `relationships.csv`: Topic-to-topic edges with relation type, and a rationale
- `nodes_neo4j.csv`: Neo4j-import-ready topic node table
- `relationships_neo4j.csv`: Neo4j-import-ready relationship table

---

## Reproducibility and Best Practices

### Environment Management

- Use a dedicated virtual environment.
- Record package versions if you substantially change dependencies.
- Keep notebook kernels aligned with the environment used to install `requirements.txt`.

### Data Hygiene

- Never edit raw files in `0.Data/0.Raw/`.
- Save derived data only to interim or downstream output folders.
- Preserve train/test separation throughout the pipeline.

### Modeling Hygiene

- Fit transformations on the historical baseline, then apply them to 2025.
- Keep random seeds fixed when comparing runs.
- Save all parameter search outputs before changing notebook settings.

### Artifact Management

- Treat each stage output as a checkpoint.
- Version important outputs if you plan to compare multiple model configurations.
- Do not overwrite final result files without archiving the previous run.

### Quality Control

Before trusting downstream results, confirm:

1. raw inputs were loaded from the expected locations,
2. preprocessing counts are in line with the expected train/test totals,
3. embedding dimensions are consistent,
4. reduced arrays match the sentence counts from preprocessing,
5. GMM configuration matches the intended `K` and covariance type,
6. evaluation notebooks are reading the same model artifacts you think they are.

## Quick Start

If you want the shortest reasonable path through the repo:

1. Install dependencies in a fresh virtual environment.
2. Place `snp500_transcripts23to25.csv` and `Universe.xlsx` in `0.Data/0.Raw/`.
3. Run `python 1.Data_Preprocessing/pre_processing_tech_v4.py`.
4. Run the embedding script twice, once for train and once for test.
5. Run vector preprocessing, then dimensionality reduction.
6. Use the bootstrap-validated GMM preset (`K=150`, `tied`) unless you are actively tuning.
7. Run entropy, drift, novelty, visualization, Ontology building notebooks.

------

## Sample Outputs

<img width="672" height="419" alt="Image" src="https://github.com/user-attachments/assets/3a2e816f-65f2-4ceb-8a6f-6bb7fc29db89" />

<img width="522" height="332" alt="Image" src="https://github.com/user-attachments/assets/ecb59fa9-f3e9-4a80-88b3-8fef79886a4c" />

<img width="588" height="431" alt="Image" src="https://github.com/user-attachments/assets/3a283312-e8c0-449b-909d-05e644930a50" />

<img width="780" height="806" alt="Image" src="https://github.com/user-attachments/assets/4c165eea-42ea-4457-8ed8-9577432a5735" />

<img width="1434" height="1026" alt="Image" src="https://github.com/user-attachments/assets/25448678-24e6-4d65-85fb-19d1f0c1df8a" />

------
