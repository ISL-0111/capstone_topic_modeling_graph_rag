### Topic Modeling and Novelty Detection (IT Earning Call Transcripts case)
-----
***❗️This Repo includes all outputs, except for large files that must be downloaded manually.***

#### About/Overview
- **Objective**: To identify topics from earnings calls spanning 2023–2025, while detecting topic drift and emerging trends unique to 2025.
>
- **Data**: Earnings call transcripts from 36 IT sector companies (2023–2025), specifically focused on Executive Q&A sessions.

  - 2023-2024: Training Set (*53,680 split sentences*)
  - 2025: Test Set (*27,471 split sentences*)
>
- **Pipeline** <br/>
(1) **Data Preparation**: Executive Q&A, Sentence Splitting, Remove duplicate entries<br/>
(2) **Embedding**: Vectorization(1024 dimensional embeddings using Qwen3 0.6B), Refinement(Demeaning + L2 normalization)<br/>
(3) **Dimensionality Reduction**: Parameter Search, Dimensionality Reduction(PCA 512 + UMAP 40)<br/>
(4) **Clustering**: Parameter Search(K and Covariance Type), GMM(K=150) <br/>
(5) **Topic Drift Evaluation, Novelty Detection**: Evaluation & Post_Processing(Entropy, Topic Drift, Novel topics detection)<br/>
(6) Visualization: Dashboard<br/>

<img width="4312" height="1709" alt="Image" src="https://github.com/user-attachments/assets/c28179dd-1748-4185-b3f3-8c589e9616d1" />

-----
#### Setup

1. **Clone repo**
```bash
git clone --single-branch -b Topic_Clustering_Internal_0318 https://github.com/danishmaknojia/capstone.git
```

2. **Intall Python Dependencies**
```bash
pip install -r requirements.txt
```

3. **Download Raw Data**
```
Files Over 99MB

https://duke.box.com/s/5otjl6vbo9zao5leky9fww57wyvkp4gq

0.Data/0.Raw/snp500_transcripts23to25.csv
0.Data/2.Processed/1.1_Vectorization_Feb24/sentence_split_test_25_vectorization_20260224_Qwen3_1024_InstrAware.jsonl
0.Data/2.Processed/1.1_Vectorization_Feb24/sentence_split_train_23_24_vectorization_20260224_Qwen3_1024_InstrAware.jsonl
0.Data/2.Processed/1.2_L2_Demean_Feb24/sentence_split_test_25_vectorization_20260224_Qwen3_1024_InstrAware_L2_demean.jsonl
0.Data/2.Processed/1.2_L2_Demean_Feb24/sentence_split_train_23_24_vectorization_20260224_Qwen3_1024_InstrAware_L2_demean.jsonl
4.Clustering/1.GMM/output_train/gmm_soft_probabilities_K150.csv
```
----
#### Usage

1. **Data Prepraration**
```bash
**/1.Data_Preprocessing/pre_processing_tech_v3.py
```
- Filter raw earnings call transcripts for the IT industry and Exetutive Q&A segments.
- Clean and tokenize transcripts at the ` sentence level`.
- Apply an 80th percentile word count threshold to split long sentences.


2. **Embedding**
```bash
Vectorization: 
  **/2.Vectorization/0.Qwen3_text_embedding/embedding_generator_transcript_Jan26.py
Refinement(Demeaning + L2 Normalization):
  **/2.Vectorization/1.Vector_Preprocessing(Demean, L2)/vector_preprocessing.ipynb
```
- Generate 1024‑dimensional embedding using the Qwen3-0.6B model.
- Apply demeaning, and L2‑normalization to both 23–24(Train) and 2025(Test) sets, using the 23–24 mean.

3. **Dimensionality Reduction**
```bash
Parameter Finder:
  **/3.Dimensionality_Reduction/0.Setup/Dim_red_grid_search.ipynb
Dimensionality Reduction: 
  **/3.Dimensionality_Reduction/1.PCA+UMAP/Dimensionality_reduction.ipynb
```
- Select parameters and execute dimensionality reduction for the initial 1024D embeddings
- To save time, skip the `Parameter Finder` and run `Dimensionality Reduction` with the preset parameter.
*Note: Selected presets = PCA(512), UMAP(40), N_NEIGHBORS(30), MIN_DIST(0.05)*

4. **Clustering**
```bash
Parameter Finder:
  **/4.Clustering/0.Setup/1.Parameter_Finder.ipynb
Bootstrapping:
  **/4.Clustering/0.Setup/2.Bootstrapping.ipynb
GMM(Gaussian Mixture Modeling:) 
  **/4.Clustering/1.GMM/1.GMM_train.ipynb
  **/4.Clustering/1.GMM/2.GMM_test.ipynb
```
- Grid search over(K=[30,..,150], Covariance types=['tied','diag','spherical']), measuring entropy and BIC
- Stability test on the top candidate models measuring ARI(Adjusted Rand Index)
- Execute GMM clustering
- To save time, skip the `Parameter Finder`, `Bootstrapping`, and run `GMM` with the preset parameter.
*Note: Selected presets = K(TBD), Covariance types(tied)*


5. **Topic Drift Evaluation, Novelty Detection**
```bash
Entropy evaluation:
  **/4.Clustering/2.Evaluation_Postprocessing/0.Entropy_evaluation.ipynb
Topic Drift Evalaution: 
  **/4.Clustering/2.Evaluation_Postprocessing/1.Drift_Testing.ipynb
Novelty Detection: 
  **/4.Clustering/2.Evaluation_Postprocessing/2.Novelty_GLOSH.ipynb
  **/4.Clustering/2.Evaluation_Postprocessing/2.Manual_GLOSH.ipynb (Optional)
```
- Analyze per‑topic entropy, max probability, and size distribution to identify impure(high-entopy) topics.
- Quantify topic distribution shift between 2023-2024 and 2025, and validate their statistical significance.
- In-Depth Analysis with HDBSCAN
  1) **Novelty Discovery**: Identify 2025 novel topics by measuring distance from the 2023–2024 baseline and clustering them using HDBSCAN to find emerging trends.
  2) Granular Re-clusering(Optional): Run HDBSCAN on high-entropy or high-drift topics for finer-grained insights.

6. **Visualization**
```bash
**/5.Visualization/1.GMM_train_visual.ipynb
**/5.Visualization/2.GMM_test_visual.ipynb
```
- Interactive 2D cluster plot, including TF-IDF, Company names, Entropy

------
#### Outputs
**Clustering(GMM)**
```bash
**/4.Clustering/1.GMM/output_train/
  `topic_representatives_K150.csv`: Top-3 sentences per topic by max probability
  `topic_keywords_K150.csv`: TF-IDF keywords per topic
  `topic_summary_K150.csv`: Per-topic doc count, avg entropy, avg max prob
  `gmm_soft_probabilities_K150.csv`: Per-sentence soft probs + hard label, entropy, text
```
**Entropy, Topic Drift Evalaution, Novelty Detection**
```bash
**/4.Clustering/2.Evaluation_Postprocessing/output/entropy_evaluation/cluster_entropy_stats_K100_tied.csv: Cluster quality evalatuon table(Per-topic n_docs, entropy)

**/4.Clustering/2.Evaluation_Postprocessing/output/drift_test/
  `ai_company_dumbbell_K150.png`: Visualization
  `ai_consolidation_dot_K150.png`: Visualization
  `ai_topic_quadrant_K150.png`: Visualization
  
**/4.Clustering/2.Evaluation_Postprocessing/output/novelty_glosh/
  `novelty_glosh_results_all.csv`: novelty + GLOSH results
  `novel_glosh_result_coresentence.csv`: sentences with the lowest GLOSH scores
  `novel_cluster_{cluster_id}_glosh.html`: per-novel-cluster plots
  `novel_cluster_keywords_K{n_clusters}.csv`: top TF-IDF keywords per novel cluster
  `novelty_overview.html`: discovered novel clusters

```
-------

```
├─ 0.Data/
│  ├─ 0.Raw/
│  ├─ 1.Interim/
│  ├─ 2.Processed/
├─ 1.Data_Preprocessing/
│  └─ pre_processing_tech_v2.py
├─ 2.Vectorization/
│  ├─ 0.Qwen3_text_embedding/
│  │  └─ embedding_generator_transcript_Jan26.py
│  └─ 1.Vector_Preprocessing(Demean, L2)/
│     ├─ output/
│     └─ vector_preprocessing.ipynb
├─ 3.Dimensionality_Reduction/
│  ├─ 0.Setup/
│  │  └─ Dim_red_grid_search.ipynb
│  └─ 1.PCA+UMAP/
│     ├─ output/
│     └─ Dimensionality_reduction.ipynb
├─ 4.Clustering/
│  ├─ 0.Setup/
│  │  ├─ output/
│  │  ├─ 1.Parameter_Finder.ipynb
│  │  └─ 2.Bootstrapping.ipynb
│  ├─ 1.GMM/
│  │  ├─ output_test/
│  │  ├─ output_train/
│  │  ├─ 1.GMM_train.ipynb
│  │  └─ 2.GMM_test.ipynb
│  └─ 2.Evaluation_Postprocessing/
│     ├─ output/
│     │  ├─ drift_test/
│     │  ├─ entropy_evaluation/
│     │  ├─ manual_glosh_results/
│     │  └─ novelty_glosh_results/
│     ├─ 0.Entropy_evaluation.ipynb
│     ├─ 1.Drift_Testing.ipynb
│     ├─ 2.Impure_Cluster_GLOSH.ipynb
│     ├─ 2.Manual_GLOSH.ipynb
│     └─ 2.Novelty_GLOSH.ipynb
├─ 5.Visualization/
│  ├─ output_test/
│  ├─ output_train/
│  └─ 1.GMM_train_visual.ipynb
│  └─ 2.GMM_test_visual.ipynb
└─ requirements.txt
```
------
