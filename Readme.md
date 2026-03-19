### Topic Modeling and Novelty Detection (IT Earning Call Transcripts case)
-----

#### About/Overview
- **Objective**: To automatically discover granular discussion topics from earning calls in 2023-2024 and identifies emerging novel topics in 2025 through NLP analysis.
>
- **Data**: IT-sector earning call transcripts from 2023 to 2025 (30 Companies)

  - 2023-2024: Training Set (78,303 sentences)
  - 2025: Test Set (44,512 sentences)
>
- **Pipeline** <br/>
(1) Data Processing: IT industry (CEO Q&A)<br/>
(2) Vectorization: 1024 dimensional embeddings (Qwen3 0.6B) + Demeaning + L2 normalization<br/>
(3) Dimensionality Reduction: PCA 256 to UMAP 30<br/>
(4) Clustering: GMM<br/>
(5) Evaluation & Post_Processing: Entropy, Topic Drift, Novel topics Detection<br/>
(6) Visualization: Dashboard<br/>

-----
#### Setup

1. **Clone repo**
```bash
git clone --single-branch -b Topic_Clustering_0319 https://github.com/danishmaknojia/capstone.git
```

2. **Intall Python Dependencies**
```bash
pip install -r requirements.txt
```

3. **Download Raw Data**
```
1) Transcript
https://duke.box.com/s/2u4omfk5vd6p5z9oykbvrahh1jsgl1c8
2) GICS code
https://duke.box.com/s/dljwj8tbv4u561lej9ru9q7fro7xq1pn

Save to: **/0.Data/0.Raw
```
----
#### Usage

1. **Data Preprocessing**
```bash
**/1.Data_Preprocessing/pre_processing_tech_v2.py
```
- Filter raw transcripts for the IT industry and CEO Q&A segments.
- Clean and tokenize transcripts at the ` sentence level`.
- Apply an 80th percentile word count threshold to split long sentences.


2. **Vectorization & Preprocessing**
```bash
Vectorization: 
  **/2.Vectorization/0.Qwen3_text_embedding/embedding_generator_transcript_Jan26.py
Preprocessing(Demeaning + L2 Normalization):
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
*Note: Selected presets = PCA(256), UMAP(30), N_NEIGHBORS(30), MIN_DIST(0.05)*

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
- Grid search over(K=[10,..,100], Covariance types=['tied','diag','spherical']), measuring entropy and BIC
- Stability test on the top candidate models measuring ARI(Adjusted Rand Index)
- Execute GMM clustering
- To save time, skip the `Parameter Finder`, `Bootstrapping`, and run `GMM` with the preset parameter.<br/>
*Note: Selected presets = K(100), Covariance types(tied)*


5. **Evaluation & Postprocessing**
```bash
Entropy evaluation:
  **/4.Clustering/2.Evaluation_Postprocessing/0.Entropy_evaluation.ipynb
Drift Testing: 
  **/4.Clustering/2.Evaluation_Postprocessing/1.Drift_Testing.ipynb
In-depth HDBSCAN: 
  **/4.Clustering/2.Evaluation_Postprocessing/2.Novelty_GLOSH.ipynb
  **/4.Clustering/2.Evaluation_Postprocessing/2.Manual_GLOSH.ipynb (Optional)
```
- Analyze per‑topic entropy, max probability, and size distribution to identify impure(high-entopy) topics.
- Quantify topic distribution shift between 2023-2024 and 2025, and validate their statistical significance.
- In-Depth Analysis with HDBSCAN
  1) **Novelty Discovery**: Identify 2025 novel topics by measuring distance from the 2023–2024 baseline and clustering them using HDBSCAN to find emerging trends.
  2) Granular Re-clusering(Optional): Run HDBSCAN on high-entropy or high-drift topics for finer-grained insights.

6. **Visualization (TBD)**
```bash
**/5.Visualization/earning_dashboard.ipynb
```
- Interactive 2D cluster plot, including TF-IDF, Company names, Entropy ...(TBD)

------
#### Outputs
**GMM**
```bash
**/4.Clustering/1.GMM/output_train/
  `topic_representatives_K100.csv`: Top-3 sentences per topic by max probability
  `topic_keywords_K100.csv`: TF-IDF keywords per topic
  `topic_summary_K100.csv`: Per-topic doc count, avg entropy, avg max prob
  `gmm_soft_probabilities_K100.csv`: Per-sentence soft probs + hard label, entropy, text
```
**Evaluation & Postprocessing**
```bash
**/4.Clustering/2.Evaluation_Postprocessing/output/entropy_evaluation/cluster_entropy_stats_K100_tied.csv: Cluster quality evalatuon table(Per-topic n_docs, entropy)

**/4.Clustering/2.Evaluation_Postprocessing/output/drift_test/
  `drift_summary_K100.csv`: Overall topic drift significance summary
  `topic_share_delta_K100.csv`: Topic-level share change table
  `loglik_summary_K100.csv`: Frozen-model fit shift summary
  `topic_centroid_shift_K100.csv`: Topic-level centroid movement summary
  `company_drift_K100.csv`: Company-level drift summary

**/4.Clustering/2.Evaluation_Postprocessing/output/novelty_glosh/
  `novelty_glosh_results_all.csv`: novelty + GLOSH results
  `novel_cluster_{cluster_id}_glosh.html`: per-novel-cluster plots
  `novel_cluster_keywords_K{n_clusters}.csv`: top TF-IDF keywords per novel cluster
  `novelty_overview.html`: discovered novel clusters

```

- 

## End-to-end Pipeline

4. **Transcript/4.0.Clustering/0.0.Setup** – *GMM Model Parameter Search*  
   - `1.Parameter_Finder.ipynb`: grid search over *K* and *covariance type* on the 30D train embeddings. 
     - Due to the limited computing power, Use K_VALUES = list(range(10, 101, 10))  #Test # [10, 20, 30, ..., 100] COVARIANCE_TYPES = ['tied', 'diag', 'spherical'] # excluding 'full'
     - Evaluate **BIC + entropy**, build a combined score, and save `gmm_grid_search_results.csv`.
     - BIC is to Penalizes excessive clusters (K) and overly complex covariance structures.(Finding the simple, but strong model)
     - Entropy is Measures the sharpness of cluster/topic boundaries. (Finding clear separation)
     - Evaluatinon Score = BIC(40%) + Entropy(60%) -> more weight on finding granular topics 
   - `2.Bootstrapping.ipynb`: bootstrap stability test on top candidate models. (top 3 due to the limited computing power)  
     - Compute **mean ARI(Adjusted Rand Index) / std ARI** and combine with BIC/entropy to select the final GMM.
     - ARI measures the similarity between clustering results to check robustness (interpretation: 1.0 is perfect match)
     - Save `bootstrap_results.csv` and `final_recommendation.txt`.

5. **Transcript/4.0.Clustering/1.0.GMM** – *GMM Training(23-24) & Test Inference(25)*  
   - `1.GMM_train.ipynb`:  
     - Load 23–24 frozen 30D embeddings, train final GMM with parameters from `final_recommendation.txt`.  
     - Save artifacts: scaler, GMM model, `gmm_soft_probabilities_K{K}.csv`, 2D UMAP for dashboard, topic reps/keywords.  
   - `2.GMM_test.ipynb`:  
     - Load 2025 30D frozen embeddings and the frozen 23–24 GMM model.  
     - Predict soft probabilities and labels for 2025, save  
       `gmm_soft_probabilities_FROZEN2324_K{K}.csv`.

6. **Transcript/4.0.Clustering/1.1.Evaluation & Evaluation_Postprocessing**  
   - `evaluation.ipynb`:  
     - Detailed evaluation of the final GMM on 23–24 train (entropy, max_probability, topic size, optional AIC/BIC, 2D plots).  
   - `1.Temporal_Cluster_Drift.ipynb`:  
     - Combine **23–24 train** and **2025 frozen** outputs.  
     - Compare **topic mixture per year/period** (share_train vs share_test) to detect topics that grow/shrink over time.  
   - `2.Impure_Cluster_GLOSH.ipynb`  (**In-depth Clustering Visualization**):  
     - For topics with strong drift and/or high entropy, run **HDBSCAN + GLOSH** in the frozen 30D space (joint 23–24 + 2025).  
     - Identify dense subclusters (emerging topic candidates) and high-GLOSH outliers, and export **per-topic HTML files** for hierarchical-clustering deep dives.

7. **Transcript/5.Visualization**  
   - `earning_dashboard.py`: Dash app that loads the ***GMM outputs*** and 2D UMAP embeddings (train 23–24).  
     - Provides an interactive UI to explore clusters, search by text/company, and inspect representative sentences based on the **GMM model only**.  
     - The GLOSH deep-dive HTML outputs from `2.Impurgite_Cluster_GLOSH.ipynb` are styled to match this UI, but are **separate standalone HTML visualizations** (they are not rendered inside the Dash app).

-------
**Files Over 99MB** 

!Note! To run the code, manually download `0.Data/0.Raw/snp500_transcripts23to25.csv` to your environment before execution

Large data files
0.Data/0.Raw/snp500_transcripts23to25.csv
0.Data/2.Processed/1.1_Vectorization_Feb24/*.jsonl
0.Data/2.Processed/1.2_L2_Demean_Feb24/*.jsonl

Large model files
3.Dimensionality_Reduction/**/output/**/*.joblib

Large CSV output files
4.Clustering/1.GMM/output_train/gmm_soft_probabilities_K100.csv
4.Clustering/1.GMM/output_test/gmm_soft_probabilities_FROZEN2324_K100.csv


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
│  ├─ output/
│  └─ earning_dashboard.ipynb
└─ requirements.txt
```
------