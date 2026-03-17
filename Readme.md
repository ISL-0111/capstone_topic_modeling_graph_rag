Project Notes

[ ] (TBD) Clustering sanity check(Qualitative) After parameter optimization, best K is 100.....what if more than that

[ ] (TBD) Check if we need to update pre_processing_v1.py. Currently, this is based on consumer staple

[ ] (TBD) Opmitize Visualization (earning_dashboard.py & 1.GMM_train.ipynb) This file is the first stage GMM visualization only

[ ] (TBD) Upload 'Dimensionality reduction gridsearch code' and 'result' to /Users/ilseoplee/Capstone/capstone/Transcript/3.Dimensionality_Reduction/0.0.Setup

[ ] (TBD) Check if 1.Temporal Cluster Drift.ipynb make sense (/Users/ilseoplee/Capstone/capstone/Transcript/4.0.Clustering/1.1.Evaluation_Postprocessing/1.Temporal_Cluster_Drift.ipynb)

[ ] (TBD) Check if 2.Impure_Cluster_GLOSH.ipynb (HDBSCAN + GLOSH) makes sense (/Users/ilseoplee/Capstone/capstone/Transcript/4.0.Clustering/1.1.Evaluation_Postprocessing/2.Impure_Cluster_GLOSH.ipynb)

[ ] (TBD) Update visulization of HDBSCAN with GLOSH (metadata, TF-IDF)

[ ] (TBD) Walkthrough entire pipeline 

[ ] (TBD) Confirm temporal cluster drift code (/Users/ilseoplee/Capstone/capstone/Transcript/4.0.Clustering/1.1.Evaluation_Postprocessing/1.Temporal_Cluster_Drift.ipynb)

-----------------------------------------------------

---

**Sumamry**
(1) Data Processing: IT industry (Q&A, CEO data only)
(2) Vectorization: 1024 dimensions (Qwen 3 0.6B)
(3) Vector Preprocessing: Demeaning + L2 normalization
(4) Dimensionality Reduction  PCA 256 to UMAP 30
(5) Clustering: GMM (K=100, Covariance_type=tied)
   - Quantitative Evaluation: Entropy, BIC, ARI (New)
(6) Post_Processing
   - Temporal Cluster Drift (New)
   - Hierarchical Clustering (New)
     - Method1. Manual + HDBSCAN GLOSH: Manually specify clusters and apply HDBSCAN for in-depth analysis (GMM related)
     - Method2. Novelty + HDBSCAN GLOSH: Discover novel patterns automatically, then apply HDBSCAN+GLOSH (GMM independent)
        - -> Measure 2025 novelty by calculating its distance to the 2023–24 UMAP cluster. High distance indicates a 'Novel Pattern'
(7) Evaluation : Qualitative evaluation using visualization

## End-to-end Pipeline

The core pipeline for earnings transcripts is organized by folder as follows:

1. **Transcript/1.Data_Preprocessing**  
   - Clean and normalize raw transcript JSON/CSV into a consistent intermediate format. (from Chris)  
   - Handle basic text cleaning, splitting, and metadata extraction.

2. **Transcript/2.Vectorization**  
   - `0.Qwen3_text_embedding/`: generate high-dimensional sentence/document embeddings with Qwen3.  
   - `1.Vector_Preprocessing(Demean, L2)/`: apply **demean + L2 normalization**:  
     - Train data: compute mean vector on 23–24 train, save to `output_mean`.  
     - Test data: subtract the **train mean** from 23-24 test and L2-normalize (for checking topic drift across years).

3. **Transcript/3.Dimensionality_Reduction**  
   - `1.PCA+UMAP/Dimensionality_reduction.ipynb`:  
     - PCA(1024→512) and UMAP(512→30) **only on 23–24 train**.  
     - Save frozen reducers and 30D embeddings:  
       - `embeddings_2324_pca256_umap30.npy` (train)  
       - `embeddings_2025_pca256_umap30_FROZEN2324.npy` (test projected into the same embedding space).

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

0.Data/0.Raw/snp500_transcripts23to25.csv
0.Data/1.Interim/1.1_Vectorization_Feb24/*.jsonl
0.Data/1.Interim/1.2_L2_Demean_Feb24/*.jsonl
0.Data/2.Processed/1.1_Vectorization_Feb24/*.jsonl
0.Data/2.Processed/1.2_L2_Demean_Feb24/*.jsonl
3.Dimensionality_Reduction/**/output/**/*.joblib
4.Clustering/1.GMM/output_train/gmm_soft_probabilities_K100.csv
4.Clustering/1.GMM/output_test/gmm_soft_probabilities_FROZEN2324_K100.csv

-------
File Tree as of Mar16 (Full Version including grid search)

```
capstone/
├─ 0.Data/
│  ├─ 0.Raw/
│  │  ├─ snp500_transcripts23to25.csv
│  │  └─ Universe.xlsx
│  ├─ 1.Interim/
│  │  ├─ Sample_IT_Feb24/
│  │  │  ├─ sentence_split_test_25.csv
│  │  │  └─ sentence_split_train_23_24.csv
│  ├─ 2.Processed/
│  │  ├─ 1.1_Vectorization_Feb24/
│  │  │  ├─ sentence_split_test_25_vectorization_20260224_Qwen3_1024_InstrAware.jsonl
│  │  │  └─ sentence_split_train_23_24_vectorization_20260224_Qwen3_1024_InstrAware.jsonl
│  │  └─ 1.2_L2_Demean_Feb24/
│  │     ├─ sentence_split_test_25_vectorization_20260224_Qwen3_1024_InstrAware_L2_demean.jsonl
│  │     └─ sentence_split_train_23_24_vectorization_20260224_Qwen3_1024_InstrAware_L2_demean.jsonl
├─ 1.Data_Preprocessing/
│  └─ pre_processing_tech_v2.py
├─ 2.Vectorization/
│  ├─ 0.Qwen3_text_embedding/
│  │  └─ embedding_generator_transcript_Jan26.py
│  └─ 1.Vector_Preprocessing(Demean, L2)/
│     ├─ output_mean/
│     │  └─ sentence_split_train_23_24_vectorization_20260224_Qwen3_1024_InstrAware_mean.joblib
│     └─ vector_preprocessing.ipynb
├─ 3.Dimensionality_Reduction/
│  ├─ 0.Setup/
│  │  └─ Dim_red_grid_search.ipynb
│  └─ 1.PCA+UMAP/
│     ├─ output/
│     │  └─ frozen_reducers_2324/
│     │     ├─ embeddings_2025_pca256_FROZEN2324.npy
│     │     ├─ embeddings_2025_pca256_umap30_FROZEN2324.npy
│     │     ├─ embeddings_2324_pca256_umap30.npy
│     │     ├─ embeddings_2324_pca256.npy
│     │     ├─ metadata_fit2324.json
│     │     ├─ pca256_fit2324.joblib
│     │     └─ umap30_from_pca256_fit2324.joblib
│     └─ Dimensionality_reduction.ipynb
├─ 4.Clustering/
│  ├─ 0.Setup/
│  │  ├─ output/
│  │  │  ├─ ari_summary.csv
│  │  │  ├─ bootstrap_results.csv
│  │  │  ├─ final_recommendation.txt
│  │  │  ├─ gmm_grid_search_results.csv
│  │  │  └─ optimal_parameters.txt
│  │  ├─ 1.Parameter_Finder.ipynb
│  │  └─ 2.Bootstrapping.ipynb
│  ├─ 1.GMM/
│  │  ├─ output_test/
│  │  │  ├─ embedding_2d_FROZEN2324_K100.npy
│  │  │  ├─ gmm_soft_probabilities_FROZEN2324_K100.csv
│  │  │  ├─ topic_keywords_FROZEN2324_K100.csv
│  │  │  ├─ topic_representatives_FROZEN2324_K100.csv
│  │  │  └─ topic_summary_FROZEN2324_K100.csv
│  │  ├─ output_train/
│  │  │  ├─ embedding_2d_K100.npy
│  │  │  ├─ gmm_model_2324_K100.joblib
│  │  │  ├─ gmm_soft_probabilities_K100.csv
│  │  │  ├─ scaler_2324_K100.joblib
│  │  │  ├─ topic_keywords_K100.csv
│  │  │  ├─ topic_representatives_K100.csv
│  │  │  └─ topic_summary_K100.csv
│  │  ├─ 1.GMM_train.ipynb
│  │  └─ 2.GMM_test.ipynb
│  └─ 2.Evaluation_Postprocessing/
│     ├─ output/
│     │  ├─ drift_test/
│     │  │  ├─ category_share_delta_K100.csv
│     │  │  ├─ company_drift_K100.csv
│     │  │  ├─ loglik_points_2025_K100.csv
│     │  │  ├─ loglik_points_2324_K100.csv
│     │  │  ├─ loglik_summary_K100.csv
│     │  │  ├─ topic_centroid_shift_K100.csv
│     │  │  └─ topic_share_delta_K100.csv
│     │  ├─ manual_glosh_results/
│     │  │  ├─ manual_cluster_12_glosh.html
│     │  │  ├─ manual_cluster_2_glosh.html
│     │  │  ├─ manual_cluster_33_glosh.html
│     │  │  ├─ manual_cluster_4_glosh.html
│     │  │  ├─ manual_cluster_76_glosh.html
│     │  │  ├─ manual_cluster_keywords_K5.csv
│     │  │  └─ manual_glosh_results_all.csv
│     │  └─ novelty_glosh_results/
│     │     ├─ novel_cluster_12_glosh.html
│     │     ├─ novel_cluster_3_glosh.html
│     │     ├─ novel_cluster_5_glosh.html
│     │     ├─ novel_cluster_7_glosh.html
│     │     ├─ novel_cluster_9_glosh.html
│     │     ├─ novel_cluster_keywords_K15.csv
│     │     ├─ novelty_glosh_results_all.csv
│     │     └─ novelty_overview.html
│     ├─ 0.Entropy_evaluation.ipynb
│     ├─ 1.drift_testing.ipynb
│     ├─ 2.Impure_Cluster_GLOSH.ipynb
│     └─ memo.txt
├─ 5.Visualization/
│  ├─ output/
│  │  └─ gmm_clusters_K100.html
│  └─ earning_dashboard.ipynb
├─ .gitignore
├─ .Rhistory
├─ Readme.md
└─ requirements.txt


```

------

**Summary**
(1) Data Preprocessing: IT industry only (CEO / management Q&A)
(2) Vectorization: 1024‑dim embeddings (Qwen3 0.6B)
(3) Vector Preprocessing: Demeaning + L2 normalization
(4) Dimensionality Reduction: PCA 256 → UMAP 30
(5) Clustering: GMM (K=100, covariance_type = tied)
    - Quantitative Evaluation: Entropy, BIC, ARI (new)
(6) Post‑Processing & Evaluation:
    - Temporal Cluster Drift (new)
    - Hierarchical Subtopics (new)
      - Method 1. Manual + HDBSCAN GLOSH: manually select candidate topics, then run HDBSCAN+GLOSH for in‑depth analysis (GMM‑related).
      - Method 2. Novelty + HDBSCAN GLOSH: automatically detect novel patterns (2025 vs 23–24), then apply HDBSCAN+GLOSH (GMM‑independent).
        - 2025 novelty is measured as the distance from 23–24 in frozen UMAP space; larger distance ⇒ more “novel” pattern.
(7) Visualization: Qualitative evaluation via interactive dashboards and HTML reports.

## End‑to‑End Pipeline

The core pipeline for earnings call transcripts is organized as follows:

1. **1.Data_Preprocessing/**  
   - **Purpose**: Filter to IT sector and relevant speakers (e.g. CEO, management), and produce clean, sentence‑level data with metadata.
   - **Input**: Raw transcripts (`0.Data/0.Raw/snp500_transcripts23to25.csv`, `Universe.xlsx`).
   - **Output**: Sentence‑split, cleaned transcripts for 23–24 (train) and 2025 (test).

2. **2.Vectorization/**  
   - **Purpose**: Convert each sentence into a 1024‑dimensional embedding with Qwen3 (0.6B).
   - **Input**: Cleaned sentence‑level transcripts.
   - **Output**: JSONL files with 1024‑dim embeddings  
     (e.g., `sentence_split_train_23_24_vectorization_..._1024.jsonl`, `..._test_25_..._1024.jsonl`).

3. **2.Vector_Preprocessing(Demean, L2)/**  
   - **Purpose**: Make embeddings comparable across years via demeaning + L2 normalization.
   - **Input**: 1024‑dim embeddings (23–24, 2025).
   - **Output**:  
     - Train mean vector (23–24).  
     - Demeaned + L2‑normalized embeddings for 23–24 and 2025 (using the 23–24 train mean).

4. **3.Dimensionality_Reduction/1.PCA+UMAP/**  
   - **Purpose**: Reduce 1024D embeddings to a 30D space suitable for clustering and visualization.
   - **Input**: 1024D (demean + L2) embeddings for 23–24 train.
   - **Output**:  
     - Frozen PCA(1024→256) and UMAP(256→30) reducers (fit on 23–24 only).  
     - 30D embeddings:  
       - `embeddings_2324_pca256_umap30.npy` (23–24 train)  
       - `embeddings_2025_pca256_umap30_FROZEN2324.npy` (2025 projected into the same space).

5. **4.Clustering/0.Setup/** – *GMM Model Selection*  
   - `1.Parameter_Finder.ipynb`  
     - Grid search over **K** and **covariance_type** on 30D train embeddings.  
     - K candidates (limited by compute): `K_VALUES = [10, 20, ..., 100]`  
       Covariance types: `['tied', 'diag', 'spherical']` (excluding `full`).  
     - Evaluate **BIC** and **entropy**, combine into a single score:  
       - BIC (40%): penalizes too many clusters / overly complex covariance.  
       - Entropy (60%): rewards sharper topic boundaries (clear separation).  
     - Output: `gmm_grid_search_results.csv`.
   - `2.Bootstrapping.ipynb`  
     - Bootstrap stability test on the top candidate models (e.g. top 3 by BIC+entropy).  
     - Compute mean / std **ARI (Adjusted Rand Index)** to assess robustness across resamples.  
       - ARI ≈ 1.0 ⇒ nearly identical clusterings.  
     - Output: `bootstrap_results.csv`, `final_recommendation.txt` (chosen K and covariance_type).

6. **4.Clustering/1.GMM/** – *Train on 23–24, Freeze for 2025*  
   - `1.GMM_train.ipynb`  
     - Input: 23–24 frozen 30D embeddings, `final_recommendation.txt`.  
     - Train final GMM (K=100, cov=tied) + scaler on 23–24 only.  
     - Output:  
       - `scaler_2324_K{K}.joblib`, `gmm_model_2324_K{K}.joblib`  
       - `gmm_soft_probabilities_K{K}.csv` (23–24: soft probs, hard labels, entropy, etc.)  
       - `embedding_2d_K{K}.npy` (2D UMAP for dashboard)  
       - `topic_representatives_K{K}.csv`, `topic_keywords_K{K}.csv`, `topic_summary_K{K}.csv`.
   - `2.GMM_test.ipynb`  
     - Input: 2025 frozen 30D embeddings + frozen 23–24 scaler/GMM.  
     - Transform 2025 with the 23–24 scaler, predict soft probabilities & labels via frozen GMM.  
     - Output: `gmm_soft_probabilities_FROZEN2324_K{K}.csv` (2025, scored in 23–24 topic space).

7. **4.Clustering/2.Evaluation_Postprocessing/**  
   - `0.Entropy_evaluation.ipynb`  
     - Analyze per‑topic entropy, max probability, topic size distribution, and identify **high‑entropy (impure) topics**.  
   - `1.drift_testing.ipynb`  
     - Join 23–24 and 2025 GMM outputs (soft shares).  
     - Measure **topic distribution drift** over time (JS distance, KL, TV, etc.)  
       at global and company level (topics that grow/shrink from 23–24 to 2025).  
   - `2.Impure_Cluster_GLOSH.ipynb`  
     - For high‑entropy and/or high‑drift topics, run **HDBSCAN + GLOSH** on the joint 30D space (23–24 + 2025).  
     - Output: per‑topic HTML reports showing hierarchical subclusters and high‑GLOSH outliers (= emerging or anomalous patterns).

8. **5.Visualization/**  
   - `earning_dashboard.py` / `earning_dashboard.ipynb`  
     - Dash app that loads **GMM outputs + 2D UMAP** for 23–24.  
     - Features:  
       - Interactive 2D cluster plot (color by topic).  
       - Keyword/company search with highlighted points.  
       - Cluster‑level panel: topic size, keywords, representative sentences, sample documents.  
     - GLOSH HTML reports (from `2.Impure_Cluster_GLOSH.ipynb`) are styled to match the dashboard but are **standalone HTML pages** (not embedded inside Dash).