# Hinglish Campus Helpdesk Intent Classification

UCS551 mini project. Seven-class intent detection for Devanagari, Romanized and code-mixed campus queries, with traditional ML models and a neural network written from scratch in NumPy.

**Labels:** admission, fees, hostel, exams, placement, scholarships, out_of_scope.

**Report:** [docs/UCS551_Project_Report.docx](docs/UCS551_Project_Report.docx)

## Requirement checklist

| Task | What was done | Evidence |
|---|---|---|
| 1. Data collection and annotation | LLM-drafted seed queries, generated variants, public FAQ scrape for external testing, annotation guide | [data/raw](data/raw), [annotation guide](docs/annotation_guide.md), [ethics](docs/ethics_privacy.md), [scraper](src/scrape_faq.py) |
| 2. EDA and preprocessing | Duplicate, PII and leakage checks, class distribution, normalization, grouped splits | [notebook 01](notebooks/01_preprocessing_eda_features.ipynb) |
| 3. Features and reduction | BoW and TF-IDF; Chi-square, Mutual Information, Truncated SVD | [feature_comparison.csv](results/feature_comparison.csv) |
| 4. Traditional ML | KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, SVM with grouped 5-fold search | [notebook 02](notebooks/02_ml_models.ipynb), [results/ml](results/ml) |
| 5. DNN from scratch | Configurable layers; random, Xavier, He; Sigmoid, Tanh, ReLU, Leaky ReLU; softmax; manual backpropagation | [dnn.py](src/dnn.py), [notebook 03](notebooks/03_dnn_scratch.ipynb), [gradient checks](results/dnn/gradcheck.csv) |
| 6. Optimizers | Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam | [optimizers.py](src/optimizers.py), [results/dnn](results/dnn) |
| 7. Hyperparameter tuning | Own random search (40 trials), 3-seed confirmation, one-factor study | [dnn_tuning.py](src/dnn_tuning.py), [results/tuning](results/tuning) |
| 8. Regularization | L1, L2, inverted dropout, early stopping | [notebook 04](notebooks/04_tuning_regularization.ipynb), [results/regularization](results/regularization) |
| 9. Evaluation and error analysis | All metrics, confusion matrices, ROC, timing, misclassified queries | [notebook 05](notebooks/05_final_eval_robustness.ipynb), [results/stage6](results/stage6) |

## Data

| Property | Value |
|---|---|
| Total rows | 4,011 |
| Seed queries (LLM-drafted) | 1,133 |
| Program-generated variants | 2,878 (71.8%) |
| Scripts | 3,424 Romanized, 584 Devanagari, 3 mixed |
| Train / validation / test | 2,809 / 601 / 601 rows, grouped by seed |
| External FAQ evaluation set | 139 rows |

The main dataset is synthetic and is not real student data. One annotator reviewed 166 of the 1,133 seed queries. No second annotator or agreement score.

![Class distribution](results/figures/01_class_distribution.png)

## Feature comparison (validation macro F1, Logistic Regression)

| Representation | No reduction | Chi-square 2000 | Mutual Info 2000 | Truncated SVD 300 |
|---|---|---|---|---|
| BoW, char | 0.769 | 0.777 | 0.767 | 0.748 |
| BoW, word | 0.761 | 0.765 | 0.755 | 0.683 |
| TF-IDF, char | 0.787 | 0.776 | 0.747 | 0.743 |
| TF-IDF, word | 0.749 | 0.771 | 0.754 | 0.679 |

![Feature comparison](results/figures/06_feature_comparison.png)

## Traditional ML tuning

| Model | Search | Candidates | CV macro F1 | Val macro F1 | Untuned val F1 |
|---|---|---|---|---|---|
| Logistic Regression | grid | 7 | 0.816 ± 0.015 | 0.787 | 0.774 |
| SVM | grid | 10 | 0.818 ± 0.026 | 0.796 | 0.814 |
| KNN | grid | 20 | 0.701 ± 0.025 | 0.680 | 0.516 |
| Decision Tree | random(n_iter=20) | 20 | 0.655 ± 0.042 | 0.664 | 0.671 |
| Random Forest | random(n_iter=10) | 10 | 0.759 ± 0.031 | 0.754 | 0.763 |
| Naive Bayes | grid | 12 | 0.761 ± 0.031 | 0.746 | 0.716 |

![CV and validation](results/figures/07_ml_cv_vs_val.png)

## Optimizer comparison (2000-64-32-7 network, 50 epochs, 3 seeds)

| Optimizer | Learning rate | Batch | Updates | Val macro F1 |
|---|---|---|---|---|
| Batch GD | 0.1 | 2,809 | 50 | 0.247 |
| SGD | 0.001 | 1 | 140,450 | 0.762 |
| Mini-Batch GD | 0.1 | 32 | 4,400 | 0.769 |
| Momentum | 0.01 | 32 | 4,400 | 0.787 |
| RMSProp | 0.001 | 32 | 4,400 | 0.751 |
| Adam | 0.001 | 32 | 4,400 | 0.749 |

![Optimizer comparison](results/figures/10_dnn_optimizer_comparison.png)

## Hyperparameter tuning

Best configuration: one hidden layer of 128 ReLU units, random initialization, Mini-Batch GD, learning rate 0.1, batch size 32, 100 epochs. Validation macro F1 0.789.

![Activation, learning rate and batch size](results/figures/14_tuning_curves.png)

## Regularization (validation)

| Setting | Val loss | Val macro F1 |
|---|---|---|
| None | 1.169 | 0.749 |
| L2 = 0.001 | 0.695 | 0.772 |
| L1 = 0.001 | 0.730 | 0.777 |
| Early stopping | 0.651 | 0.783 |
| L2 + dropout + early stopping | 0.637 | 0.783 |

![Learning curves](results/figures/15_reg_learning_curves.png)

## Test results: clean (168 seed queries)

| Model | Accuracy | Precision | Recall | Macro F1 | Weighted F1 | ROC-AUC | Train (s) | Inference (ms) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.893 | 0.894 | 0.894 | 0.894 | 0.892 | 0.985 | 1.56 | 0.095 |
| KNN | 0.768 | 0.782 | 0.767 | 0.761 | 0.761 | 0.944 | 0.26 | 0.237 |
| Decision Tree | 0.679 | 0.698 | 0.678 | 0.683 | 0.684 | 0.894 | 1.13 | 0.081 |
| Random Forest | 0.833 | 0.853 | 0.834 | 0.838 | 0.837 | 0.975 | 7.91 | 0.265 |
| Naive Bayes | 0.815 | 0.820 | 0.815 | 0.805 | 0.805 | 0.975 | 0.34 | 0.086 |
| SVM | 0.887 | 0.890 | 0.887 | 0.888 | 0.887 | 0.978 | 5.09 | 1.226 |
| DNN-Mini-Batch GD | 0.786 | 0.821 | 0.787 | 0.786 | 0.788 | 0.967 | 2.92 | 0.002 |
| DNN-Momentum | 0.786 | 0.813 | 0.785 | 0.788 | 0.789 | 0.965 | 3.30 | 0.002 |
| DNN-RMSProp | 0.796 | 0.811 | 0.795 | 0.797 | 0.798 | 0.957 | 7.47 | 0.002 |
| DNN-Adam | 0.778 | 0.791 | 0.777 | 0.780 | 0.780 | 0.964 | 8.59 | 0.002 |
| DNN-Best | 0.800 | 0.828 | 0.799 | 0.804 | 0.805 | 0.971 | 7.13 | 0.003 |
| DNN-Adam-Reg | 0.804 | 0.828 | 0.803 | 0.808 | 0.809 | 0.971 | 2.38 | 0.003 |

Network rows are means over three seeds. Traditional model inference time includes vectorization; network time is the forward pass only.

## Test results: perturbed (601 rows, seeds and variants)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.870 | 0.868 | 0.870 | 0.982 |
| KNN | 0.765 | 0.759 | 0.761 | 0.948 |
| Decision Tree | 0.672 | 0.675 | 0.677 | 0.885 |
| Random Forest | 0.824 | 0.827 | 0.828 | 0.972 |
| Naive Bayes | 0.814 | 0.805 | 0.808 | 0.972 |
| SVM | 0.860 | 0.859 | 0.861 | 0.974 |
| DNN-Mini-Batch GD | 0.798 | 0.797 | 0.801 | 0.971 |
| DNN-Momentum | 0.811 | 0.813 | 0.816 | 0.970 |
| DNN-RMSProp | 0.808 | 0.807 | 0.810 | 0.965 |
| DNN-Adam | 0.811 | 0.809 | 0.812 | 0.971 |
| DNN-Best | 0.822 | 0.822 | 0.825 | 0.975 |
| DNN-Adam-Reg | 0.827 | 0.827 | 0.831 | 0.976 |

![ML vs DNN](results/figures/19_final_ml_vs_dnn.png)
![Confusion matrices](results/figures/20_confusion_matrices.png)
![ROC curves](results/figures/22_roc_curves.png)
![Training and inference time](results/figures/21_final_time_comparison.png)

## Error analysis

40 distinct clean test queries were misclassified by SVM or the best network: code mixing 17, class overlap 12, short text 7, ambiguity 3, label noise 1. See [error_analysis_categorized.csv](results/stage6/error_analysis_categorized.csv).

## Limitations

- The data is synthetic and from a single source.
- The network uses 2,000 Chi-square features while the traditional models use all 13,113, which puts the network at a disadvantage on Devanagari.
- The clean test set is small, so small differences in F1 should not be over-interpreted.

## Run

    pip install -r requirements.txt
    python -m pytest tests -q

Then run the notebooks in order from the `notebooks/` folder.

## Streamlit demo

Live query classifier with all models, benchmark tables, figures and error analysis.

    streamlit run app.py
