# Practical Data Mining with Python — Labs

English companion labs by Prof. Dr. Ismail KIRBAS · academy/hightech

[Website](http://www.academyhightech.com) · [Contact](mailto:info@academyhightech.com)

Start with [the café notebook](01/Cafe.ipynb) or use the chapter map below. The 17 notebooks and 117 Python scripts cover data preparation, modeling, evaluation and a customer churn capstone.

## Run the examples

Clone this repository or download and extract the ZIP from GitHub. Open a terminal in the repository root. Use Python 3.13 and a fresh virtual environment in this directory. The tested package versions are provided for Windows. On other platforms, use Appendix B to install native packages.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m jupyter lab
~~~

Open a notebook from the table below. Restart the kernel and run the cells from top to bottom. Keep neighboring scripts and the datasets directory in place. Some examples import files from their own folder. Run individual scripts from inside that folder. A few examples write plots or reports there. Use a fresh copy to repeat an exercise if you need to keep the old output.

All three datasets are synthetic. Chapter 3 also includes a local copy of the churn dataset. Original column names, some data values and identifiers match the [Turkish companion](https://github.com/bmdersleri/ModernVeriMadenGirisKodlar). The linked animations and source repository include Turkish material. Chapter numbers follow the book, so source folder ch06b is Chapter 7. The notebooks contain runnable examples.

Timings, package versions and interpreter paths vary. In Chapter 6, scikit-learn 1.10 emits a deprecation warning for the C argument of LogisticRegression. 

| Folder | Reading order | Notebook | Original folder |
| --- | --- | --- | --- |
| 01 | Modern Data Mining and the CRISP-DM Process | [Cafe.ipynb](01/Cafe.ipynb) | ch01_giris_crisp_dm |
| 02 | Exploratory Data Analysis and Statistical Visualization | [EDA.ipynb](02/EDA.ipynb) | ch02_eda_gorsellestirme |
| 03 | Data Preprocessing: Missing Values, Outliers, and Transformations | [Preprocessing.ipynb](03/Preprocessing.ipynb) | ch03_veri_on_isleme |
| 04 | Feature Engineering and Dimensionality Reduction | [Examples.ipynb](04/Examples.ipynb) | ch04_boyut_indirgeme_ozellik_muhendisligi |
| 05 | Classification: Decision Trees, k-NN, Naive Bayes, Logistic Regression, and SVMs | [Examples.ipynb](05/Examples.ipynb) | ch05_siniflandirma_temelleri |
| 06 | Model Evaluation, Cross-Validation, and Metrics | [Examples.ipynb](06/Examples.ipynb) | ch06_model_degerlendirme_metrikler |
| 07 | Regression Analysis: Linear Regression, Regularization, and Regression Trees | [Examples.ipynb](07/Examples.ipynb) | ch06b_regresyon_analizi |
| 08 | Cluster Analysis: K-Means, Hierarchical Clustering, and DBSCAN | [Examples.ipynb](08/Examples.ipynb) | ch07_kumeleme_analizi |
| 09 | Association Rule Mining: Apriori and FP-Growth | [Examples.ipynb](09/Examples.ipynb) | ch08_birliktelik_kurallari |
| 10 | Ensemble Learning: Bagging and Random Forests | [Examples.ipynb](10/Examples.ipynb) | ch09_topluluk_ogrenmesi |
| 11 | Advanced Gradient Boosting: XGBoost, LightGBM, and Optimization | [Examples.ipynb](11/Examples.ipynb) | ch10_gradyan_artirma |
| 12 | Imbalanced Datasets and Real-World Data Pitfalls | [Examples.ipynb](12/Examples.ipynb) | ch11_dengesiz_veri_ve_tuzaklar |
| 13 | Introduction to Text Mining: TF-IDF and Sentiment Analysis | [Examples.ipynb](13/Examples.ipynb) | ch12_metin_madenciligi_nlp |
| 14 | Explainable AI and Model Interpretability | [Examples.ipynb](14/Examples.ipynb) | ch13_aciklanabilir_yapay_zeka_xai |
| 15 | Big Data, MLOps Fundamentals, Ethics, and Data Privacy | [Examples.ipynb](15/Examples.ipynb) | ch14_buyuk_veri_mlops_etik |
| 16 | Appendix A: Predicting Telco Churn and Reporting Model Explanations | [Examples.ipynb](16/Examples.ipynb) | app_a_capstone_proje |
| 17 | Appendix B: Setting Up Your Python Environment for Data Science | [Examples.ipynb](17/Examples.ipynb) | app_b_kurulum_rehberi |
