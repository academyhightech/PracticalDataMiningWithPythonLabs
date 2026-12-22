# Practical Data Mining with Python — Labs

English companion labs by Prof. Dr. Ismail KIRBAS · academy/hightech

[Website](http://www.academyhightech.com) · [Contact](mailto:info@academyhightech.com)

Start with [the café notebook](01/Cafe.ipynb) or use the chapter map below. The 17 notebooks and 125 Python scripts cover data preparation, modeling, evaluation and a customer churn capstone.

## Field labs

Run each self-contained script from the repository root with the environment described below.

- `python 03/customer_join.py` — How can a join change the churn rate?
- `python 06/grouped_validation.py` — Can the model recognize a customer it has never seen?
- `python 07/weekly_forecast.py` — Can a forecast beat last week’s orders?
- `python 08/anomaly_queue.py` — Which two observations deserve a closer look?
- `python 09/item_ranking.py` — What should the shop recommend next?
- `python 12/probability_check.py` — Does a score of 0.90 mean nine out of ten?
- `python 16/retention_trial.py` — Which customers does an offer actually help?

## Run the examples

Clone this repository or download and extract the ZIP from GitHub. Open a terminal in the repository root. Use Python 3.13 and a fresh virtual environment in this directory. The tested package versions are provided for Windows. On other platforms, use Appendix B to install native packages.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m jupyter lab
~~~

Open a notebook from the table below. Restart the kernel and run the cells from top to bottom. Keep neighboring scripts and the datasets directory in place. Some examples import files from their own folder. Run individual scripts from inside that folder. A few examples write plots or reports there. Use a fresh copy to repeat an exercise if you need to keep the old output.

All three datasets are synthetic. Chapter 3 also includes a local copy of the churn dataset. Column names, data values, code and output are in English. Folders 01 to 15 follow the book's chapter numbers, and folders 16 and 17 hold Appendices A and B. The notebooks contain runnable examples.

Timings, package versions and interpreter paths vary. In Chapter 6, scikit-learn 1.10 emits a deprecation warning for the C argument of LogisticRegression.

| Folder | Reading order | Notebook |
| --- | --- | --- |
| 01 | Modern Data Mining and the CRISP-DM Process | [Cafe.ipynb](01/Cafe.ipynb) |
| 02 | Exploratory Data Analysis and Statistical Visualization | [EDA.ipynb](02/EDA.ipynb) |
| 03 | Data Preprocessing: Missing Values, Outliers, and Transformations | [Preprocessing.ipynb](03/Preprocessing.ipynb) |
| 04 | Feature Engineering and Dimensionality Reduction | [Examples.ipynb](04/Examples.ipynb) |
| 05 | Classification: Decision Trees, k-NN, Naive Bayes, Logistic Regression, and SVMs | [Examples.ipynb](05/Examples.ipynb) |
| 06 | Model Evaluation, Cross-Validation, and Metrics | [Examples.ipynb](06/Examples.ipynb) |
| 07 | Regression Analysis: Linear Regression, Regularization, and Regression Trees | [Examples.ipynb](07/Examples.ipynb) |
| 08 | Cluster Analysis: K-Means, Hierarchical Clustering, and DBSCAN | [Examples.ipynb](08/Examples.ipynb) |
| 09 | Association Rule Mining: Apriori and FP-Growth | [Examples.ipynb](09/Examples.ipynb) |
| 10 | Ensemble Learning: Bagging and Random Forests | [Examples.ipynb](10/Examples.ipynb) |
| 11 | Advanced Gradient Boosting: XGBoost, LightGBM, and Optimization | [Examples.ipynb](11/Examples.ipynb) |
| 12 | Imbalanced Datasets and Real-World Data Pitfalls | [Examples.ipynb](12/Examples.ipynb) |
| 13 | Introduction to Text Mining: TF-IDF and Sentiment Analysis | [Examples.ipynb](13/Examples.ipynb) |
| 14 | Explainable AI and Model Interpretability | [Examples.ipynb](14/Examples.ipynb) |
| 15 | Big Data, MLOps Fundamentals, Ethics, and Data Privacy | [Examples.ipynb](15/Examples.ipynb) |
| 16 | Appendix A: Predicting Telco Churn and Reporting Model Explanations | [Examples.ipynb](16/Examples.ipynb) |
| 17 | Appendix B: Setting Up Your Python Environment for Data Science | [Examples.ipynb](17/Examples.ipynb) |
