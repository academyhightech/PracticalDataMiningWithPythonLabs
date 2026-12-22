# File: ChapterMiniApp.py
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

class ChurnClassifierComparer:
    """Mini application comparing five classifiers on the same dataset."""

    def __init__(self, random_seed=99):
        self.random_seed = random_seed
        self.models_by_name = {}
        self.cv_results = {}

    def generate_data(self, sample_count=300):
        # Synthetic churn data: contract_months, monthly_bill, complaint_count
        np.random.seed(self.random_seed)
        contract_months = np.random.randint(1, 60, sample_count)
        monthly_bill = np.random.uniform(20, 150, sample_count)
        complaint_count = np.random.randint(0, 6, sample_count)

        churn_label = (
            (contract_months < 12).astype(int) * 0.4
            + (complaint_count >= 3).astype(int) * 0.4
            + (monthly_bill > 110).astype(int) * 0.2
            + np.random.normal(0, 0.1, sample_count)
        ) > 0.5
        self.churn_label = churn_label.astype(int)
        self.feature_matrix = np.column_stack(
            [contract_months, monthly_bill, complaint_count]
        ).astype(float)
        return self

    def split_data(self):
        # The test set is split off first and is not used until selection is complete
        X_train, X_test, y_train, y_test = train_test_split(
            self.feature_matrix,
            self.churn_label,
            test_size=0.3,
            random_state=self.random_seed,
        )
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        return self

    def define_models(self):
        # Scale-sensitive models are kept in a Pipeline with their scaler,
        # so the scaler is re-learned in every cross-validation fold
        seed = self.random_seed
        self.models_by_name = {
            "decision_tree": DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=8, random_state=seed
            ),
            "knn": Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=7)),
            ]),
            "naive_bayes": GaussianNB(),
            "logistic_regression": Pipeline([
                ("scaler", StandardScaler()),
                ("logistic", LogisticRegression(random_state=seed)),
            ]),
            "svm": Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=1.0, random_state=seed)),
            ]),
        }
        return self

    def cross_validate(self, n_folds=5):
        # Selection relies only on the cross-validation score on the training set
        for model_name, model in self.models_by_name.items():
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train, cv=n_folds
            )
            self.cv_results[model_name] = (cv_scores.mean(), cv_scores.std())
        return self

    def test_selected(self):
        # The test set is consulted only for the selected model, and only once
        self.selected_model = max(
            self.cv_results, key=lambda name: self.cv_results[name][0]
        )
        model = self.models_by_name[self.selected_model]
        model.fit(self.X_train, self.y_train)
        self.test_accuracy = accuracy_score(self.y_test, model.predict(self.X_test))
        return self

    def print_report(self):
        print("=== Churn classifier comparison report ===")
        print("5-fold cross-validation (training set only):")
        for model_name, (mean, std) in sorted(
            self.cv_results.items(), key=lambda item: item[1][0], reverse=True
        ):
            print(f"  {model_name:20s}: {mean:.3f} ± {std:.3f}")
        print(f"\nSelected model: {self.selected_model}")
        print(f"Test accuracy (single evaluation): {self.test_accuracy:.3f}")

def main():
    # Flow: generate data -> split -> define -> cross-validate -> test -> report
    app = ChurnClassifierComparer(random_seed=99)
    app.generate_data(sample_count=300).split_data().define_models()
    app.cross_validate().test_selected().print_report()

if __name__ == "__main__":
    main()
