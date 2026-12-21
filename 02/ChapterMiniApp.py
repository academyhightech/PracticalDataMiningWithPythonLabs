import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class StudentEDA:
    """Runs basic EDA operations on student performance data."""

    def __init__(self, students):
        # The DataFrame is stored inside the class.
        # All analyses build on the same data step by step.
        # Missing values are checked before analysis.
        self.students = students.copy()

    def validate_data(self):
        required_columns = [
            "study_hours",
            "absences",
            "exam_score",
            "department",
        ]
        missing_columns = set(required_columns) - set(
            self.students.columns
        )

        if missing_columns:
            raise ValueError(f"Missing columns: {missing_columns}")

        # Missing values are reported before filling; afterward the
        # count would be 0.
        print("Missing values (before filling):")
        print(self.students.isnull().sum())

        median = self.students["study_hours"].median()
        self.students["study_hours"] = self.students[
            "study_hours"
        ].fillna(median)
        print(
            f"Missing study_hours filled with the median ({median:.1f})."
        )

    def print_summary(self):
        # Descriptive statistics are printed.
        # Skewness summarizes the shape of the distribution.
        # The correlation matrix is prepared for the next plot.
        print("\nDescriptive statistics:")
        print(self.students.describe())

        skewness = self.students["exam_score"].skew()
        print(f"\nScore skewness: {skewness:.2f}")

        correlation_matrix = self.students.corr(numeric_only=True)
        print("\nCorrelation matrix:")
        print(correlation_matrix)
        return correlation_matrix

    def generate_plots(self, correlation_matrix):
        # The first plot shows the score distribution.
        # The second plot compares department groups.
        # The third plot summarizes all numeric relationships.
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        sns.histplot(
            data=self.students, x="exam_score", kde=True, ax=axes[0]
        )
        axes[0].set_title("Score distribution")

        sns.boxplot(
            data=self.students,
            x="department",
            y="exam_score",
            ax=axes[1],
        )
        axes[1].set_title("Score by department")

        sns.heatmap(
            correlation_matrix,
            annot=True,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            ax=axes[2],
        )
        axes[2].set_title("Correlation heatmap")

        plt.tight_layout()
        plt.show()


def main():
    # Sample student data is created for the application.
    # All EDA techniques are applied together in the same context.
    # The results inform data preparation decisions.
    students = pd.DataFrame(
        {
            "department": [
                "Computer Science",
                "Computer Science",
                "Electrical Engineering",
                "Electrical Engineering",
                "Computer Science",
                "Electrical Engineering",
            ],
            "study_hours": [8, 12, None, 18, 22, 15],
            "absences": [10, 6, 8, 3, 1, 5],
            "exam_score": [56, 70, 65, 84, 94, 76],
        }
    )

    analysis = StudentEDA(students)
    analysis.validate_data()
    correlation_matrix = analysis.print_summary()
    analysis.generate_plots(correlation_matrix)

    # Output: A missing-value summary, statistics and three EDA plots
    # are produced.


if __name__ == "__main__":
    main()
