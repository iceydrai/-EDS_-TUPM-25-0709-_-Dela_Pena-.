import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ChillerDataPipeline:
    """Production-grade pipeline to analyze Chiller/HVAC Plant Energy Consumption.

    Fulfills OOP, Modular Design, Robust Error Handling, and NumPy
    requirements.
    """

    def __init__(self, file_path: str, student_id_last_digit: int):
        self.file_path = file_path
        self.student_id_last_digit = student_id_last_digit
        self.raw_data = None
        self.cleaned_data = None
        self.metrics = {}

        # Safely verify/generate the required folders upon instantiation
        os.makedirs("data", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)

    def ingest_data(self) -> pd.DataFrame:
        """Module 1: Robust Data Ingestion."""
        print(f"[{'Ingesting Data':^20}] Target File: {self.file_path}")
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(
                    f"Dataset file '{self.file_path}' not found. Ensure it's inside the data/ folder as dataset_original.csv"
                )

            self.raw_data = pd.read_csv(self.file_path)
            print(
                f"[SUCCESS] Loaded {self.raw_data.shape[0]} rows and {self.raw_data.shape[1]} columns."
            )
            return self.raw_data

        except FileNotFoundError as fnf:
            print(f"[FATAL ERROR] Ingestion failed: {fnf}")
            return None
        except pd.errors.ParserError:
            print(
                "[FATAL ERROR] Ingestion failed: File is corrupted or not a valid CSV."
            )
            return None
        except Exception as e:
            print(f"[FATAL ERROR] Unexpected error during ingestion: {e}")
            return None

    def clean_and_filter_unique(self, cop_column: str) -> pd.DataFrame:
        """Module 2: Cleaning & Unique Filter Logic (Unique to your Student

        ID).
        """
        if self.raw_data is None:
            print("[WARN] Ingestion data missing. Aborting cleaning step.")
            return None

        print(f"[{'Cleaning Data':^20}] Applying Unique Filter Logic...")
        try:
            df = self.raw_data.copy()

            # 1. Handle missing/corrupted records: Ensure target column is strictly numeric
            df[cop_column] = pd.to_numeric(df[cop_column], errors="coerce")

            initial_len = len(df)
            df = df.dropna(subset=[cop_column])
            print(f" -> Dropped {initial_len - len(df)} missing/corrupted rows.")

            # 2. UNIQUE FILTER LOGIC (Mathematically unique based on Student ID tail digit)
            # Retain only indices matching your specific modulo configuration
            df = df[df.index % 10 == self.student_id_last_digit]
            print(
                f" -> Unique Filter Applied (Index % 10 == {self.student_id_last_digit}). Rows remaining: {len(df)}"
            )

            if len(df) == 0:
                raise ValueError(
                    "Unique filter resulted in zero rows. Check dataset length or change parameter configuration."
                )

            self.cleaned_data = df
            return self.cleaned_data

        except KeyError:
            print(
                f"[ERROR] Cleaning failed: Target column '{cop_column}' does not exist in this Kaggle schema."
            )
            return None
        except Exception as e:
            print(f"[ERROR] Cleaning failed: {e}")
            return None

    def analyze_cop_variance(self, cop_column: str) -> dict:
        """Module 3: Mathematical Analysis using core NumPy routines."""
        if self.cleaned_data is None:
            print("[WARN] Cleaned data missing. Aborting statistical analysis.")
            return {}

        print(f"[{'Analyzing Data':^20}] Computing NumPy statistics...")
        try:
            # Convert target Pandas Series directly to an isolated NumPy Array
            cop_array = self.cleaned_data[cop_column].to_numpy()

            if cop_array.size == 0:
                raise ValueError("NumPy array is empty. Cannot compute metrics.")

            # Mandatory NumPy Calculations
            self.metrics["mean"] = np.mean(cop_array)
            self.metrics["median"] = np.median(cop_array)
            self.metrics["std_dev"] = np.std(cop_array)
            self.metrics["variance"] = np.var(cop_array)

            # Numerical Transformation Requirement: Logarithmic Transformation
            # Handled safely using np.log1p to eliminate any mathematically invalid 0 issues
            self.metrics["transformed_cop"] = np.log1p(np.abs(cop_array))

            print("[SUCCESS] NumPy array operations complete.")
            return self.metrics

        except Exception as e:
            print(f"[ERROR] Mathematical analysis failed: {e}")
            return {}

    def generate_summary_report(self, topic_id: str):
        """Module 4: Summary Text Output Block."""
        if not self.metrics:
            print("[WARN] Summary execution halted. No metrics available.")
            return

        print("\n" + "=" * 55)
        print(f"{'MATHEMATICAL METRIC SUMMARY REPORT':^55}")
        print(f"{f'Topic ID: {topic_id}':^55}")
        print("=" * 55)
        print(f"Calculated Mean:             {self.metrics['mean']:.5f}")
        print(f"Calculated Median:           {self.metrics['median']:.5f}")
        print(f"Standard Deviation (\u03c3):      {self.metrics['std_dev']:.5f}")
        print(f"Variance (\u03c3\u00b2):             {self.metrics['variance']:.5f}")
        print("=" * 55 + "\n")

    def visualize_metrics(self, cop_column: str):
        """Module 5: Data Visualization & Automated Plot Generation Export."""
        if self.cleaned_data is None or not self.metrics:
            print("[WARN] Visualization halted. Insufficient data.")
            return

        print(f"[{'Visualizing Data':^20}] Rendering and exporting plots...")
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

            # Plot 1: Histogram distribution displaying statistical variance
            ax1.hist(
                self.cleaned_data[cop_column],
                bins=20,
                color="#1f77b4",
                edgecolor="black",
                alpha=0.75,
            )
            ax1.axvline(
                self.metrics["mean"],
                color="red",
                linestyle="dashed",
                linewidth=2,
                label=f"Mean: {self.metrics['mean']:.2f}",
            )
            ax1.axvline(
                self.metrics["median"],
                color="orange",
                linestyle="dotted",
                linewidth=2,
                label=f"Median: {self.metrics['median']:.2f}",
            )
            ax1.set_title(f"Unique {cop_column} Distribution Pattern")
            ax1.set_xlabel(cop_column)
            ax1.set_ylabel("Data Points Frequency")
            ax1.legend()
            ax1.grid(axis="y", alpha=0.3)

            # Plot 2: Boxplot mapping mathematical transformation
            ax2.boxplot(
                self.metrics["transformed_cop"],
                vert=False,
                patch_artist=True,
                boxprops=dict(facecolor="#ff7f0e", color="black"),
                medianprops=dict(color="black", linewidth=2),
            )
            ax2.set_title(f"Log Transformed Array Distribution [log1p]")
            ax2.set_xlabel("Transformed Data Range Scale")
            ax2.set_yticklabels(["HVAC System Load"])
            ax2.grid(axis="x", alpha=0.3)

            plt.tight_layout()

            # Automatically export to your outputs/ folder before displaying
            output_plot_path = "outputs/cop_distribution.png"
            plt.savefig(output_plot_path, dpi=300)
            print(f"[EXPORT] Static plot successfully saved to: {output_plot_path}")

            plt.show()

        except Exception as e:
            print(f"[ERROR] Visualization engine encountered a crash: {e}")


# ==========================================
# CENTRALIZED EXECUTION RUN ENGINE
# ==========================================
if __name__ == "__main__":
    # 1. SETUP PARAMETERS MAPPED TO YOUR REPO ARCHITECTURE
    TARGET_TOPIC_ID = "A-E-HVA-01"
    ORIGINAL_DATA_PATH = "data/dataset_original.csv"
    CLEANED_DATA_PATH = "data/dataset_cleaned.csv"

    # Columns targeted directly from the Kaggle schema
    TARGET_METRIC_COLUMN = "EnergyConsumption"

    # Replace with your actual student identification parameters
    MY_STUDENT_ID_LAST_DIGIT = 7

    # 2. INTIALIZE PIPELINE CLASS
    pipeline = ChillerDataPipeline(
        file_path=ORIGINAL_DATA_PATH,
        student_id_last_digit=MY_STUDENT_ID_LAST_DIGIT,
    )

    # 3. RUN MODULES SEQUENTIALLY
    raw_df = pipeline.ingest_data()

    if raw_df is not None:
        # Clean data & filter mathematically
        cleaned_df = pipeline.clean_and_filter_unique(
            cop_column=TARGET_METRIC_COLUMN
        )

        if cleaned_df is not None:
            # Save the clean dataset back into the data directory structure
            cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
            print(
                f"[EXPORT] Cleaned mathematically unique data saved to: {CLEANED_DATA_PATH}"
            )

        # Compute statistics via NumPy methods
        pipeline.analyze_cop_variance(cop_column=TARGET_METRIC_COLUMN)

        # Print command terminal analytics report
        pipeline.generate_summary_report(topic_id=TARGET_TOPIC_ID)

        # Plot charts and write file outputs to outputs/
        pipeline.visualize_metrics(cop_column=TARGET_METRIC_COLUMN)

        print("\n[PROCESS COMPLETE] All assignment output folders populated.")