import os
import argparse
import csv
import pandas as pd
from pathlib import Path
import logging


def setup_logging():
    """Configure logging settings."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )


def find_csv_files(directory):
    """Recursively find all .csv files in the given directory and its subdirectories."""
    csv_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".csv"):
                csv_files.append(os.path.join(root, file))
    return csv_files


def process_csv_file(file_path):
    """Extract the content row from a CSV file."""
    try:
        with open(file_path, "r", newline="", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader)  # Skip the header row
            content = next(reader, None)  # Get the content row

            if content is None:
                logging.warning(f"No content row found in {file_path}")
                return None

            return header, content

    except Exception as e:
        logging.error(f"Error processing {file_path}: {e}")
        return None


def transform_results(df):
    """Transform the combined results into the desired format."""
    # Split into label_only and label_desc
    df["label_type"] = df["study_name"].apply(
        lambda x: "label_only" if x.endswith("label_only") else "label_desc"
    )

    # Extract base model name
    df["base_model"] = df["study_name"].apply(lambda x: "_".join(x.split("_")[:-3]))

    # Create pairs of quantum and neural baseline models
    model_pairs = []
    quantum_models = df[df["base_model"].str.startswith("quantum_")][
        "base_model"
    ].unique()

    for q_model in quantum_models:
        neural_model = "neural_baseline_" + q_model[8:]
        model_pairs.append((q_model, neural_model))

    # Sort by label_type first
    df = df.sort_values(["label_type", "base_model", "data_set"])

    # Create separate dataframes for each metric and reshape them
    metrics = ["MR", "MRR", "Hits@1", "Hits@3", "Hits@10"]
    results = {}

    for metric in metrics:
        pivot_df = pd.pivot_table(
            df,
            values=metric,
            index=["base_model", "label_type"],
            columns=["data_set"],
            aggfunc="first",
        ).reset_index()

        pivot_df = pivot_df.rename(
            columns={"fb15k237": f"{metric}_fb15k237", "wn18rr": f"{metric}_wn18rr"}
        )

        results[metric] = pivot_df

    # Merge all metrics
    final_df = results["MR"]
    for metric in metrics[1:]:
        final_df = pd.merge(
            final_df,
            results[metric].drop(["base_model", "label_type"], axis=1),
            left_index=True,
            right_index=True,
        )

    # Sort rows to alternate between quantum and neural baseline models
    ordered_rows = []
    for label_type in ["label_only", "label_desc"]:
        for q_model, n_model in model_pairs:
            ordered_rows.extend([(q_model, label_type), (n_model, label_type)])

    # Reindex the dataframe
    final_df["sort_key"] = list(zip(final_df["base_model"], final_df["label_type"]))
    final_df = final_df[final_df["sort_key"].isin(ordered_rows)]
    final_df = final_df.set_index("sort_key").loc[ordered_rows].reset_index(drop=True)

    return final_df


def write_combined_csv(output_path, data):
    """Write the combined data to a new CSV file."""
    if not data:
        logging.error("No data to write")
        return False

    try:
        # Use the header from the first file
        header = data[0][0]

        # Create DataFrame from combined data
        rows = [content for _, content in data]
        df = pd.DataFrame(rows, columns=header)

        # Transform the data
        transformed_df = transform_results(df)

        # Write the transformed data
        transformed_df.to_csv(output_path, index=False)
        return True

    except Exception as e:
        logging.error(f"Error writing output file: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Combine content rows from multiple CSV files"
    )
    parser.add_argument(
        "--directory",
        default="evaluation_results",
        type=str,
        help="Directory to search for CSV files",
    )
    parser.add_argument(
        "--output",
        default="combined_evaluation_results.csv",
        type=str,
        help="Output CSV file path",
    )
    args = parser.parse_args()

    setup_logging()

    # Ensure the directory exists
    if not os.path.isdir(args.directory):
        logging.error(f"Directory '{args.directory}' does not exist")
        return

    # Find all CSV files
    csv_files = find_csv_files(args.directory)

    if not csv_files:
        logging.error("No CSV files found")
        return

    logging.info(f"Found {len(csv_files)} CSV files")

    # Process each CSV file
    processed_data = []
    for file_path in csv_files:
        result = process_csv_file(file_path)
        if result is not None:
            processed_data.append(result)

    # Write combined and transformed output
    if processed_data:
        if write_combined_csv(args.output, processed_data):
            logging.info(
                f"Successfully combined and transformed {len(processed_data)} files into {args.output}"
            )
        else:
            logging.error("Failed to write output file")
    else:
        logging.error("No valid data found to combine")


if __name__ == "__main__":
    main()
