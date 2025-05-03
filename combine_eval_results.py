import os
import argparse
import csv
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


import pandas as pd


def transform_results(df):
    """Transform the combined results into the desired format."""
    # Simplify study_name by removing the first three segments
    df['study_name'] = df['study_name'].map(lambda x: '_'.join(x.split('_')[3:]))

    # Determine label_type based on the suffix of study_name
    df["label_type"] = df["study_name"].apply(
        lambda x: "label_only" if x.endswith("label_only") else "label_desc"
    )

    # Extract base_model by removing the last three segments
    df["base_model"] = df["study_name"].apply(lambda x: "_".join(x.split("_")[:-3]))
    return df

    # Create pairs of quantum and neural baseline models
    model_pairs = []
    quantum_models = df[df["base_model"].str.startswith("quantum_")]["base_model"].unique()

    for q_model in quantum_models:
        neural_model = "neural_baseline_" + q_model[8:]
        model_pairs.append((q_model, neural_model))

    # Sort the dataframe by label_type and base_model
    df = df.sort_values(["label_type", "base_model"])

    # Define the metrics to be processed
    metrics = ["MR", "MRR", "Hits@1", "Hits@3", "Hits@10"]
    results = {}

    for metric in metrics:
        # Pivot the dataframe for the current metric
        pivot_df = pd.pivot_table(
            df,
            values=metric,
            index=["base_model", "label_type"],
            columns=["data_set"],
            aggfunc="first",
        ).reset_index()

        # Rename columns to have dataset first, then metric
        pivot_df = pivot_df.rename(
            columns={
                "fb15k237": f"fb15k237_{metric}",
                "wn18rr": f"wn18rr_{metric}"
            }
        )

        results[metric] = pivot_df

    # Merge all pivoted metrics into a single dataframe
    final_df = results["MR"]
    for metric in metrics[1:]:
        final_df = pd.merge(
            final_df,
            results[metric].drop(["base_model", "label_type"], axis=1),
            left_index=True,
            right_index=True,
        )

    # Define the desired order of rows based on model pairs and label types
    ordered_rows = []
    for label_type in ["label_only", "label_desc"]:
        for q_model, n_model in model_pairs:
            ordered_rows.extend([(q_model, label_type), (n_model, label_type)])

    # Create a sort key for ordering
    final_df["sort_key"] = list(zip(final_df["base_model"], final_df["label_type"]))

    # Filter and order the dataframe based on the defined order
    final_df = final_df[final_df["sort_key"].isin(ordered_rows)]
    final_df = final_df.set_index("sort_key").loc[ordered_rows].reset_index(drop=True)

    # Optionally, reorder the columns to group metrics by dataset
    dataset_metrics = ["fb15k237", "wn18rr"]
    ordered_columns = ["base_model", "label_type"]
    for dataset in dataset_metrics:
        for metric in metrics:
            col_name = f"{dataset}_{metric}"
            if col_name in final_df.columns:
                ordered_columns.append(col_name)
    final_df = final_df[ordered_columns]
    hits_columns = [col for col in final_df.columns if 'Hits@' in col]
    mrr_columns = [col for col in final_df.columns if 'MRR' in col]
    mr_columns = [col for col in final_df.columns if 'MR' in col and 'MRR' not in col]

    for col in hits_columns:
        final_df[col] =  (final_df[col].astype(float) * 100).apply(lambda x: f"{x:.2f}")

    for col in mrr_columns:
        final_df[col] = (final_df[col].astype(float)).apply(lambda x: f"{x:.4f}")

    for col in mr_columns:
        final_df[col] = final_df[col].astype(float).apply(lambda x: f"{x:.2f}")

    print(final_df)
    return final_df


def write_combined_csv(output_path, data):
    """Write the combined data to a new CSV file."""
    if not data:
        logging.error("No data to write")
        return False

    try:
        header = data[0][0]

        rows = [content for _, content in data]
        df = pd.DataFrame(rows, columns=header)

        transformed_df = transform_results(df)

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
        default="strongly_results",
        type=str,
        help="Directory to search for CSV files",
    )
    parser.add_argument(
        "--output",
        default="strongly_run_combined_evaluation_results.csv",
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
