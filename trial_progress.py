import os
import argparse
import sqlite3
from pathlib import Path


def find_db_files(directory):
    """Recursively find all .db files in the given directory and its subdirectories."""
    db_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".db"):
                db_files.append(os.path.join(root, file))
    return db_files


def get_last_trial_number(db_path):
    """Get the number of the last trial in an Optuna database."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Query to get the maximum trial number
        cursor.execute("SELECT MAX(number) FROM trials")
        last_trial = cursor.fetchone()[0]

        cursor.close()
        conn.close()

        return last_trial if last_trial is not None else 0

    except sqlite3.Error as e:
        print(f"Error accessing database {db_path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Find Optuna databases and their last trial numbers"
    )
    parser.add_argument(
        "--directory",
        type=str,
        default="outputs/hpc",
        help="Directory to search for .db files",
    )
    args = parser.parse_args()

    # Ensure the directory exists
    if not os.path.isdir(args.directory):
        print(f"Error: Directory '{args.directory}' does not exist")
        return

    # Find all .db files
    db_files = find_db_files(args.directory)

    if not db_files:
        print("No .db files found")
        return

    # Process each database file
    print("\nOptuna Database Summary:")
    print("-" * 80)
    print(f"{'Database Path':<60} {'Last Trial Number':<20}")
    print("-" * 80)

    for db_path in sorted(db_files):
        last_trial = get_last_trial_number(db_path)
        if last_trial is not None:
            relative_path = os.path.relpath(db_path, args.directory)
            print(f"{relative_path:<60} {last_trial:<20}")


if __name__ == "__main__":
    main()
