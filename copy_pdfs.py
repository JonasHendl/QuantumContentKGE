import datetime
import os
import shutil


def copy_pdfs(source_dir, target_dir, date_threshold=datetime.datetime(2023, 11, 1)):
    """
    Copy all PDF files from source_dir and its subdirectories to target_dir
    if they were modified after date_threshold.

    Args:
    source_dir (str): The path to the directory to search for PDFs.
    target_dir (str): The path to the directory where PDFs will be copied.
    date_threshold (datetime): The threshold date for file modification.
    """
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                source_file = os.path.join(root, file)
                target_file = os.path.join(target_dir, file)

                # Get the last modification time of the file
                mod_time = datetime.datetime.fromtimestamp(
                    os.path.getmtime(source_file)
                )

                # Check if the file was modified after the threshold date
                if mod_time > date_threshold:
                    # Check if file already exists in target directory
                    if not os.path.exists(target_file):
                        shutil.copy2(source_file, target_file)
                    else:
                        print(f"File already exists: {target_file}")


# Example usage
source_directory = r"C:\Users\jonas\Zotero\storage"
target_directory = (
    r"C:\Users\jonas\OneDrive\Documents\02_Uni\6. Semester\00_Thesis\00_sources"
)
copy_pdfs(source_directory, target_directory)
