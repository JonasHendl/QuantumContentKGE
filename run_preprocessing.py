import argparse
import os

import torch

from src.preprocessing import CreateEmbeddingLookupTable
from src.utils import load_search_space

parser = argparse.ArgumentParser(
    description="Run preprocessing with a specified search space."
)
parser.add_argument(
    "search_space_path",
    type=str,
    help="Path to the search space YAML file.",
    default="./search_space.yaml",
    nargs="?",
)
args = parser.parse_args()

search_space_path = args.search_space_path

search_space = load_search_space(search_space_path)
study_name = f"{search_space.experiment_name}"

output_dir = os.path.join("outputs", study_name)
search_space.out_put_folder = output_dir
os.makedirs(output_dir, exist_ok=True)
CreateEmbeddingLookupTable(search_space).run()
torch.cuda.empty_cache()
