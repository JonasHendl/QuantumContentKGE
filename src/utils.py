import json
import os

def read_json(file_path):
    with open(file_path, "r") as j:
        return json.loads(j.read())

def generate_output_path(search_space, model_name, method, target_dim):
    dir = os.path.join(
        search_space.out_put_folder,
        search_space.custom_look_up_folder
    )
    os.makedirs(dir, exist_ok=True)
    path = os.path.join(
        dir,
        f"{model_name}_reduced_embeddings_{method}_{target_dim}d.json",
    )
    return path