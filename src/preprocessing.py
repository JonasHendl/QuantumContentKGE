import hashlib
import json
import logging
import os
from typing import Dict, List, Tuple

import jax
import numpy as np
import torch
from pykeen.datasets import get_dataset
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from umap import UMAP

from src.utils import generate_output_path, read_json, determine_target_dim

logging.basicConfig(level=logging.INFO)

EMBEDDING_MODEL_LOOKUP = {
    "sentence_transformers": [
        "paraphrase-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "jinaai/jina-embeddings-v3",
    ],
    "huggingface": [
        "distilbert-base-uncased",
        "bert-base-uncased",
        "roberta-base",
        "xlm-roberta-base",
    ],
}


MODEL_TYPE_LOOKUP = {
    model_name: "sentence_transformer"
    for model_name in EMBEDDING_MODEL_LOOKUP["sentence_transformers"]
}
MODEL_TYPE_LOOKUP.update(
    {model_name: "huggingface" for model_name in EMBEDDING_MODEL_LOOKUP["huggingface"]}
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_unique_entities_ids(triples: np.ndarray) -> np.ndarray:
    """Returns the IDS of the unique entities in the dataset."""
    heads = triples[:, 0]
    tails = triples[:, 2]
    return np.unique(np.concatenate([heads, tails]))


def get_unique_relations_ids(triples: np.ndarray) -> np.ndarray:
    """Returns the IDS of the unique relations in the dataset."""
    return np.unique(triples[:, 1])


def get_all_triples(dataset):
    train_triples = dataset.training.mapped_triples
    validation_triples = dataset.validation.mapped_triples
    test_triples = dataset.testing.mapped_triples
    return np.concatenate([train_triples, validation_triples, test_triples])


def get_nlds(
    id_2_nld: Dict[str, Dict], nld_keys: Tuple[str] = ("label", "description")
) -> Dict[int, str]:
    aggregated_nlds = {}
    for id, nld in id_2_nld.items():
        nld_values = " ".join(
            str(nld.get(key)).replace("_", " ")
            for key in nld_keys
            if nld.get(key) is not None
        )

        if not nld_values:
            logging.warning(f"Missing NLD for {id}. Skipping...")
            nld_values = "Unknown"

        aggregated_nlds[int(id)] = nld_values

    return aggregated_nlds


def fit_dim_reducer(embeddings: np.ndarray | list, target_dim, method="PCA") -> object:
    """Fit dimensionality reduction model using PCA or UMAP."""
    if method == "PCA":
        model = PCA(n_components=target_dim)
    elif method == "UMAP":
        model = UMAP(n_components=target_dim)
    else:
        raise ValueError(
            "Unsupported dimensionality reduction method. Use 'PCA' or 'UMAP'."
        )
    return model.fit(embeddings)


def _initialize_embedding_models(embedding_models):
    embedding_model_dicts = {}
    for model_name in embedding_models:
        model_type = MODEL_TYPE_LOOKUP.get(model_name, "sentence_transformer")
        if model_type == "sentence_transformer":
            embedding_model = SentenceTransformer(model_name, trust_remote_code=True)
            embedding_model.to(device)
            embedding_model_dicts[model_name] = embedding_model
        elif model_type == "huggingface":
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.to(device)
            embedding_model_dicts[model_name] = {
                "model": model,
                "tokenizer": tokenizer,
            }
        else:
            raise ValueError(
                "Unsupported embedding model type. Use 'sentence_transformer' or 'huggingface'."
            )
    return embedding_model_dicts


def reduce_embeddings(dim_reducer, embeddings: list) -> np.ndarray:
    """Reduces dimensionality of the given embeddings."""
    logging.info("Reducing dimensionality of embeddings...")
    return dim_reducer.transform(embeddings).tolist()


def embed(texts: list[str], model_name: str, embedding_model: object) -> np.ndarray:
    model_type = MODEL_TYPE_LOOKUP.get(model_name, "sentence_transformer")
    if model_type == "sentence_transformer":
        logging.info(f"Embedding with {model_name} (SentenceTransformer)...")
        embeddings = embedding_model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=True,
            task="text-matching"
        ).to("cpu")

        if embeddings.dtype == torch.bfloat16:
            embeddings = embeddings.float()

        return embeddings.numpy()
    elif model_type == "huggingface":
        logging.info(f"Embedding with {model_name} (HuggingFace transformer model)...")
        tokenizer = embedding_model["tokenizer"]
        model = embedding_model["model"]
        batch_size = 16
        all_embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Batch Processing"):
            batch_texts = texts[i : i + batch_size]
            inputs = tokenizer(
                batch_texts, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {key: val.to(device) for key, val in inputs.items()}
            with torch.no_grad():
                try:
                    outputs = model(**inputs)
                except torch.cuda.OutOfMemoryError:
                    logging.warning("CUDA out of memory. Attempting to run on CPU.")
                    model.to("cpu")
                    inputs = {key: val.to("cpu") for key, val in inputs.items()}
                    outputs = model(**inputs)
                    model.to(device)
            embeddings = outputs.last_hidden_state.mean(dim=1).to("cpu")
            all_embeddings.append(embeddings)
        return torch.cat(all_embeddings, dim=0).numpy()
    else:
        raise ValueError("Unsupported embedding model type.")


def embed_entities_or_relations(
    ids_to_nld: dict, model_name: str, embedding_model: object
) -> dict[int, np.ndarray]:
    """Embeds entities or relations and returns their embeddings."""
    items = list(ids_to_nld.values())
    embedded_vectors = embed(items, model_name, embedding_model)
    return {id: embedded_vectors[idx] for idx, id in enumerate(ids_to_nld.keys())}


def embed_for_all_models(
    ids_to_nld: dict[int, str], embedding_model_dicts: dict
) -> dict[str, dict : [int, np.ndarray]]:
    model_embedding_dict = {}
    for model_name in embedding_model_dicts.keys():
        embeddings = embed_entities_or_relations(
            ids_to_nld, model_name, embedding_model_dicts[model_name]
        )
        model_embedding_dict[model_name] = embeddings
    return model_embedding_dict


class CreateEmbeddingLookupTable:

    def __init__(self, config):
        self.search_space_config = config
        self.data_set = get_dataset(dataset=config.data_set_name)
        self.id_2_relation = read_json(
            f"look_up_files/{config.data_set_name}_relations.json"
        )
        self.id_2_entity = read_json(
            f"look_up_files/{config.data_set_name}_entities.json"
        )
        self.dimensionality_reduction_models = config.dimensionality_reduction_models
        self.embedding_model_dicts = _initialize_embedding_models(
            config.embedding_model_names
        )

    def check_if_already_exists(self, output_path: str) -> bool:
        if os.path.exists(output_path):
            logging.warning(
                f"Embeddings already exist at {output_path}. Skipping generation."
            )
            return True
        return False

    def generate_embeddings(
        self,
        output_path: str,
        method: str,
        target_dim: int,
        _is_relation: bool,
        joint_embeddings: list[np.ndarray[np.ndarray]],
        embeddings_dict: dict[int, np.ndarray],
    ) -> None:

        dim_reducer = fit_dim_reducer(joint_embeddings, target_dim, method=method)
        embeddings = list(embeddings_dict.values())  # [a, b, c]
        unique_ids = list(embeddings_dict.keys())  # [0, 2, 3]

        reduced_embeddings = reduce_embeddings(
            dim_reducer, embeddings
        )  # TODO: test if order does not change
        # make reduced embeddings 32bit float
        reduced_embeddings = np.array(reduced_embeddings, dtype=jax.numpy.ones(1).dtype)
        id_to_reduced_embed = {
            id: reduced_embeddings[idx] for idx, id in enumerate(unique_ids)
        }
        self.save_reduced_embeddings(output_path, id_to_reduced_embed, target_dim)

    def reduce_embeddings(
        self,
        embeddings_dict: dict[int, np.ndarray],
        model_name: str,
        joint_embeddings: list[np.ndarray[np.ndarray]],
        _is_relation: bool,
    ):
        """Reduces dimensionality of embeddings using PCA and UMAP, and saves the results."""
        for number_qubits in tqdm(
            range(
                self.search_space_config.number_qubits_low,
                self.search_space_config.number_qubits_high + 1,
            )
        ):
            for method in self.dimensionality_reduction_models:
                target_dim = determine_target_dim(
                    self.search_space_config, number_qubits
                )
                output_path = generate_output_path(
                    self.search_space_config,
                    model_name,
                    method,
                    target_dim,
                    _is_relation,
                )
                if self.check_if_already_exists(output_path):
                    continue
                self.generate_embeddings(
                    output_path,
                    method,
                    target_dim,
                    _is_relation,
                    joint_embeddings,
                    embeddings_dict,
                )

    def save_reduced_embeddings(self, output_path, id_to_reduced_embed, model_name):
        """Save reduced embeddings as JSON."""

        with open(output_path, "w") as outfile:
            json.dump(
                id_to_reduced_embed,
                outfile,
                default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x,
            )
        logging.info(f"Saved reduced embeddings for {model_name} to {output_path}")

    def run(self):
        ent_ids_to_nld = get_nlds(
            self.id_2_entity, nld_keys=self.search_space_config.nld_keys
        )
        rel_ids_to_nld = get_nlds(
            self.id_2_relation, nld_keys=self.search_space_config.nld_keys
        )

        entity_embeddings = embed_for_all_models(
            ent_ids_to_nld, self.embedding_model_dicts
        )
        relation_embeddings = embed_for_all_models(
            rel_ids_to_nld, self.embedding_model_dicts
        )

        entity_train_unique_ids = get_unique_entities_ids(
            self.data_set.training.mapped_triples
        )
        relation_train_unique_ids = get_unique_relations_ids(
            self.data_set.training.mapped_triples
        )

        for model in self.embedding_model_dicts.keys():
            ent_training_embeddings = [
                entity_embeddings[model][_id] for _id in entity_train_unique_ids
            ]
            rel_training_embeddings = [
                relation_embeddings[model][_id] for _id in relation_train_unique_ids
            ]
            joint_embeddings = ent_training_embeddings + rel_training_embeddings
            self.reduce_embeddings(
                entity_embeddings[model], model, joint_embeddings, _is_relation=False
            )
            self.reduce_embeddings(
                relation_embeddings[model], model, joint_embeddings, _is_relation=True
            )


class CreateIDVectorLookupTable:
    def __init__(self, config):
        self.config = config
        self.data_set = get_dataset(dataset=config.data_set_name)
        self.id_2_relation = read_json(
            f"look_up_files/{config.data_set_name}_relations.json"
        )
        self.id_2_entity = read_json(
            f"look_up_files/{config.data_set_name}_entities.json"
        )

    def id_to_vector(
        self,
        id_number: int,
        dimensions: int = 512,
        min_val: float = -1.0,
        max_val: float = 1.0,
        dtype=jax.numpy.ones(1).dtype,
    ) -> np.ndarray:
        """Convert an integer ID to a unique high-dimensional vector using RNG."""
        id_bytes = str(id_number).encode("utf-8")
        hash_bytes = hashlib.sha512(id_bytes).digest()
        seed = int.from_bytes(hash_bytes, byteorder="big")

        # Use PCG64 RNG (good for any number of dimensions)
        rng = np.random.Generator(np.random.PCG64(seed))
        return rng.uniform(min_val, max_val, dimensions, dtype=dtype)

    def create_vectors_for_ids(self, ids: list, dimensions: int) -> Dict[int, list]:
        """Create vectors for a list of IDs."""
        return {id_: self.id_to_vector(id_, dimensions).tolist() for id_ in ids}

    def save_vectors(self, output_path: str, id_to_vector: Dict[int, list]):
        """Save vectors as JSON."""
        with open(output_path, "w") as outfile:
            json.dump(id_to_vector, outfile)
        logging.info(f"Saved vectors to {output_path}")

    def run(self):
        # Get all unique IDs
        entity_ids = list(self.id_2_entity.keys())
        relation_ids = list(self.id_2_relation.keys())

        # Convert string IDs to integers
        entity_ids = [int(id_) for id_ in entity_ids]
        relation_ids = [int(id_) for id_ in relation_ids]

        # Generate vectors for different dimensions
        for dim_power in range(
            self.config.number_qubits_low, self.config.number_qubits_high + 1
        ):
            dimensions = 2**dim_power
            logging.info(f"Generating {dimensions}-dimensional vectors...")

            # Create vectors for entities
            entity_vectors = self.create_vectors_for_ids(entity_ids, dimensions)
            output_path = generate_output_path(
                self.config,
                "id2vec",  # Using a single model name since we're not using different embedding models
                "direct",  # No reduction method needed
                dimensions,
                _is_relation=False,
            )
            self.save_vectors(output_path, entity_vectors)

            # Create vectors for relations
            relation_vectors = self.create_vectors_for_ids(relation_ids, dimensions)
            output_path = generate_output_path(
                self.config, "id2vec", "direct", dimensions, _is_relation=True
            )
            self.save_vectors(output_path, relation_vectors)
