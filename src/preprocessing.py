import logging
import os

import numpy as np
import json

from sklearn.decomposition import PCA
from umap import UMAP
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm

from pykeen.datasets import get_dataset

from src.utils import read_json, generate_output_path

logging.basicConfig(level=logging.INFO)

EMBEDDING_MODEL_LOOKUP = {
    "sentence_transformers": [
        "paraphrase-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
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


def get_ent_id_nld_map(dataset, mid_to_id, nld_key=("label", "description")):
    """Returns a mapping of entity to their natural language descriptions. For example: 001: '/award/award_category/category_of'"""
    ent_id_to_nld = {}
    missing_ents = []
    for ent in dataset.entity_to_id.keys():
        if ent not in mid_to_id.keys():
            missing_ents.append(ent)
            cleaned_nld = "Unknown entity"
        else:
            nld = [mid_to_id[ent].get(str(nld_field)) for nld_field in nld_key]
            cleaned_nld = [x for x in nld if x is not None]
            cleaned_nld = " ".join(cleaned_nld)
        id_key = dataset.entity_to_id[ent]
        ent_id_to_nld[id_key] = cleaned_nld
    print(f"Missing entities: {missing_ents}")
    return ent_id_to_nld


def get_rel_id_nld_map(dataset):
    """Returns a mapping of entity or relation IDs to their natural language descriptions.
    For example: 001: '/award/award_category/category_of'"""
    id_to_relation = {v: k for k, v in dataset.relation_to_id.items()}
    return id_to_relation


def get_rel_or_entity_id_nld_map(dataset, mid_to_nld, _is_relations: bool):
    if _is_relations:
        return get_rel_id_nld_map(dataset)
    else:
        return get_ent_id_nld_map(dataset, mid_to_nld)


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


def reduce_embeddings(dim_reducer, embeddings: list) -> np.ndarray:
    """Reduces dimensionality of the given embeddings."""
    logging.info("Reducing dimensionality of embeddings...")
    return dim_reducer.transform(embeddings).tolist()


class CreateFB15KLookupTable:

    def __init__(self, config):
        self.dim_red_model = None
        self.search_space_config = config
        self.mid_to_nld = read_json(config.mid_file)
        self.data_set = get_dataset(dataset=config.data_set_name)
        self.embedding_models = config.embedding_model_names
        self.dimensionality_reduction_models = config.dimensionality_reduction_models
        self.embedding_model_dicts = self._initialize_embedding_models()

    def _initialize_embedding_models(self):
        embedding_model_dicts = {}
        for model_name in self.embedding_models:
            model_type = MODEL_TYPE_LOOKUP.get(model_name, "sentence_transformer")
            if model_type == "sentence_transformer":
                embedding_model = SentenceTransformer(model_name)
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

    def embed(self, texts: list[str], model_name: str) -> np.ndarray:
        embedding_model = self.embedding_model_dicts[model_name]
        model_type = MODEL_TYPE_LOOKUP.get(model_name, "sentence_transformer")
        if model_type == "sentence_transformer":
            logging.info(f"Embedding with {model_name} (SentenceTransformer)...")
            return (
                embedding_model.encode(
                    texts, convert_to_tensor=True, show_progress_bar=True
                )
                .to("cpu")
                .numpy()
            )
        elif model_type == "huggingface":
            logging.info(
                f"Embedding with {model_name} (HuggingFace transformer model)..."
            )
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

    def embed_entities_or_relations(self, ids_to_nld: dict, model_name: str) -> dict:
        """Embeds entities or relations and returns their embeddings."""
        items = list(ids_to_nld.values())
        embedded_vectors = self.embed(items, model_name)
        return {id: embedded_vectors[idx] for idx, id in enumerate(ids_to_nld.keys())}

    def reduce_embeddings(self, embeddings: dict, model_name: str, _is_relation: bool):
        """Reduces dimensionality of embeddings using PCA and UMAP, and saves the results."""

        if _is_relation:
            train_unique_ids = get_unique_relations_ids(
                self.data_set.training.mapped_triples
            )
            unique_ids = get_unique_relations_ids(get_all_triples(self.data_set))
        else:
            train_unique_ids = get_unique_entities_ids(
                self.data_set.training.mapped_triples
            )
            unique_ids = get_unique_entities_ids(get_all_triples(self.data_set))

        training_embeddings = [embeddings[_id] for _id in train_unique_ids]
        embeddings = [embeddings[_id] for _id in unique_ids]

        for target_dim in tqdm(
            range(
                self.search_space_config.target_dim_digital_low,
                self.search_space_config.target_dim_digital_high + 1,
            )
        ):
            target_dim = 2**target_dim
            for method in self.dimensionality_reduction_models:

                output_path = generate_output_path(
                    self.search_space_config, model_name, method, target_dim
                )
                if os.path.exists(output_path):
                    logging.info(f"Skipping already existing file: {output_path}")
                    continue
                dim_reducer = fit_dim_reducer(
                    training_embeddings, target_dim, method=method
                )
                reduced_embeddings = reduce_embeddings(dim_reducer, embeddings)
                id_to_reduced_embed = {
                    int(unique_ids[idx]): reduced_embeddings[idx]
                    for idx in range(len(unique_ids))
                }
                self.save_reduced_embeddings(
                    output_path, id_to_reduced_embed, target_dim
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

    def process_entity_or_relation_embeddings(self, _is_relation: bool):
        dataset = self.data_set
        ids_to_nld = get_rel_or_entity_id_nld_map(
            dataset, self.mid_to_nld, _is_relations=_is_relation
        )
        for model_name in self.embedding_models:
            embeddings = self.embed_entities_or_relations(ids_to_nld, model_name)
            self.reduce_embeddings(embeddings, model_name, _is_relation)

    def run_all(self):
        self.process_entity_or_relation_embeddings(_is_relation=True)
        self.process_entity_or_relation_embeddings(_is_relation=False)
