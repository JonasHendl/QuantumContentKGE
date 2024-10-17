import logging
import os
import numpy as np
import json
from sklearn.decomposition import PCA
from umap import UMAP
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch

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


def embed(embedding_model: object, to_embed: list[str]) -> np.ndarray:
    logging.info("Embedding the vectors...")
    return embedding_model.encode(
        to_embed, convert_to_tensor=True, show_progress_bar=True
    ).cpu()


def get_unique_entities_ids(triples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the IDS of the unique entities and relations in the dataset."""
    heads = triples[:, 0]
    tails = triples[:, 2]
    return np.unique(np.concatenate([heads, tails])), np.unique(triples[:, 1])


def read_json(file_path):
    with open(file_path, "r") as j:
        return json.loads(j.read())


def get_all_triples(dataset):
    train_triples = dataset.training
    validation_triples = dataset.validation
    test_triples = dataset.testing
    return np.concatenate([train_triples, validation_triples, test_triples])


def get_id_nld_map(
    dataset, entity_id_to_nld, relations=False, nld_key=("label", "description")
):
    triples = get_all_triples(dataset)
    unique_entities, unique_relations = get_unique_entities_ids(triples)

    id_to_relation = {v: k for k, v in dataset.relation_to_id.items()}
    id_to_entity = {v: k for k, v in dataset.entity_to_id.items()}

    alpha_num_entities = [id_to_entity[ent] for ent in unique_entities]
    alpha_num_relations = [id_to_relation[rel] for rel in unique_relations]

    return (
        get_rel_id_nld_map(alpha_num_relations, id_to_relation, dataset)
        if relations
        else get_ent_id_nld_map(alpha_num_entities, entity_id_to_nld, dataset, nld_key)
    )


def get_ent_id_nld_map(alpha_num_entities, entity_id_to_nld, dataset, nld_key):
    ent_id_to_nld = {}
    for ent in alpha_num_entities:
        nld = [entity_id_to_nld[ent].get(str(nld_field)) for nld_field in nld_key]
        cleaned_nld = [x for x in nld if x is not None]
        id_key = dataset.entity_to_id[ent]
        ent_id_to_nld[id_key] = " ".join(cleaned_nld)
    return ent_id_to_nld, get_unique_entities_ids(dataset.training)[0]


def get_rel_id_nld_map(alpha_num_relations, id_to_relation, dataset):
    rel_id_to_nld = {rel: id_to_relation[rel] for rel in alpha_num_relations}
    return rel_id_to_nld, get_unique_entities_ids(dataset.training)[1]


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


def embed_items(embedding_model, items: list[str]) -> dict:
    """Embeds the items and returns a dictionary of embeddings."""
    logging.info("Embedding items...")
    embedded_vectors = embedding_model.encode(
        items, convert_to_tensor=True, show_progress_bar=True
    ).cpu()
    return {idx: embedded_vectors[idx] for idx in range(len(items))}


def reduce_embeddings(dim_reducer, embeddings: list) -> np.ndarray:
    """Reduces dimensionality of the given embeddings."""
    logging.info("Reducing dimensionality of embeddings...")
    return dim_reducer.transform(embeddings)


class CreateFB15KLookupTable:

    def __init__(self, data_set, config, embedding_models: list):
        self.dim_red_model = None
        self.embedding_config = config
        self.alpha_num_id_to_nld = read_json(
            self.embedding_config.kg_folder + "entity2wikidata.json"
        )
        self.data_set = data_set
        self.embedding_models = embedding_models
        self.embedding_model_dicts = self._initialize_embedding_models()

    def _initialize_embedding_models(self):
        embedding_model_dicts = {}
        for model_name in self.embedding_models:
            model_type = MODEL_TYPE_LOOKUP.get(model_name, "sentence_transformer")
            if model_type == "sentence_transformer":
                embedding_model_dicts[model_name] = SentenceTransformer(model_name)
            elif model_type == "huggingface":
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModel.from_pretrained(model_name)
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
                .cpu()
                .numpy()
            )
        elif model_type == "huggingface":
            logging.info(
                f"Embedding with {model_name} (HuggingFace transformer model)..."
            )
            tokenizer = embedding_model["tokenizer"]
            model = embedding_model["model"]
            inputs = tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True
            )
            with torch.no_grad():
                outputs = model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings.cpu().numpy()
        else:
            raise ValueError("Unsupported embedding model type.")

    def embed_entities_or_relations(self, ids_to_nld: dict, model_name: str) -> dict:
        """Embeds entities or relations and returns their embeddings."""
        items = list(ids_to_nld.values())
        embedded_vectors = self.embed(items, model_name)
        return {id: embedded_vectors[idx] for idx, id in enumerate(ids_to_nld.keys())}

    def reduce_entity_or_relation_embeddings(
        self, embeddings: dict, unique_ids: np.ndarray, model_name: str
    ):
        """Reduces dimensionality of embeddings using PCA and UMAP, and saves the results."""
        training_embeddings = [embeddings[id] for id in unique_ids]
        for target_dim in range(
            self.embedding_config.target_dim_digital_low,
            self.embedding_config.target_dim_digital_high + 1,
        ):
            for method in ["PCA", "UMAP"]:
                dim_reducer = fit_dim_reducer(
                    training_embeddings, target_dim, method=method
                )
                reduced_embeddings = reduce_embeddings(dim_reducer, training_embeddings)
                id_to_reduced_embed = {
                    unique_ids[idx]: reduced_embeddings[idx]
                    for idx in range(len(unique_ids))
                }
                self.save_reduced_embeddings(
                    id_to_reduced_embed, target_dim, method, model_name
                )

    def save_reduced_embeddings(
        self, id_to_reduced_embed, target_dim, method, model_name
    ):
        """Save reduced embeddings as JSON."""
        output_path = os.path.join(
            self.embedding_config.kg_folder,
            f"{model_name}_reduced_embeddings_{method}_{target_dim}d.json",
        )
        with open(output_path, "w") as outfile:
            json.dump(id_to_reduced_embed, outfile)
        logging.info(f"Saved reduced embeddings for {model_name} to {output_path}")

    def process_entity_or_relation_embeddings(self, mode: str):
        dataset = self.data_set
        ids_to_nld, unique_ids = get_id_nld_map(
            dataset, self.alpha_num_id_to_nld, relations=(mode == "relation")
        )
        for model_name in self.embedding_models:
            embeddings = self.embed_entities_or_relations(ids_to_nld, model_name)
            self.reduce_entity_or_relation_embeddings(
                embeddings, unique_ids, model_name
            )

    def run_all(self):
        self.process_entity_or_relation_embeddings("entity")
        self.process_entity_or_relation_embeddings("relation")
