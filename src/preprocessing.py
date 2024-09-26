# imports
# logging
import logging
import os

import numpy as np
import pandas as pd
from pykeen.sampling.bernoulli_negative_sampler import BernoulliNegativeSampler
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from torch import Tensor

from src.constants import embedded_entities, embedded_relations, entities, relations
from src.dataclasses import KnowledgeGraph, PreprocessingConfig
from src.fb_15k_preprocessing import FB15kNLDCreation
from src.negative_sampling import CustomNegativeSampling

logging.basicConfig(level=logging.INFO)

# alternative

# everything
# load
# transform to nld
# save train.txt validation.txt test.txt


# load train
# embed unique entities and relations
# fit dimension reduction  model
# embed validation and test set entities and relations
# reduce dimensionality of all unique entities and relations

# generate negative samples
# lookup ids -> reduced embeddings
# save train.npy validation.npy test.npy


def create_negative_samples(data, config) -> np.ndarray:
    negative_sampler = CustomNegativeSampling(data, BernoulliNegativeSampler)
    negative_samples = negative_sampler.sample()

    true_kg = execute_equivalent_preprocessing_steps(data, config.kg_folder, config)
    false_kg = execute_equivalent_preprocessing_steps(
        negative_samples, config.kg_folder, config
    )

    # ndarray with head, tail, label; label=1 for true, -1 for corrupted
    true_kg_array = concatenate_data(
        true_kg.head, true_kg.relation, true_kg.tail, False
    )
    false_kg_array = concatenate_data(
        false_kg.head, false_kg.relation, false_kg.tail, True
    )

    return np.concatenate([true_kg_array, false_kg_array])


def execute_equivalent_preprocessing_steps(
    df: pd.DataFrame, fb_dir: str, config
) -> KnowledgeGraph:
    embedder = Embedder(df, config)
    return embedder.embed_kg()


def save(data, file, config, optional_specifier=""):
    save_folder = create_dir_path(config, config.target_dim_digital)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    save_name = os.path.join(
        save_folder, optional_specifier + file.rsplit(".", 1)[0] + ".npy"
    )
    logging.info(f"Saving {save_name}...")
    np.save(save_name, data)


def concatenate_data(head, relation, tail, is_corrupted):
    sign = -1 if is_corrupted else 1
    return np.concatenate(
        [head, relation, tail, sign * np.ones((len(head), 1))],
        axis=1,
    )


def create_nld_version(
    data: pd.DataFrame, config: PreprocessingConfig, fb_dir: str
) -> pd.DataFrame:
    # specific for fb15k237
    if config.kg == "fb15k237":
        return FB15kNLDCreation(data, fb_dir).create_nld_version()
    else:
        raise ValueError(f"Knowledge graph {config.kg} not supported")


def create_nld_data(config) -> dict[str, pd.DataFrame]:
    data = {}
    for file in os.listdir(config.kg_folder):
        if file.endswith(".txt"):
            logging.info(f"Preprocessing {file}...")
            data_path = os.path.join(config.kg_folder, file)
            data = pd.read_csv(data_path, sep="\t")
            data.columns = ["head", "relation", "tail"]
            if config.sample_size is not None and config.sample_size < data.shape[0]:
                data = data.sample(n=config.sample_size, random_state=42)
            nld_df = create_nld_version(data, config, config.kg_folder)
            data[file.rsplit(".", 1)[0]] = nld_df
    return data


def preprocess_pipeline(config) -> None:
    nld_data = create_nld_data(config)

    embedder = Embedder(config)
    unique_train_nlds = pd.unique(nld_data["train"].values.ravel())
    unique_train_embeddings = embedder.embed(unique_train_nlds)
    fitted_dim_reducer = embedder.fit_dim_reducer(unique_train_embeddings)

    unique_validation_nlds = pd.unique(nld_data["validation"].values.ravel())
    unique_test_nlds = pd.unique(nld_data["test"].values.ravel())

    unique_nlds = pd.unique(
        pd.concat([unique_train_nlds, unique_validation_nlds, unique_test_nlds])
    )
    embedded_nlds = embedder.embed(unique_nlds)
    reduced_embeddings = fitted_dim_reducer.transform(embedded_nlds)
    lookup_table = {id: reduced_embeddings[idx] for idx, id in enumerate(unique_nlds)}

    # apply lookup table to all data
    for key in nld_data.keys():
        data = nld_data[key]
        data = data.applymap(lambda x: lookup_table.get(x))
        data = create_negative_samples(data, config)
        save(data, key, config)


class Embedder:
    """Embeds the nld features of the entities and relations in the dataset using a pre-trained sentence transformer model."""

    def __init__(self, embedding_config: PreprocessingConfig):
        self.embedded_data = {}
        self.reduced_data = {}
        self.fitted_reduction_model = None
        self.embedding_config = embedding_config
        self.embedding_model = SentenceTransformer(
            embedding_config.embedding_model_name
        )

    def embed(self, to_embed: entities | relations) -> object:
        logging.info(f"Embedding the vectors...")
        return self.embedding_model.encode(
            to_embed, convert_to_tensor=True, show_progress_bar=True
        ).cpu()

    def fit_dim_reducer(self, embeddings: np.ndarray) -> np.ndarray:
        if self.embedding_config.dimensionality_reduction_model == "PCA":
            model = PCA
        else:
            raise ValueError(
                "Only PCA is supported for dimensionality reduction at the moment."
            )
        return model(n_components=self.embedding_config.target_dim_digital)

    def embed_kg(self) -> KnowledgeGraph:
        for key in self.data.keys():
            self.embedded_data[key] = self.embed(self.data[key])

        fitted_dim_reducer = self.fit_dim_reducer(
            np.concatenate(
                [
                    self.embedded_data["head"],
                    self.embedded_data["relation"],
                    self.embedded_data["tail"],
                ]
            )
        )
        for key in self.data.keys():
            self.reduced_data[key] = fitted_dim_reducer.transform(
                self.embedded_data[key]
            )

        return KnowledgeGraph(
            head=self.embedded_data["head"],
            relation=self.embedded_data["relation"],
            tail=self.embedded_data["tail"],
        )


def create_dir_path(config, dimension):
    return os.path.join(
        config.data_folder, f"dim_{str(dimension)}_samples_{config.sample_size}"
    )


def create_datasets(search_space):
    for dimension in range(
        search_space.target_dim_digital_low, search_space.target_dim_digital_high + 1
    ):
        dir_path = create_dir_path(search_space, 2**dimension)
        check_if_exists = os.path.join(dir_path, "train.npy")
        if os.path.exists(check_if_exists):
            logging.info(f"Dataset for this setup {dir_path} already exists.")
            continue
        logging.info(f"Preprocessing for target dimension: {2**dimension}")
        prepro_config = PreprocessingConfig(
            target_dim_digital=2**dimension,
            embedding_model_type="sentence_transformer",
            embedding_model_name="paraphrase-MiniLM-L6-v2",
            dimensionality_reduction_model="PCA",
            kg=search_space.kg,
            kg_folder=search_space.kg_folder,
            data_folder=search_space.data_folder,
            sample_size=search_space.sample_size,
        )
        preprocess_pipeline(prepro_config)


def entity_lookup(data, entity_lookup_table) -> tuple[entities, entities, entities]:
    """
    Look up and retrieve embeddings for entity NLD values in the dataset.

    Parameters
    ----------
    data : pandas.DataFrame
        The DataFrame containing the entity IDs under the columns 'head_id' and 'tail_id'.
    entity_lookup_table : dict
        A dictionary mapping entity IDs to their respective NLD values.

    Returns
    -------
    tuple of lists
        A tuple containing two lists: one for the NLD values of the head entities and one for the tail entities.

    """
    head_nld = []
    relation_nld = []
    tail_nld = []

    # Use .loc for potentially faster access if indexes are unique and sorted
    for idx, row in data.iterrows():
        head_id = row["head"]
        relation_id = row["relation"]
        tail_id = row["tail"]

        # Try to append the value or None if the key is not found
        head_nld.append(entity_lookup_table.get(head_id))
        relation_nld.append(entity_lookup_table.get(relation_id))
        tail_nld.append(entity_lookup_table.get(tail_id))

    return head_nld, relation_nld, tail_nld
