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

from src.constants import (embedded_entities, embedded_relations, entities,
                           relations)
from src.dataclasses import KnowledgeGraph, PreprocessingConfig
from src.fb_15k_preprocessing import FB15kNLDCreation
from src.negative_sampling import CustomNegativeSampling

logging.basicConfig(level=logging.INFO)


def save(data, file, config, optional_specifier=""):
    save_folder = create_dir_path(config, config.target_dim_digital)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    save_name = os.path.join(
        save_folder, optional_specifier + file.rsplit(".", 1)[0] + ".npy"
    )
    logging.info(f"Saving {save_name}...")
    np.save(save_name, data)


def get_class_label(data, is_corrupted):
    sign = -1 if is_corrupted else 1
    return sign * np.ones((data.shape[0], 1))


def create_nld_version(
    data: pd.DataFrame, config: PreprocessingConfig, fb_dir: str
) -> pd.DataFrame:
    # specific for fb15k237
    if config.kg == "fb15k237":
        return FB15kNLDCreation(data, fb_dir).create_nld_version()
    else:
        raise ValueError(f"Knowledge graph {config.kg} not supported")


def create_nld_data(config) -> dict[str, pd.DataFrame]:
    datasets = {}
    for file in os.listdir(config.kg_folder):
        if file.endswith(".txt"):
            logging.info(f"Preprocessing {file}...")
            data_path = os.path.join(config.kg_folder, file)
            data = pd.read_csv(data_path, sep="\t")
            data.columns = ["head", "relation", "tail"]
            if config.sample_size is not None and config.sample_size < data.shape[0]:
                data = data.sample(n=config.sample_size, random_state=42)
            nld_df = create_nld_version(data, config, config.kg_folder)
            datasets[file.rsplit(".", 1)[0]] = nld_df
    return datasets


def preprocess_pipeline(config) -> None:
    nld_data = create_nld_data(config)

    embedder = Embedder(config)
    unique_train_nlds = pd.unique(nld_data["train"].values.ravel())
    unique_train_embeddings = embedder.embed(unique_train_nlds)
    fitted_dim_reducer = embedder.fit_dim_reducer(unique_train_embeddings)

    unique_validation_nlds = pd.unique(nld_data["valid"].values.ravel())
    unique_test_nlds = pd.unique(nld_data["test"].values.ravel())

    unique_nlds = pd.unique(
        np.concatenate([unique_train_nlds, unique_validation_nlds, unique_test_nlds])
    )
    embedded_nlds = embedder.embed(unique_nlds)
    reduced_embeddings = fitted_dim_reducer.transform(embedded_nlds)
    lookup_table = {id: reduced_embeddings[idx] for idx, id in enumerate(unique_nlds)}

    for key in nld_data.keys():
        data = nld_data[key]
        data = np.array(data)
        data, labels = create_negative_samples(data, config.neg_per_pos_sample)
        data = pd.DataFrame(data).map(lambda x: lookup_table.get(x))  # applymap
        data["label"] = labels
        save(data, key, config)


def create_negative_samples(positive_samples, neg_per_pos_samples=2) -> np.ndarray:
    negative_sampler = CustomNegativeSampling(
        positive_samples, BernoulliNegativeSampler
    )
    negative_samples = negative_sampler.sample(positive_samples, neg_per_pos_samples)
    if negative_samples.ndim == 3:
        negative_samples = negative_samples.reshape(-1, negative_samples.shape[-1])

    pos_labels = get_class_label(positive_samples, False)
    neg_labels = get_class_label(negative_samples, True)
    labels = np.vstack((pos_labels, neg_labels))
    return np.concatenate([positive_samples, negative_samples]), labels


class Embedder:
    """Embeds the nld features of the entities and relations in the dataset
    using a pre-trained sentence transformer model."""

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
        return model(n_components=self.embedding_config.target_dim_digital).fit(
            embeddings
        )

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
            embedding_model_name="all-mpnet-base-v2",  # " "all-mpnet-base-v2"	dim: 768 paraphrase-MiniLM-L6-v2" dim: 384 for 5 times the speed but little less performance,
            dimensionality_reduction_model="PCA",
            kg=search_space.kg,
            kg_folder=search_space.kg_folder,
            data_folder=search_space.data_folder,
            sample_size=search_space.sample_size,
            neg_per_pos_sample=search_space.neg_per_pos_sample,
        )
        preprocess_pipeline(prepro_config)
