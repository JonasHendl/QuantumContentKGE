# imports
import os

import pandas as pd
from torch import Tensor
import numpy as np
from pykeen.sampling.bernoulli_negative_sampler import BernoulliNegativeSampler
from src.negative_sampling import CustomNegativeSampling
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from src.fb_15k_preprocessing import FB15kNLDCreation
from src.constants import entities, relations, embedded_relations, embedded_entities
from typing import Optional, Any

# logging
import logging
logging.basicConfig(level=logging.INFO)

class KnowledgeGraph(BaseModel):
    head: Any
    relation: Any
    tail: Any

class PreprocessingConfig(BaseModel):
    target_dim_digital: int
    embedding_model_type: str = "sentence_transformer"
    embedding_model_name: str = "paraphrase-MiniLM-L6-v2"
    dimensionality_reduction_model: str = "PCA"
    kg: str
    sample_size: Optional[int] = None


def execute_equivalent_preprocessing_steps(
    df: pd.DataFrame, fb_dir: str, config: PreprocessingConfig
) -> KnowledgeGraph:
    # specific for fb15k237
    if config.kg == "fb15k237":
        nld_df = FB15kNLDCreation(df, fb_dir).create_nld_version()
    else:
        raise ValueError(f"Knowledge graph {config.kg} not supported")

    embedder = Embedder(nld_df, config)
    return embedder.embed_with_head_relation_sum()


def save(data, file):
    file_name = file.rsplit(".", 1)[0] + ".npy"
    save_name = os.path.join("..\data\custom\\", file_name)
    np.save(save_name, data)


def concatenate_data(head, relation, tail, is_corrupted):
    sign = -1 if is_corrupted else 1
    return np.concatenate(
        [head, relation, tail, sign*np.ones((len(head), 1))],
        axis=1,  # TODO: refactor all to take also relations
    )

def preprocess_pipeline(dir_path: str, config: PreprocessingConfig) -> None:
    for file in os.listdir(dir_path):
        if file.endswith(".txt"):
            logging.info(f"Preprocessing {file}...")
            data_path = os.path.join(dir_path, file)
            data = pd.read_csv(data_path, sep="\t")
            data.columns = ["head", "relation", "tail"]
            if config.sample_size is not None:
                data = data.sample(n=config.sample_size, random_state=42)

            negative_sampler = CustomNegativeSampling(data, BernoulliNegativeSampler)
            negative_samples = negative_sampler.sample()

            true_kg = execute_equivalent_preprocessing_steps(
                data, dir_path, config
            )
            false_kg = execute_equivalent_preprocessing_steps(
                negative_samples, dir_path, config
            )

            # ndarray with head, tail, label; label=1 for true, -1 for corrupted
            true_kg_array = concatenate_data(true_kg.head, true_kg.relation, true_kg.tail, False)
            false_kg_array = concatenate_data(false_kg.head, false_kg.relation, false_kg.tail, True)

            data = np.concatenate([true_kg_array, false_kg_array])
            save(data, file)


class Embedder:
    """Embeds the nld features of the entities and relations in the dataset using a pre-trained sentence transformer model."""

    def __init__(self, data: pd.DataFrame, embedding_config: PreprocessingConfig):
        self.data = data.reset_index(drop=True)
        self.embedding_config = embedding_config
        self.embedding_model = SentenceTransformer(
            embedding_config.embedding_model_name
        )

    def embed(self, to_embed: entities | relations) -> Tensor:
        logging.info(f"Embedding the vectors...")
        return self.embedding_model.encode(
            to_embed, convert_to_tensor=True, show_progress_bar=True
        ).cpu()

    def reduce_embeddings(self, embeddings: Tensor) -> np.ndarray:
        if self.embedding_config.dimensionality_reduction_model == "PCA":
            model = PCA
        else:
            raise ValueError(
                "Only PCA is supported for dimensionality reduction at the moment."
            )
        reducer = model(n_components=self.embedding_config.target_dim_digital)
        return reducer.fit_transform(embeddings)

    def pipeline(self, to_embed: entities | relations) -> np.ndarray:
        embedding = self.embed(to_embed)
        return self.reduce_embeddings(embedding)

    def embed_kg(self) -> KnowledgeGraph:
        return KnowledgeGraph(
            head=self.pipeline(self.data["head"]),
            relation=self.pipeline(self.data["relation"]),
            tail=self.pipeline(self.data["tail"]),
        )

    def embed_with_head_relation_sum(
            self,
    ) -> KnowledgeGraph:
        embedded_kg = self.embed_kg()
        embedded_kg.head = embedded_kg.head + embedded_kg.relation
        return embedded_kg
