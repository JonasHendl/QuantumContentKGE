# imports
import json
import os
from typing import List, Tuple
from torch import Tensor
import numpy as np
import sklearn
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

# logging
import logging

entities = relations = List[str]
embedded_entities = embedded_relations = List[float]


class KnowledgeGraph(BaseModel):
    head: entities | embedded_entities
    relation: relations | embedded_relations
    tail: entities | embedded_entities

    def sample_n(self, sample_size: int = 300):
        self.head = self.head[:sample_size]
        self.relation = self.relation[:sample_size]
        self.tail = self.tail[:sample_size]
        return self


class EmbeddingConfig(BaseModel):
    target_dim_digital: int
    embedding_model_type: str = "sentence_transformer"
    embedding_model_name: str = "paraphrase-MiniLM-L6-v2"
    dimensionality_reduction_model: str = "PCA"


class Embedder:
    """Embeds the nld features of the entities and relations in the dataset using a pre-trained sentence transformer model."""

    def __init__(self, data: KnowledgeGraph, embedding_config: EmbeddingConfig):
        self.data = data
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
            head=self.pipeline(self.data.head),
            relation=self.pipeline(self.data.relation),
            tail=self.pipeline(self.data.tail),
        )

    def embed_with_head_relation_sum(
        self,
    ) -> KnowledgeGraph:
        embedded_kg = self.embed_kg()
        embedded_kg.head = embedded_kg.head + embedded_kg.relation
        return embedded_kg
