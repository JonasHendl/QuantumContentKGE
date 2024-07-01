# imports
import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Type

import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

entities = relations = List[str]


class KnowledgeGraph(BaseModel):
    head: List[str]
    relation: List[str]
    tail: List[str]

    def sample_n(self, sample_size: int = 300):
        self.head = self.head[:sample_size]
        self.relation = self.relation[:sample_size]
        self.tail = self.tail[:sample_size]
        return self


@dataclass
class EmbeddingConfig:
    embedding_model: SentenceTransformer
    dimensionality_reduction_model: str
    target_dim_digital: int = 128


class Embedder:
    def __init__(self, data: KnowledgeGraph, embedding_config: EmbeddingConfig):
        self.data = data
        self.modelling_config = embedding_config

    def embed(self, to_embed: entities | relations) -> np.ndarray:
        return self.modelling_config.embedding_model.encode(
            to_embed, convert_to_tensor=True, show_progress_bar=True
        )

    def reduce_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        if self.modelling_config.dimensionality_reduction_model == "PCA":
            model = PCA
        else:
            raise ValueError(
                "Only PCA is supported for dimensionality reduction at the moment."
            )
        reducer = model(n_components=self.modelling_config.target_dim_digital)
        return reducer.fit_transform(embeddings)

    @staticmethod
    def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        return sklearn.preprocessing.normalize(embeddings)

    def pipeline(self, to_embed: entities | relations) -> np.ndarray:
        embedding = self.embed(to_embed)
        reduced_embedding = self.reduce_embeddings(embedding)
        return self.normalize_embeddings(reduced_embedding)

    def preprocess_kg(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.pipeline(self.data.head),
            self.pipeline(self.data.relation),
            self.pipeline(self.data.tail),
        )

    def preprocess_with_head_relation_sum(
        self,
    ) -> Tuple[np.ndarray, np.ndarray]:
        head_embeddings, relation_embeddings, tail_embeddings = (
            self.embed(self.data.tail),
            self.embed(self.data.relation),
            self.embed(self.data.head),
        )
        head_embeddings = head_embeddings + relation_embeddings
        head_embeddings, tail_embeddings = self.reduce_embeddings(
            head_embeddings
        ), self.reduce_embeddings(tail_embeddings)
        return (
            self.normalize_embeddings(head_embeddings),
            self.normalize_embeddings(tail_embeddings),
        )


class FB15k237NLDPreprocessor:
    """Maps the fb15k entities and relations to their nld description"""

    def __init__(self, data: pd.DataFrame, fb_dir: str):

        fb_json_entity_lookup_path = os.path.join(fb_dir, "entity2wikidata.json")
        self.entity_lookup_table = {}
        with open(fb_json_entity_lookup_path, "r") as j:
            self.entity_lookup_table = json.loads(j.read())
        self.data = data

    def entity_lookup(self, nld_key="label") -> Tuple[entities, entities]:
        """
        Look up and retrieve NLD values for entity IDs in the dataset.

        Parameters
        ----------
        data : pandas.DataFrame
            The DataFrame containing the entity IDs under the columns 'head_id' and 'tail_id'.
        entity_lookup_table : dict
            A dictionary mapping entity IDs to their respective NLD values.
        nld_key : str, optional
            The key used to extract the NLD value from the entity_lookup_table. Default is 'label'.

        Returns
        -------
        tuple of lists
            A tuple containing two lists: one for the NLD values of the head entities and one for the tail entities.

        """
        head_nld = []
        tail_nld = []
        missing_ids = []

        # Use .loc for potentially faster access if indexes are unique and sorted
        for idx, row in self.data.iterrows():
            head_id = row["head_id"]
            tail_id = row["tail_id"]

            # Try to append the value or None if the key is not found
            head_nld.append(self.entity_lookup_table.get(head_id, {}).get(str(nld_key)))
            tail_nld.append(self.entity_lookup_table.get(tail_id, {}).get(str(nld_key)))

            # Track missing IDs only if the value is None
            if head_nld[-1] is None:
                missing_ids.append(head_id)
            if tail_nld[-1] is None:
                missing_ids.append(tail_id)

        print("missing ids:", set(missing_ids))

        return head_nld, tail_nld

    def remove_slashes_from_relations(self) -> relations:
        """Removes slashes from relation names in the dataset."""
        cleaned_relation = []
        for idx, row in self.data.iterrows():
            cleaned_relation.append(row["relation"].replace("/", " "))
        return cleaned_relation

    def preprocess(self) -> Tuple[entities, relations, entities]:
        head_nld, tail_nld = self.entity_lookup()
        cleaned_relation = self.remove_slashes_from_relations()
        return head_nld, cleaned_relation, tail_nld
