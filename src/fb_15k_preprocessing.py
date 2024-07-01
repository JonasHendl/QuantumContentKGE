import os
from typing import Tuple
import logging
import numpy as np
import pandas as pd
from pykeen.sampling.bernoulli_negative_sampler import BernoulliNegativeSampler

import json

from src.negative_sampling import CustomNegativeSampling
from src.preprocessing import (
    Embedder,
    EmbeddingConfig,
    entities,
    relations,
    KnowledgeGraph,
)

"""Dataset specific preprocessing """


def execute_equivalent_preprocessing_steps(
    df: pd.DataFrame, fb_dir: str, config: EmbeddingConfig
) -> KnowledgeGraph:
    # specific for fb15k237
    fb_237_preprocessor = FB15k237NLDPreprocessor(df, fb_dir)
    nld_df = (
        fb_237_preprocessor.create_nld_version()
    )

    # general preprocessing
    fb_kg = KnowledgeGraph(
        head=list(nld_df["head_nld"]),
        relation=list(nld_df["relation_nld"]),
        tail=list(nld_df["tail_nld"]),
    )  # TODO: remove this dataclass and directly validate the pd.DataFrame
    embedder = Embedder(fb_kg, config)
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


def fb15k237_preprocess_pipeline(dir_path: str, config: EmbeddingConfig) -> None:
    for file in os.listdir(dir_path):
        if file.endswith(".txt"):
            logging.info(f"Preprocessing {file}...")
            data_path = os.path.join(dir_path, file)
            data = pd.read_csv(data_path, sep="\t")
            data.columns = ["head_id", "relation", "tail_id"]
            data = data

            negative_sampler = CustomNegativeSampling(data, BernoulliNegativeSampler)
            negative_samples = negative_sampler.sample()

            true_kg = execute_equivalent_preprocessing_steps(
                data, dir_path, config
            )
            corrupted_kg = execute_equivalent_preprocessing_steps(
                negative_samples, dir_path, config
            ) #TODO: refactor to use pd.DataFrame

            # ndarray with head, tail, label; label=1 for true, -1 for corrupted
            np_positive_data = concatenate_data(true_head, true_tail, true_tail, False)
            np_negative_data = concatenate_data(corrupted_head, corrupted_tail, corrupted_tail, True)

            data = np.concatenate([np_positive_data, np_negative_data])
            save(data, file)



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

    def create_nld_version(self) -> pd.DataFrame:
        head_nld, tail_nld = self.entity_lookup()
        cleaned_relation = self.remove_slashes_from_relations()
        return pd.DataFrame(
            data={
                "head_nld": head_nld,
                "relation_nld": cleaned_relation,
                "tail_nld": tail_nld,
            }
        ).dropna(axis=0, how="any")

