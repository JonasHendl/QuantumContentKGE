from typing import List, Mapping, Tuple

import pandas as pd
import torch
from pykeen.sampling import NegativeSampler

from src.utils import create_entity_lookup_table


class CustomNegativeSampling:
    def __init__(self, data: pd.DataFrame, negative_sampler: NegativeSampler):
        self.data = data
        self.negative_sampler = negative_sampler
        self.ent_id, self.id_ent = create_entity_lookup_table(
            data["head"].tolist() + data["tail"].tolist() + data["relation"].tolist()
        )

    def map_entities(self) -> Tuple[pd.Series, pd.Series, pd.Series]:
        id_head = self.data["head"].map(self.ent_id)
        id_relation = self.data["relation"].map(self.ent_id)
        id_tail = self.data["tail"].map(self.ent_id)
        return id_head, id_relation, id_tail

    def _corrupt_batch(
        self, id_head: pd.Series, id_relation: pd.Series, id_tail: pd.Series
    ) -> torch.Tensor:
        array = torch.LongTensor(
            [id_head.values, id_relation.values, id_tail.values]
        ).transpose(0, 1)
        negative_sampler = self.negative_sampler(mapped_triples=array, filtered=True)
        negative_samples = negative_sampler.corrupt_batch(array)
        return negative_samples

    def _replace_ids_with_entities(
        self, negative_samples: torch.Tensor
    ) -> pd.DataFrame:
        negative_samples = negative_samples.squeeze(1)
        negative_samples = negative_samples.transpose(0, 1)  # TODO: clean this up
        negative_samples = pd.DataFrame(negative_samples).transpose()
        negative_samples = negative_samples.replace(self.id_ent)
        negative_samples.columns = ["head", "relation", "tail"]
        return negative_samples.dropna()

    def sample(self):
        id_head, id_relation, id_tail = self.map_entities()
        negative_samples = self._corrupt_batch(id_head, id_relation, id_tail)
        negative_samples = self._replace_ids_with_entities(negative_samples)
        return negative_samples
