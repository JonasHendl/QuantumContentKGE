from typing import List, Mapping, Tuple

import pandas as pd
import torch
from pykeen.sampling import NegativeSampler


class CustomNegativeSampling:
    def __init__(self, data: pd.DataFrame, negative_sampler: NegativeSampler):
        self.data = data
        self.negative_sampler = negative_sampler
        self.ent_id, self.id_ent = self.create_entity_lookup_table(
            data["head_id"].tolist()
            + data["tail_id"].tolist()
            + data["relation"].tolist()
        )

    @staticmethod
    def create_entity_lookup_table(
        entities: List[str],
    ) -> Tuple[Mapping[str, int], Mapping[int, str]]:
        """This is for mapping between the fb15k237 entities (e.g. "music/performance_role" to integers.
        The integers are used for negative sampling with pykeen."""
        unique_entities = set(entities)
        ent_2_id_map = {entity: idx for idx, entity in enumerate(unique_entities)}
        id_2_ent_map = {idx: entity for entity, idx in ent_2_id_map.items()}
        return ent_2_id_map, id_2_ent_map

    def map_entities(self) -> Tuple[pd.Series, pd.Series, pd.Series]:
        id_head = self.data["head_id"].map(self.ent_id)
        id_relation = self.data["relation"].map(self.ent_id)
        id_tail = self.data["tail_id"].map(self.ent_id)
        return id_head, id_relation, id_tail

    def _corrupt_batch(
        self, id_head: pd.Series, id_relation: pd.Series, id_tail: pd.Series
    ) -> torch.Tensor:
        array = torch.LongTensor([id_head, id_relation, id_tail]).transpose(0, 1)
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
        negative_samples.columns = ["head_id", "relation", "tail_id"]
        return negative_samples.dropna()

    def sample(self):
        id_head, id_relation, id_tail = self.map_entities()
        negative_samples = self._corrupt_batch(id_head, id_relation, id_tail)
        negative_samples = self._replace_ids_with_entities(negative_samples)
        return negative_samples
