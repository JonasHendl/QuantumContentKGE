


'''
from typing import List, Mapping, Tuple
import numpy as np


def create_entity_lookup_table(
    entities: np.ndarray,
) -> Tuple[Mapping[str, int], Mapping[int, str]]:
    """This is for mapping between the fb15k237 entities (e.g. "music/performance_role" to integers.
    The integers are used for negative sampling with pykeen."""
    unique_entities = np.unique(entities)
    ent_2_id_map = {
        str(unique_entities[idx]): idx for idx in range(unique_entities.shape[0])
    }
    id_2_ent_map = {idx: entity for entity, idx in ent_2_id_map.items()}
    return ent_2_id_map, id_2_ent_map

from typing import List, Mapping, Tuple

import numpy as np
import pandas as pd
import torch
from pykeen.sampling import NegativeSampler

from src.utils import create_entity_lookup_table
class CustomNegativeSampling:
    def __init__(self, data: pd.DataFrame, negative_sampler: NegativeSampler):
        self.negative_sampler = negative_sampler
        self.ent_id, self.id_ent = create_entity_lookup_table(data)'''

'''    def _corrupt_batch(
        self, array: np.ndarray, neg_per_pos_sample: int
    ) -> torch.Tensor:
        array = torch.tensor(array, dtype=torch.long)
        negative_sampler = self.negative_sampler(
            mapped_triples=array, num_negs_per_pos=neg_per_pos_sample, filtered=True
        )
        negative_samples = negative_sampler.corrupt_batch(array)
        negative_samples = np.squeeze(negative_samples.cpu().numpy())
        return negative_samples

    def sample(self, data, neg_per_pos_sample):
        map_to_id = np.vectorize(lambda x: self.ent_id[x])
        map_to_ent = np.vectorize(lambda x: self.id_ent[x])

        id_array = map_to_id(data)
        negative_samples = self._corrupt_batch(id_array, neg_per_pos_sample)
        negative_samples = map_to_ent(negative_samples)
        return negative_samples'''
