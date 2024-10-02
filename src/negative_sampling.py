from typing import List, Mapping, Tuple
import numpy as np
import pandas as pd
import torch
from pykeen.sampling import NegativeSampler

from src.utils import create_entity_lookup_table

class CustomNegativeSampling:
    def __init__(self, data: pd.DataFrame, negative_sampler: NegativeSampler):
        self.negative_sampler = negative_sampler
        self.ent_id, self.id_ent = create_entity_lookup_table(
            data
        )

    def _corrupt_batch(
        self, array: np.ndarray
    ) -> torch.Tensor:
        array = torch.tensor(array, dtype=torch.long)
        negative_sampler = self.negative_sampler(mapped_triples=array, num_negs_per_pos=2, filtered=True)
        negative_samples = negative_sampler.corrupt_batch(array)
        negative_samples = np.squeeze(negative_samples.cpu().numpy())
        return negative_samples


    def sample(self, data):
        map_to_id = np.vectorize(lambda x: self.ent_id[x])
        map_to_ent = np.vectorize(lambda x: self.id_ent[x])

        id_array = map_to_id(data)
        negative_samples = self._corrupt_batch(id_array)
        negative_samples = map_to_ent(negative_samples)
        return negative_samples
