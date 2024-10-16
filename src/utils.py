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
