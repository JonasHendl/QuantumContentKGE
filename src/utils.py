from typing import List, Mapping, Tuple


def create_entity_lookup_table(
    entities: List[str],
) -> Tuple[Mapping[str, int], Mapping[int, str]]:
    """This is for mapping between the fb15k237 entities (e.g. "music/performance_role" to integers.
    The integers are used for negative sampling with pykeen."""
    unique_entities = set(entities)
    ent_2_id_map = {entity: idx for idx, entity in enumerate(unique_entities)}
    id_2_ent_map = {idx: entity for entity, idx in ent_2_id_map.items()}
    return ent_2_id_map, id_2_ent_map
