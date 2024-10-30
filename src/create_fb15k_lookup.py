import json

from pykeen.datasets import get_dataset

from src.utils import read_json


def get_ent_id_nld_map(dataset, mid_to_id):
    """Returns a mapping of th id of an entity to their natural language descriptions.
    123: {'label': 'entity_label', 'description': 'entity_description'}"""
    id_to_entity = {}
    for k, v in dataset.entity_to_id.items():
        if k in mid_to_id:
            content = mid_to_id[k]
        else:
            content = {"label": "Unknown", "description": "Unknown"}
        id_to_entity[v] = content
    return id_to_entity


def get_rel_id_nld_map(dataset):
    """Returns a mapping of entity or relation IDs to their natural language descriptions.
    For example: 001: ' award award_category category_of'"""
    id_to_relation = {
        v: {"label": k.replace("/", " ")} for k, v in dataset.relation_to_id.items()
    }
    return id_to_relation


def get_rel_or_entity_id_nld_map(dataset, mid_to_nld, _is_relations: bool):
    if _is_relations:
        return get_rel_id_nld_map(dataset)
    else:
        return get_ent_id_nld_map(dataset, mid_to_nld)


def process_entity_or_relation_embeddings(dataset, mid_to_nld, _is_relation: bool):
    ids_to_nld = get_rel_or_entity_id_nld_map(
        dataset, mid_to_nld, _is_relations=_is_relation
    )
    _json = json.dumps(ids_to_nld, indent=4)
    if _is_relation:
        output_path = "../look_up_files/fb15k237_relations.json"
    else:
        output_path = "../look_up_files/fb15k237_entities.json"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(_json)


mid_to_nld = read_json("../look_up_files/fb15k_alpha_num_2_description.json")
dataset = get_dataset(dataset="FB15k")
process_entity_or_relation_embeddings(dataset, mid_to_nld, _is_relation=False)
process_entity_or_relation_embeddings(dataset, mid_to_nld, _is_relation=True)
