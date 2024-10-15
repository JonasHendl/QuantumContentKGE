import json
import os
from typing import Tuple

import pandas as pd

from src.constants import entities, relations

"""Dataset specific preprocessing """


def entity_lookup(
    data, entity_lookup_table, nld_key=("label", "description")
) -> Tuple[entities, entities]:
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
    for idx, row in data.iterrows():
        head_id = row["head"]
        tail_id = row["tail"]

        # Try to append the value or None if the key is not found
        combined_head_nld = []
        combined_tail_nld = []
        for nld_field in nld_key:
            combined_head_nld.append(
                entity_lookup_table.get(head_id, {}).get(str(nld_field))
            )
            combined_tail_nld.append(
                entity_lookup_table.get(tail_id, {}).get(str(nld_field))
            )

            # Track missing IDs only if the value is None
            if None in combined_head_nld:
                missing_ids.append(head_id)
            if None in combined_tail_nld:
                missing_ids.append(tail_id)

        # remove None values
        cleaned_head_nld = [x for x in combined_head_nld if x is not None]
        cleaned_tail_nld = [x for x in combined_tail_nld if x is not None]

        head_nld.append(" ".join(cleaned_head_nld))
        tail_nld.append(" ".join(cleaned_tail_nld))

    # print("missing ids:", set(missing_ids))

    return head_nld, tail_nld


class FB15kNLDCreation:
    """Maps the fb15k entities and relations to their nld description"""

    def __init__(self, data: pd.DataFrame, fb_dir: str):

        fb_json_entity_lookup_path = os.path.join(fb_dir, "entity2wikidata.json")
        self.entity_lookup_table = {}
        with open(fb_json_entity_lookup_path, "r") as j:
            self.entity_lookup_table = json.loads(j.read())
        self.data = data

    def remove_slashes_from_relations(self) -> relations:
        """Removes slashes from relation names in the dataset."""
        cleaned_relation = []
        for idx, row in self.data.iterrows():
            cleaned_relation.append(row["relation"].replace("/", " "))
        return cleaned_relation

    def create_nld_version(self) -> pd.DataFrame:
        head_nld, tail_nld = entity_lookup(self.data, self.entity_lookup_table)
        cleaned_relation = self.remove_slashes_from_relations()
        return pd.DataFrame(
            data={
                "head": head_nld,
                "relation": cleaned_relation,
                "tail": tail_nld,
            }
        ).dropna(axis=0, how="any")
