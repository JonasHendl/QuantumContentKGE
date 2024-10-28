import nltk

nltk.download("wordnet")
from nltk.corpus import wordnet as wn
from pykeen import datasets
import json

# Get WN18RR dataset
wn18rr = datasets.get_dataset(dataset="WN18RR")

# Retrieve relations and entities
relations = wn18rr.relation_to_id.keys()
entities = wn18rr.entity_to_id.keys()

print(wn18rr.num_relations)
print(len(wn18rr.entity_to_id))

# Get descriptions for entities
counter_label = 0
counter_def = 0
counter_examples = 0

entity_json = {}
for entity in entities:
    # Entity IDs in WN18RR are numeric indices that correspond to WordNet synsets
    synset = wn.synset_from_pos_and_offset("n", entity)
    if synset is None:
        synset = wn.synset_from_pos_and_offset("v", entity)  # try verb

    if synset is None:
        synset = wn.synset_from_pos_and_offset("a", entity)  # try adjective

    if synset is None:
        synset = wn.synset_from_pos_and_offset("r", entity)  # try adverb

    if synset is not None:
        label = synset.name().split(".")[0]
        counter_label += 1
        definition = synset.definition()
        if definition not in ["", None, " ", []]:
            counter_def += 1
        examples = synset.examples()
        if len(examples) > 0:
            counter_examples += 1
        entity_json[entity] = {
            "label": label,
            "description": definition,
            "examples": examples,
        }

pykeen_id_entity_json = {wn18rr.entity_to_id[k]: v for k, v in entity_json.items()}



# save the entity_json to a file
pykeen_id_entity_json = json.dumps(pykeen_id_entity_json, indent=4)
with open("../look_up_files/wn18rr_entities.json", "w") as f:
    f.write(pykeen_id_entity_json)

print(f"Found labels for {counter_label} entities")
print("Should be:", wn18rr.num_entities)
print(f"Found definitions for {counter_def} entities")
print(f"Found examples for {counter_examples} entities")


# Get descriptions for relations
# these are not part of the dataset, so they cannot be found
# relations are not also "entites" part of wordnet, so they cannot be looked up

handcrafted_descriptions = {
    "_also_see": "'also see' connects words or concepts that are semantically related, suggesting additional ideas to consider.",
    "_derivationally_related_form": "'derivationally related form' links words that are derived from the same root, even if they belong to different parts of speech.",
    "_has_part": "'has part' indicates that one concept is a component or integral part of another concept.",
    "_hypernym": "'hypernym' defines a generalization relationship where one concept is a broader category encompassing another.",
    "_instance_hypernym": "'instance hypernym' links a specific instance or example to its general class or category.",
    "_member_meronym": "'member meronym' shows that one item is a member of a larger group or collection.",
    "_member_of_domain_region": "'member of domain region' associates words or concepts with a specific geographic region or locality.",
    "_member_of_domain_usage": "'member of domain usage' associates words or concepts with a particular field of usage or context.",
    "_similar_to": "'similar to' connects adjectives that share similar meanings.",
    "_synset_domain_topic_of": "'synset domain topic of' indicates that a concept is related to a particular topic or subject area.",
    "_verb_group": "'verb group' links verbs that are similar in meaning or usage.",
}

id_2_relation = {}
for label in handcrafted_descriptions.keys():
    id = wn18rr.relation_to_id[label]
    description = handcrafted_descriptions[label]
    id_2_relation[id] = {"label": label, "description": description}

# save the id_2_relation to a file
id_2_relation = json.dumps(id_2_relation, indent=4)
with open("../look_up_files/wn18rr_relations.json", "w") as f:
    f.write(id_2_relation)
