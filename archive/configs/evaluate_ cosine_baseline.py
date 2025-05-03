# This file takes a directory with optuna study results in a db
# it loads the TrainingConfig and the best weights from the best trial
# and runs rank_eval_pipeline on the test set
# the results are saved in a pd.DataFrame and exported as a csv
# the results are also printed to the console


from pykeen.datasets import get_dataset


from src.hpo_objective import suggest_max_params, init_training_config

from src.quantum_simulation import QuantumSimulation
from src.rank_based_evaluator import rank_test_pipeline
from src.utils import load_search_space


def evaluate_cosine_baseline(config)  -> dict:
    model = QuantumSimulation(config)
    dataset = get_dataset(dataset=config.data_set_name)
    n_triples = 10
    n_evaluation_entities = None
    batch_size = 100000

    metrics = rank_test_pipeline(
        model,
        dataset,
        n_triples=n_triples,
        n_evaluation_entities=n_evaluation_entities,
        batch_size=batch_size,
    )
    return metrics

search_space = load_search_space("cosine_baseline.yaml")
params = suggest_max_params(search_space)
config = init_training_config(search_space, params)
config.base_line = "cosine_base_line"
results = evaluate_cosine_baseline(config)
print(results)
