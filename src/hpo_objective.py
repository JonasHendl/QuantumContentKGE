from src.dataclasses import TrainingConfig
from src.quantum_training import dry_run_trial, run_trial
from src.utils import generate_output_path, determine_target_dim, get_discrete_neg_pos_values



def generate_look_up_file_path(search_space, params) -> dict[str, str]:
    return {
        "entity": generate_output_path(
            search_space,
            params["embedding_model_name"],
            params["dimensionality_reduction_model"],
            determine_target_dim(search_space, params["number_qubits"]),
            _is_relation=False,

        ),
        "relation": generate_output_path(
            search_space,
            params["embedding_model_name"],
            params["dimensionality_reduction_model"],
            determine_target_dim(search_space, params["number_qubits"]),
            _is_relation=True,
        ),
    }


def init_training_config(search_space, params) -> TrainingConfig:
    look_up_file = generate_look_up_file_path(search_space, params)
    return TrainingConfig(
        model=search_space.model,
        circuit_type=search_space.circuit_type,
        layer_type=search_space.layer_type,
        aggregation_fn=search_space.aggregation_fn,
        init_weights_equally=params["init_weights_equally"],
        init_strategy=params["init_strategy"],
        init_distribution=params["init_distribution"],
        percentage_subject_predicate=params["percentage_subject_predicate"],
        strongly_entangling_layers=params["strongly_entangling_layers"],
        dropout=params["dropout"],
        number_qubits=params["number_qubits"],
        weights_path=search_space.weights_path,
        epochs=search_space.epochs,
        batch_size=params["batch_size"],
        learning_rate=params["learning_rate"],
        loss_fn=params["loss_fn"],
        neg_per_pos_sample=params["neg_per_pos_sample"],
        negative_sampler=params["negative_sampler"],
        look_up_file=look_up_file,
        embedding_model_name=params["embedding_model_name"],
        dimensionality_reduction_model=params["dimensionality_reduction_model"],
        data_set_name=search_space.data_set_name,
        base_line=search_space.base_line,
        n_eval_entities=search_space.n_eval_entities,
    )


def suggest_training_hyperparameters(trial, search_space) -> dict:
    return {
        "batch_size": 2
        ** trial.suggest_int(
            "batch_size", search_space.batch_size_low, search_space.batch_size_high
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            search_space.learning_rate_low,
            search_space.learning_rate_high,
            log=True,
        ),
        "dropout": 1/100 * trial.suggest_int(
            "dropout", search_space.dropout_low, search_space.dropout_high
        ),
        "neg_per_pos_sample": get_discrete_neg_pos_values(trial.suggest_int(
            "neg_per_pos_sample",
            search_space.neg_per_pos_sample_low,
            search_space.neg_per_pos_sample_high,

        )),
        "loss_fn": trial.suggest_categorical("loss_fn", search_space.loss_fn),
    }


def suggest_quantum_model_hyperparameters(trial, search_space) -> dict:
    return {
        "init_weights_equally": trial.suggest_categorical(
            "init_weights_equally", search_space.init_weights_equally
        ),
        "init_strategy": trial.suggest_categorical(
            "init_strategy", search_space.init_strategy
        ),
        "init_distribution": trial.suggest_categorical(
            "init_distribution", search_space.init_distribution
        ),
        "strongly_entangling_layers": trial.suggest_int(
            "strongly_entangling_layers",
            search_space.strongly_entangling_layers_low,
            search_space.strongly_entangling_layers_high,
        ),
    }


def suggest_optional_hyperparameters(trial, search_space):
    params = {}
    if search_space.number_qubits_low == search_space.number_qubits_high:
        params["number_qubits"] = search_space.number_qubits_low
    else:
        params["number_qubits"] = trial.suggest_int(
            "number_qubits",
            search_space.number_qubits_low,
            search_space.number_qubits_high,
        )
    if len(search_space.embedding_model_names) == 1:
        params["embedding_model_name"] = search_space.embedding_model_names[0]
    else:
        params["embedding_model_name"] = trial.suggest_categorical(
            "embedding_model_name", search_space.embedding_model_names
        )
    if len(search_space.dimensionality_reduction_models) == 1:
        params["dimensionality_reduction_model"] = (
            search_space.dimensionality_reduction_models[0]
        )
    else:
        params["dimensionality_reduction_model"] = trial.suggest_categorical(
            "dimensionality_reduction_model",
            search_space.dimensionality_reduction_models,
        )
    if len(search_space.negative_samplers) == 1:
        params["negative_sampler"] = search_space.negative_samplers[0]
    else:
        params["negative_sampler"] = trial.suggest_categorical(
            "negative_sampler", search_space.negative_samplers
        )
    if "scaled_additive_quantum" in search_space.aggregation_fn:
        params["percentage_subject_predicate"] = trial.suggest_float(
            "percentage_subject_predicate",
            search_space.percentage_subject_predicate_low,
            search_space.percentage_subject_predicate_high,
        )
    else:
        params["percentage_subject_predicate"] = None
    return params


def suggest_hyperparameters(trial, search_space):
    params = suggest_training_hyperparameters(trial, search_space)
    params.update(suggest_quantum_model_hyperparameters(trial, search_space))
    params.update(suggest_optional_hyperparameters(trial, search_space))
    return params


def suggest_max_params(search_space):
    return {
        "init_weights_equally": search_space.init_weights_equally[0],
        "init_strategy": search_space.init_strategy[0],
        "init_distribution": search_space.init_distribution[0],
        "number_qubits": search_space.number_qubits_high,
        "strongly_entangling_layers": search_space.strongly_entangling_layers_high,
        "batch_size": 2**search_space.batch_size_high,
        "learning_rate": search_space.learning_rate_high,
        "dropout": 1/100 *search_space.dropout_low,  # We to have the most operations, so the least dropout
        "neg_per_pos_sample": get_discrete_neg_pos_values(search_space.neg_per_pos_sample_low),  # This just increases how many batches we have to iterate over
        "loss_fn": search_space.loss_fn[0],
        "embedding_model_name": search_space.embedding_model_names[0],
        "dimensionality_reduction_model": search_space.dimensionality_reduction_models[
            0
        ],
        "negative_sampler": search_space.negative_samplers[0],
        "percentage_subject_predicate": 0.5,
    }


def objective(trial, search_space):
    params = suggest_hyperparameters(trial, search_space)
    config = init_training_config(search_space, params)
    return run_trial(trial, config)


def dryrun_w_max_param_config(search_space):
    params = suggest_max_params(search_space)
    config = init_training_config(search_space, params)
    return dry_run_trial(config)
