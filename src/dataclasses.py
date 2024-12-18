from typing import Any, Dict, NamedTuple, Optional, get_type_hints

from pydantic import BaseModel, ConfigDict
from pykeen.sampling import BasicNegativeSampler, BernoulliNegativeSampler

from src.loss_functions import binary_cross_entropy_loss, mean_squared_error

loss_fns = {
    "mean_squared_error": mean_squared_error,
    "binary_cross_entropy_loss": binary_cross_entropy_loss,
}
negative_samplers = {
    "basic": BasicNegativeSampler,
    "bernoulli": BernoulliNegativeSampler,
}


class AggregationConfig(NamedTuple):
    percentage_subject_predicate: Optional[float] = None
    num_heads: Optional[int] = None


class TrainingConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: str
    circuit_type: str
    number_qubits: int
    strongly_entangling_layers: int
    neg_per_pos_sample: int
    learning_rate: float
    layer_type: str
    aggregation_fn: str
    dropout: float
    init_weights_equally: bool
    init_strategy: str
    init_distribution: str
    percentage_subject_predicate: Optional[float] = None
    num_heads: Optional[int] = None


    weights_path: Optional[str] = None
    epochs: int
    batch_size: int
    loss_fn: str
    negative_sampler: str
    look_up_file: dict[str, str]
    data_set_name: str
    base_line: Optional[str] = None
    n_eval_entities: Optional[int] = None


def create_aggregation_config(training_config: TrainingConfig) -> AggregationConfig:
    # Extract only the fields needed for AggregationConfig
    return AggregationConfig(
        percentage_subject_predicate=training_config.percentage_subject_predicate,
        num_heads=training_config.num_heads,
    )


class SearchSpace(BaseModel):
    model: str
    circuit_type: str
    layer_type: str
    experiment_name: str
    aggregation_fn: str
    init_weights_equally: list[bool]
    init_strategy: list[str]
    init_distribution: list[str]
    percentage_subject_predicate_low: Optional[float] = None
    percentage_subject_predicate_high: Optional[float] = None
    strongly_entangling_layers_low: int
    strongly_entangling_layers_high: int
    dropout_low: float
    dropout_high: float
    number_qubits_low: int
    number_qubits_high: int

    epochs: int
    batch_size_low: int
    batch_size_high: int
    learning_rate_low: float
    learning_rate_high: float
    loss_fn: list

    negative_samplers: list[str]
    neg_per_pos_sample_low: int
    neg_per_pos_sample_high: int

    dimensionality_reduction_models: list
    embedding_model_names: list

    nld_keys: list
    data_set_name: str
    out_put_folder: str
    custom_look_up_folder: str
    weights_path: Optional[str] = None

    sample_size: Optional[int] = None
    n_trials: int
    base_line: Optional[str] = None
    n_eval_entities: Optional[int] = None
