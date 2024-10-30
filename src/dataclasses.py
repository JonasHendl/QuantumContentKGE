from typing import Any, Optional

from pydantic import BaseModel


class AggregationConfig(BaseModel):
    percentage_subject_predicate: float


class TrainingConfig(BaseModel):
    model: str
    init_weights_equally: bool
    percentage_subject_predicate: float
    strongly_entangling_layers: int
    dropout: float
    target_dim_digital: int
    weights_path: Optional[str] = None  # ???

    epochs: int
    batch_size: int
    learning_rate: float
    loss_fn: str

    neg_per_pos_sample: int
    negative_sampler: Any

    look_up_file: dict[str, str]
    data_set_name: str
    base_line: Optional[str] = None


class SearchSpace(BaseModel):
    experiment_name: str
    model: str
    init_weights_equally: bool
    percentage_subject_predicate: float
    strongly_entangling_layers_low: int
    strongly_entangling_layers_high: int
    dropout_low: float
    dropout_high: float
    target_dim_digital_low: int
    target_dim_digital_high: int

    epochs: int
    batch_size_low: int
    batch_size_high: int
    learning_rate_low: float
    learning_rate_high: float
    loss_fn: list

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
