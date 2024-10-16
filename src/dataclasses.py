from typing import Any, Optional

import pykeen.sampling
from pydantic import BaseModel


class AggregationConfig(BaseModel):
    percentage_subject_predicate: float

class TrainingConfig(BaseModel):
    target_dim_digital: int
    strongly_entangling_layers: int
    dropout: float
    batch_size: int
    learning_rate: float
    epochs: int
    train_path: str
    val_path: str
    test_path: str
    weights_path: str
    loss_fn: str
    model: str
    init_weights_equally: bool
    percentage_subject_predicate: float
    negative_sampler: Any
    neg_per_pos_sample: int


class KnowledgeGraph(BaseModel):
    head: Any
    relation: Any
    tail: Any


class PreprocessingConfig(BaseModel):
    target_dim_digital: int
    embedding_model_type: str = "sentence_transformer"
    embedding_model_name: str = "paraphrase-MiniLM-L6-v2"
    dimensionality_reduction_model: str = "PCA"
    neg_per_pos_sample: int
    kg: str
    kg_folder: str
    data_folder: str
    sample_size: Optional[int] = None


class SearchSpace(BaseModel):
    target_dim_digital_low: int
    target_dim_digital_high: int
    strongly_entangling_layers_low: int
    strongly_entangling_layers_high: int
    dropout_low: float
    dropout_high: float
    batch_size_low: int
    batch_size_high: int
    learning_rate_low: float
    learning_rate_high: float
    epochs: int
    embedding_model_type: str
    embedding_model_name: str
    dimensionality_reduction_model: str
    kg: str
    data_folder: str
    kg_folder: str
    neg_per_pos_sample_low: int
    neg_per_pos_sample_high: int
    loss_fn: list
    model: str
    init_weights_equally: bool
    sample_size: Optional[int] = None
    percentage_subject_predicate: float
