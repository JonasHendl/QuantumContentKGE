from typing import Any, Optional

from pydantic import BaseModel


class TrainingConfig(BaseModel):
    target_dim_digital: int
    strongly_entangling_layers: int
    batch_size: int
    learning_rate: float
    epochs: int
    train_path: str
    val_path: str
    validation_interval: int


class KnowledgeGraph(BaseModel):
    head: Any
    relation: Any
    tail: Any


class PreprocessingConfig(BaseModel):
    target_dim_digital: int
    embedding_model_type: str = "sentence_transformer"
    embedding_model_name: str = "paraphrase-MiniLM-L6-v2"
    dimensionality_reduction_model: str = "PCA"
    kg: str
    kg_folder: str
    data_folder: str
    sample_size: Optional[int] = None


class SearchSpace(BaseModel):
    target_dim_digital_low: int
    target_dim_digital_high: int
    strongly_entangling_layers_low: int
    strongly_entangling_layers_high: int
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
    validation_interval: int
    sample_size: Optional[int] = None
