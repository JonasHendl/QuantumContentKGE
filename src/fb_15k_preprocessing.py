import os

import numpy as np
import pandas as pd

from typing import Tuple
from src.preprocessing import (
    Embedder,
    KnowledgeGraph,
    EmbeddingConfig,
    FB15k237NLDPreprocessor,
)

# from src.quantum_training import QuantumTraining
from src.negative_sampling import CustomNegativeSampling

# %%
from pykeen.sampling.bernoulli_negative_sampler import BernoulliNegativeSampler


### Dataset specific preprocessing
def execute_equivalent_preprocessing_steps(
    df: pd.DataFrame, fb_dir: str, config: EmbeddingConfig
) -> Tuple[np.ndarray, np.ndarray]:
    # specific for fb15k237
    fb_237_preprocessor = FB15k237NLDPreprocessor(df, fb_dir)
    head_nld_samples, relation_nld_samples, tail_nld_samples = (
        fb_237_preprocessor.preprocess()
    )
    nld_train_data = pd.DataFrame(
        data={
            "head_nld": head_nld_samples,
            "relation_nld": relation_nld_samples,
            "tail_nld": tail_nld_samples,
        }
    )

    # general preprocessing
    fb_kg = KnowledgeGraph(
        head=list(nld_train_data["head_nld"]),
        relation=list(nld_train_data["relation_nld"]),
        tail=list(nld_train_data["tail_nld"]),
    ).sample_n(config.target_dim_digital * 100)
    embedder = Embedder(fb_kg, config)
    head_embeddings, tail_embeddings = embedder.preprocess_with_head_relation_sum()
    return head_embeddings, tail_embeddings


def fb15k237_preprocess_pipeline(dir_path: str, config: EmbeddingConfig) -> None:
    for file in os.listdir(dir_path):
        if file.endswith(".txt"):
            data_path = os.path.join(dir_path, file)
            train_data = pd.read_csv(data_path, sep="\t")
            train_data.columns = ["head_id", "relation", "tail_id"]
            train_data = train_data.sample(config.target_dim_digital).reset_index(
                drop=True
            )

            negative_sampler = CustomNegativeSampling(
                train_data, BernoulliNegativeSampler
            )
            negative_samples = negative_sampler.sample()

            true_head, true_tail = execute_equivalent_preprocessing_steps(
                train_data, dir_path, config
            )
            corrupted_head, corrupted_tail = execute_equivalent_preprocessing_steps(
                negative_samples, dir_path, config
            )

            # ndarray with head, tail, label; label=1 for true, -1 for corrupted
            data = np.concatenate(
                [
                    np.concatenate(
                        [true_head, true_head, true_tail, np.ones((len(true_head), 1))],
                        axis=1,  # TODO: refactor all to take also relations
                    ),
                    np.concatenate(
                        [
                            corrupted_head,
                            corrupted_head,
                            corrupted_tail,
                            -np.ones((len(corrupted_head), 1)),
                        ],
                        axis=1,
                    ),
                ]
            )
            file_name = file.rsplit(".", 1)[0] + ".npy"
            save_name = os.path.join("..\data\custom\\", file_name)
            np.save(save_name, data)
