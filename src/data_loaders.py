import logging
from typing import Any, Set, Tuple

import jax.numpy as jnp
import numpy as np
from jax.tree_util import tree_map
from torch import Tensor
from torch.utils import data

embedded_triple = Tuple[Any, Any, Any]


def numpy_collate(batch):
    return tree_map(np.asarray, data.default_collate(batch))


class NumpyLoader(data.DataLoader):
    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=False,
        sampler=None,
        batch_sampler=None,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        timeout=0,
        worker_init_fn=None,
    ):
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=numpy_collate,
            pin_memory=pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
        )


class CustomTripleDataset:
    def __init__(self, data_path: str) -> None:
        data = np.load(data_path)
        self.data = np.array(data, dtype=jnp.float32)
        self.embedding_length = (self.data.shape[1] - 1) // 3
        logging.info(f"embedding length: {self.embedding_length}")

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[embedded_triple, Tensor]:

        (
            head,
            relation,
            tail,
        ) = (  # this should already by a tensor of shape (3, embedding_length) TODO: check
            self.data[idx, 0 : self.embedding_length],
            self.data[idx, self.embedding_length : self.embedding_length * 2],
            self.data[idx, self.embedding_length * 2 : self.embedding_length * 3],
        )
        return (head, relation, tail), self.data[idx, -1]

    def get_all_entities(self) -> np.ndarray:
        heads = self.data[:, 0 : self.embedding_length]
        tails = self.data[:, self.embedding_length * 2 : self.embedding_length * 3]
        all_entities = np.vstack((heads, tails))
        return np.unique(all_entities, axis=0)

    def get_known_triples(
        self,
    ) -> Set[Tuple[Tuple[np.ndarray], Tuple[np.ndarray], Tuple[np.ndarray]]]:
        known_triples = set()
        for i, _ in enumerate(self.data):
            head, relation, tail = (
                self.data[i, 0 : self.embedding_length],
                self.data[i, self.embedding_length : self.embedding_length * 2],
                self.data[i, self.embedding_length * 2 : self.embedding_length * 3],
            )
            # Check if self.data[i, -1] is +1 for true triples
            if self.data[i, -1] == 1:
                known_triples.add(
                    (tuple(head), tuple(relation), tuple(tail))
                )  # why would I need to convert to tuple? TODO
        return known_triples
