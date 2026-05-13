import random
import numpy as np

import torch

from lib.core.config import cfg


def worker_init_fn(worker_id: int):
    base_seed = int(cfg.TRAIN.seed)
    worker_seed = (base_seed + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)