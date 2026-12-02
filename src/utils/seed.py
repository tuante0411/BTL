import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Cố định toàn bộ nguồn ngẫu nhiên để đảm bảo tái lập thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
