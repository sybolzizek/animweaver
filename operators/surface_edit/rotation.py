import numpy as np


def proper_rotation(S):
    """Batched proper alignment from reference-to-current covariance."""
    m = len(S)
    U, _, Vh = np.linalg.svd(S)
    V = Vh.transpose(0, 2, 1)
    Ut = U.transpose(0, 2, 1)
    sign = np.ones((m, 3))
    sign[:, 2] = np.where(np.linalg.det(V @ Ut) < 0, -1.0, 1.0)
    return (V * sign[:, None, :]) @ Ut
