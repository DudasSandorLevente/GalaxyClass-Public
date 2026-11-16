import numpy as np

import numpy as np


import numpy as np


def remove_isolated_nodes(weight, connection):

    if not isinstance(weight, np.ndarray):
        raise ValueError("weight must be a NumPy array")
    if weight.ndim != 2 or weight.shape[1] != 2:
        raise ValueError("weight must have shape (N, 2)")
    if not isinstance(connection, np.ndarray):
        raise ValueError("connection must be a NumPy array")

    n = len(weight)

    if connection.shape != (n, n):
        raise ValueError("connection must have shape (N, N)")

    # Numerikus típusok ellenőrzése
    for name, array in [("weight", weight), ("connection", connection)]:
        if not (
            np.issubdtype(array.dtype, np.integer)
            or np.issubdtype(array.dtype, np.floating)
        ):
            raise ValueError(f"{name} must have a real numeric dtype")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")

    adjacency = connection > 0

    # Az önkapcsolatokat nem számítjuk
    np.fill_diagonal(adjacency, False)

    # Bejövő és kimenő kapcsolatok figyelembevétele
    connected = np.any(adjacency | adjacency.T, axis=1)

    clean_weight = weight[connected]

    clean_connection = connection[
        np.ix_(connected, connected)
    ]

    return clean_weight, clean_connection
