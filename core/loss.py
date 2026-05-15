import numpy as np

def categorical_cross_entropy(y_true, y_pred):
    """
    Calcula la entropía cruzada categórica (Categorical Cross-Entropy).
    Añade un valor epsilon para evitar log(0) en caso de probabilidades 0.
    
    Parámetros:
    - y_true: Matriz (batch_size, num_classes) con etiquetas One-Hot.
    - y_pred: Matriz (batch_size, num_classes) con probabilidades estimadas por la red.
    """
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]
    return loss
