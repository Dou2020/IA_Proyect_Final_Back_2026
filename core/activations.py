import numpy as np

def relu(z):
    """Función de activación ReLU"""
    return np.maximum(0, z)

def relu_derivative(z):
    """Derivada de la función de activación ReLU"""
    return (z > 0).astype(float)

def softmax(z):
    """
    Función de activación Softmax.
    Para estabilidad numérica restamos el máximo de cada fila antes de la exponencial.
    """
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)
