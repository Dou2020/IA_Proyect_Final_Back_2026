import numpy as np
import os
from .activations import relu, relu_derivative, softmax
from .loss import categorical_cross_entropy

class MLP:
    """
    Perceptrón Multicapa (MLP) implementado desde cero usando NumPy.
    Topología:
    - Entrada: 784 nodos
    - Oculta: 64 nodos
    - Salida: 10 nodos
    """
    def __init__(self, input_size=784, hidden_size=64, output_size=10, debug=False):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.debug = debug
        
        # Determinar la ruta de la carpeta de logs
        # Se ubica en la raíz del proyecto, a 3 niveles de distancia desde /core
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.log_dir = os.path.join(base_dir, 'logs')
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
            
        # Inicialización de pesos y sesgos
        # Se utiliza inicialización de He para la capa oculta (ReLU) 
        # y Glorot/Xavier para la capa de salida (Softmax).
        
        # W1 dimension: (784, 64)
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2. / self.input_size)
        # b1 dimension: (1, 64)
        self.b1 = np.zeros((1, self.hidden_size))
        
        # W2 dimension: (64, 10)
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(1. / self.hidden_size)
        # b2 dimension: (1, 10)
        self.b2 = np.zeros((1, self.output_size))

    def _log_matrices(self, iteration, Z1, A1, Z2, A2, dW1, db1, dW2, db2):
        if iteration in [1, 50, 100]:
            filepath = os.path.join(self.log_dir, "bitacora_matrices.txt")
            mode = 'w' if iteration == 1 else 'a'
            with open(filepath, mode, encoding='utf-8') as f:
                f.write(f"\n{'='*50}\n")
                f.write(f"ITERACIÓN {iteration}\n")
                f.write(f"{'='*50}\n")
                f.write(f"W1 (shape: {self.W1.shape}):\n{np.array_str(self.W1[:2, :2], precision=4)} ...\n")
                f.write(f"b1 (shape: {self.b1.shape}):\n{np.array_str(self.b1[0, :5], precision=4)} ...\n")
                f.write(f"Z1 (shape: {Z1.shape}):\n{np.array_str(Z1[0, :5], precision=4)} ...\n")
                f.write(f"A1 (shape: {A1.shape}):\n{np.array_str(A1[0, :5], precision=4)} ...\n")
                f.write(f"W2 (shape: {self.W2.shape}):\n{np.array_str(self.W2[:2, :2], precision=4)} ...\n")
                f.write(f"b2 (shape: {self.b2.shape}):\n{np.array_str(self.b2[0, :5], precision=4)} ...\n")
                f.write(f"Z2 (shape: {Z2.shape}):\n{np.array_str(Z2[0, :5], precision=4)} ...\n")
                f.write(f"A2 (shape: {A2.shape}):\n{np.array_str(A2[0, :5], precision=4)} ...\n")
                if dW1 is not None:
                    f.write(f"dW1 (shape: {dW1.shape}):\n{np.array_str(dW1[:2, :2], precision=4)} ...\n")
                    f.write(f"db1 (shape: {db1.shape}):\n{np.array_str(db1[0, :5], precision=4)} ...\n")
                    f.write(f"dW2 (shape: {dW2.shape}):\n{np.array_str(dW2[:2, :2], precision=4)} ...\n")
                    f.write(f"db2 (shape: {db2.shape}):\n{np.array_str(db2[0, :5], precision=4)} ...\n")

    def forward_propagation(self, X):
        """
        Realiza el paso hacia adelante.
        """
        # Capa Oculta
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = relu(Z1)
        
        # Capa de Salida
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = softmax(Z2)
        
        return Z1, A1, Z2, A2

    def back_propagation(self, X, Y, Z1, A1, Z2, A2):
        """
        Realiza el paso hacia atrás para calcular los gradientes.
        """
        m = X.shape[0] # Tamaño del batch
        
        # Gradientes capa de salida
        dZ2 = A2 - Y
        dW2 = np.dot(A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        # Gradientes capa oculta
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        return dW1, db1, dW2, db2
        
    def train(self, X, Y, epochs, learning_rate):
        """
        Entrena la red neuronal durante un número de épocas y ajusta los pesos.
        """
        for epoch in range(epochs):
            # Fase Forward
            Z1, A1, Z2, A2 = self.forward_propagation(X)
            
            # Cálculo del Error
            loss = categorical_cross_entropy(Y, A2)
            
            # Fase Backward
            dW1, db1, dW2, db2 = self.back_propagation(X, Y, Z1, A1, Z2, A2)
            
            # Modo Debug: Validar la primera iteración
            if self.debug and epoch == 0:
                print("="*40)
                print("--- DEBUG ITERACIÓN 1 ---")
                print(f"Loss: {loss:.4f}")
                print(f"Predicción (A2) de primera muestra:\n{np.round(A2[0], 4)}")
                print(f"Etiqueta Real (Y) de primera muestra:\n{Y[0]}")
                print("="*40)
            
            # Escribir en bitácora de matrices
            self._log_matrices(epoch + 1, Z1, A1, Z2, A2, dW1, db1, dW2, db2)
            
            # Actualización de Pesos (Gradient Descent)
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            
            # Progreso
            if (epoch + 1) % 10 == 0 or epoch == 0:
                predictions = np.argmax(A2, axis=1)
                labels = np.argmax(Y, axis=1)
                accuracy = np.mean(predictions == labels)
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}")
                
    def predict(self, X):
        """
        Realiza una predicción dado un vector o matriz X de entrada.
        """
        _, _, _, A2 = self.forward_propagation(X)
        return A2
