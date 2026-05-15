from core.neural_network import MLP
import threading
import time
from sqlalchemy.orm import Session
from models.training_log_model import TrainingLog
import uuid
import numpy as np

# Instancia global del modelo matemático
mlp_model = MLP(input_size=784, hidden_size=64, output_size=10, debug=True)

# Estado de entrenamiento en memoria para acceso rápido
training_state = {
    "is_training": False,
    "run_id": None,
    "epoch": 0,
    "iteration": 0,
    "loss": 0.0,
    "accuracy": 0.0
}

def get_network_state():
    """Devuelve los pesos y sesgos actuales para la visualización."""
    return {
        "W1": mlp_model.W1.tolist(),
        "b1": mlp_model.b1.tolist(),
        "W2": mlp_model.W2.tolist(),
        "b2": mlp_model.b2.tolist()
    }

def predict_digit(X: np.ndarray) -> dict:
    """Realiza una predicción."""
    A2 = mlp_model.predict(X)
    probabilities = A2[0].tolist()
    predicted_digit = int(np.argmax(A2, axis=1)[0])
    return {
        "predicted_digit": predicted_digit,
        "probabilities": probabilities
    }

def start_training_async(X: np.ndarray, Y: np.ndarray, epochs: int, learning_rate: float):
    """Inicia el entrenamiento en un hilo separado para no bloquear la API."""
    if training_state["is_training"]:
        return {"status": "error", "message": "Ya hay un entrenamiento en curso"}
        
    run_id = str(uuid.uuid4())
    training_state["is_training"] = True
    training_state["run_id"] = run_id
    training_state["epoch"] = 0
    
    from database.db_config import SessionLocal
    
    def train_worker():
        db = SessionLocal()
        try:
            # Registro en BD - Inicial
            initial_log = TrainingLog(run_id=run_id, status="running")
            db.add(initial_log)
            db.commit()

            m = X.shape[0]
            loss = 0.0
            accuracy = 0.0
            
            for epoch in range(epochs):
                if not training_state["is_training"]:
                    break # Cancelar si es necesario
                    
                Z1, A1, Z2, A2 = mlp_model.forward_propagation(X)
                loss = -np.sum(Y * np.log(np.clip(A2, 1e-15, 1 - 1e-15))) / m
                
                dW1, db1, dW2, db2 = mlp_model.back_propagation(X, Y, Z1, A1, Z2, A2)
                
                mlp_model._log_matrices(epoch + 1, Z1, A1, Z2, A2, dW1, db1, dW2, db2)
                
                mlp_model.W1 -= learning_rate * dW1
                mlp_model.b1 -= learning_rate * db1
                mlp_model.W2 -= learning_rate * dW2
                mlp_model.b2 -= learning_rate * db2
                
                predictions = np.argmax(A2, axis=1)
                labels = np.argmax(Y, axis=1)
                accuracy = np.mean(predictions == labels)
                
                # Actualizar estado en memoria
                training_state["epoch"] = epoch + 1
                training_state["loss"] = float(loss)
                training_state["accuracy"] = float(accuracy)
                
                # Simular tiempo de cómputo para "modo educativo" (opcional)
                time.sleep(0.01)
                
            # Registrar fin en BD
            final_log = TrainingLog(
                run_id=run_id, 
                epoch=epochs, 
                loss=float(loss), 
                accuracy=float(accuracy), 
                learning_rate=learning_rate, 
                status="finished"
            )
            db.add(final_log)
            db.commit()
            
        except Exception as e:
            print(f"Error en entrenamiento: {e}")
        finally:
            training_state["is_training"] = False
            db.close()

    thread = threading.Thread(target=train_worker)
    thread.start()
    
    return {"status": "started", "run_id": run_id}

# --- Lógica para Modo Educativo (Paso a Paso) ---
history_stack = []

def _save_state_to_history():
    """Guarda el estado actual (pesos y métricas) en el stack de historial."""
    history_stack.append({
        "W1": mlp_model.W1.copy(),
        "b1": mlp_model.b1.copy(),
        "W2": mlp_model.W2.copy(),
        "b2": mlp_model.b2.copy(),
        "training_state": training_state.copy()
    })

def step_forward(X: np.ndarray, Y: np.ndarray, learning_rate: float):
    """Ejecuta una sola iteración de entrenamiento y guarda el estado anterior."""
    if training_state["is_training"]:
        return {"status": "error", "message": "Hay un entrenamiento asíncrono en curso. Deténgalo primero."}
        
    _save_state_to_history()
    
    m = X.shape[0]
    Z1, A1, Z2, A2 = mlp_model.forward_propagation(X)
    loss = -np.sum(Y * np.log(np.clip(A2, 1e-15, 1 - 1e-15))) / m
    
    dW1, db1, dW2, db2 = mlp_model.back_propagation(X, Y, Z1, A1, Z2, A2)
    
    mlp_model.W1 -= learning_rate * dW1
    mlp_model.b1 -= learning_rate * db1
    mlp_model.W2 -= learning_rate * dW2
    mlp_model.b2 -= learning_rate * db2
    
    predictions = np.argmax(A2, axis=1)
    labels = np.argmax(Y, axis=1)
    accuracy = np.mean(predictions == labels)
    
    training_state["iteration"] += 1
    training_state["loss"] = float(loss)
    training_state["accuracy"] = float(accuracy)
    
    return {
        "status": "success", 
        "message": "Step forward completado", 
        "loss": training_state["loss"],
        "accuracy": training_state["accuracy"],
        "iteration": training_state["iteration"]
    }

def step_backward():
    """Revierte la red al estado de la iteración anterior usando el historial."""
    if training_state["is_training"]:
        return {"status": "error", "message": "Hay un entrenamiento asíncrono en curso. Deténgalo primero."}
        
    if not history_stack:
        return {"status": "error", "message": "No hay historial para retroceder."}
        
    last_state = history_stack.pop()
    
    mlp_model.W1 = last_state["W1"]
    mlp_model.b1 = last_state["b1"]
    mlp_model.W2 = last_state["W2"]
    mlp_model.b2 = last_state["b2"]
    
    # Restaurar estado del entrenamiento en memoria
    for k, v in last_state["training_state"].items():
        training_state[k] = v
        
    return {
        "status": "success", 
        "message": "Step backward completado", 
        "loss": training_state["loss"],
        "accuracy": training_state["accuracy"],
        "iteration": training_state["iteration"]
    }
