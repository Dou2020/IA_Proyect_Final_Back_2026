from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database.db_config import get_db, SessionLocal
from services import model_service, image_service
from models.training_log_model import TrainingLog
from typing import List, Optional, Any
import numpy as np

router = APIRouter()

# --- Modelos Pydantic para Swagger ---

class TrainRequest(BaseModel):
    epochs: int = 100
    learning_rate: float = 0.1
    # Para el mockup se podría generar datos aleatorios
    # En un caso real se pasaría un dataset o se cargaría internamente

class PredictRequest(BaseModel):
    image_base64: str

class TrainResponse(BaseModel):
    status: str
    run_id: Optional[str] = None
    message: Optional[str] = None

class TrainingStatusResponse(BaseModel):
    is_training: bool
    run_id: Optional[str] = None
    epoch: int
    iteration: int
    loss: float
    accuracy: float

class PredictResponse(BaseModel):
    predicted_digit: int
    probabilities: List[float]

class NetworkStateResponse(BaseModel):
    W1: List[List[float]]
    b1: List[List[float]]
    W2: List[List[float]]
    b2: List[List[float]]

class StepRequest(BaseModel):
    learning_rate: float = 0.1

class StepResponse(BaseModel):
    status: str
    message: str
    loss: Optional[float] = None
    accuracy: Optional[float] = None
    iteration: Optional[int] = None

# --- Endpoints ---

@router.post("/train", response_model=TrainResponse, summary="Iniciar entrenamiento", description="Inicia el proceso de entrenamiento de la red neuronal de forma asíncrona.")
def train_model(req: TrainRequest, db: Session = Depends(get_db)):

    """Inicia el proceso de entrenamiento."""
    if model_service.training_state["is_training"]:
        raise HTTPException(status_code=400, detail="El entrenamiento ya está en curso.")
        
    # Mock data para prueba (10 ejemplos aleatorios)
    # Lo ideal sería cargar el MNIST real
    X_dummy = np.random.rand(10, 784)
    Y_dummy = np.zeros((10, 10))
    for i in range(10):
        Y_dummy[i, np.random.randint(0, 10)] = 1
        
    # Iniciar entrenamiento asíncrono
    # Pasamos una nueva sesión que será gestionada internamente en lugar de la del request
    # para evitar problemas de hilos.
    
    result = model_service.start_training_async(
        X_dummy, Y_dummy, req.epochs, req.learning_rate
    )
    return result

@router.get("/training-status", response_model=TrainingStatusResponse, summary="Estado del entrenamiento", description="Devuelve el estado actual del entrenamiento incluyendo pérdida y precisión.")
def get_training_status():
    """Devuelve el estado actual del entrenamiento."""
    return model_service.training_state

@router.post("/predict", response_model=PredictResponse, summary="Realizar predicción", description="Recibe una imagen en base64 y devuelve el dígito predicho y las probabilidades.")
def predict(req: PredictRequest):
    """Realiza una predicción desde una imagen enviada en base64."""
    try:
        X = image_service.process_image(req.image_base64)
        result = model_service.predict_digit(X)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error procesando la imagen: {str(e)}")

@router.get("/network-state", response_model=NetworkStateResponse, summary="Estado de la red", description="Devuelve los pesos y sesgos actuales de la red neuronal.")
def get_network_state():
    """Devuelve los pesos de la red."""
    return model_service.get_network_state()

@router.post("/step-forward", response_model=StepResponse, summary="Modo Educativo: Paso adelante", description="Ejecuta una única iteración de entrenamiento para el modo de cámara lenta.")
def step_forward(req: StepRequest):
    """Ejecuta una iteración manual de entrenamiento."""
    # Usando dummy data igual que en train
    X_dummy = np.random.rand(1, 784)
    Y_dummy = np.zeros((1, 10))
    Y_dummy[0, np.random.randint(0, 10)] = 1
    
    result = model_service.step_forward(X_dummy, Y_dummy, req.learning_rate)
    if result["status"] == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result

@router.post("/step-backward", response_model=StepResponse, summary="Modo Educativo: Paso atrás", description="Revierte la red a su estado anterior en el modo de cámara lenta.")
def step_backward():
    """Revierte una iteración manual de entrenamiento."""
    result = model_service.step_backward()
    if result["status"] == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result
