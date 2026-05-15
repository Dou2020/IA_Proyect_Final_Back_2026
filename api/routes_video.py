from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

class VideoStatusResponse(BaseModel):
    status: str

# Placeholder para endpoints específicos de video (si son necesarios)
# Dado que la predicción desde la web se hará enviando frames al endpoint /predict
# este archivo podría estar vacío por ahora o manejar configuraciones de cámara.

@router.get("/status", response_model=VideoStatusResponse, summary="Estado del servicio de video", description="Verifica que los endpoints de video estén listos.")
def video_status():
    return {"status": "Video endpoints listos"}
