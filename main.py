from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api import routes_model, routes_video
from database.db_config import engine, Base

# Crear tablas si no existen (Migración básica)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="API de Reconocimiento de Dígitos MLP",
    description="Backend para interactuar con la Red Neuronal Matemática Transparente",
    version="1.0.0"
)

# Configuración CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En producción cambiar a los orígenes del frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Incluir Rutas
app.include_router(routes_model.router, prefix="/api", tags=["Model"])
app.include_router(routes_video.router, prefix="/api/video", tags=["Video"])

@app.get("/")
def root():
    return {"message": "API de Inteligencia Artificial 1 activa."}
