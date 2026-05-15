# Motor Matemático y API Backend - Proyecto 2 IA 1

## 📖 Descripción
Este proyecto corresponde al backend del sistema de Reconocimiento de Dígitos utilizando una Red Neuronal Artificial (MLP) construida desde cero. Su propósito es orquestar el entrenamiento, recibir las imágenes provenientes del frontend, realizar las predicciones basándose en "Matemáticas Transparentes" y servir el estado en tiempo real de los procesos matemáticos de la red neuronal.

## 🏗️ Arquitectura
El backend está construido bajo un enfoque modular para separar responsabilidades. Las tecnologías principales que intervienen son:
- **Framework Web:** FastAPI (o Flask), que actúa como servidor y provee una capa API REST.
- **Motor Matemático Core:** Programado en Python puro usando únicamente la librería `numpy` para el cálculo matricial.
- **Base de Datos:** PostgreSQL para almacenar los historiales y métricas del entrenamiento.
- **ORM:** SQLAlchemy (o Peewee) para el mapeo objeto-relacional.

### Estructura de Directorios

```text
📁 proyect_final_back/
├── main.py               # Punto de entrada de la aplicación y servidor
├── requirements.txt      # Dependencias del entorno
├── 📁 api/               # Rutas (Endpoints)
│   ├── routes_model.py
│   └── routes_video.py
├── 📁 core/              # Red Neuronal ("Matemáticas Transparentes")
│   ├── neural_network.py # Lógica de Forward y Backpropagation
│   ├── activations.py
│   └── loss.py
├── 📁 models/            # Modelos del ORM
│   └── training_log_model.py
├── 📁 database/          # Configuración e instanciación de PostgreSQL
│   └── db_config.py
└── 📁 services/          # Controladores y Casos de uso
    ├── model_service.py
    └── image_service.py
```

## 🚀 Inicialización del Proyecto

Sigue los siguientes comandos para configurar el entorno y levantar el servidor backend de manera local:

### 1. Prerrequisitos
Asegúrate de tener instalado Python 3.10+ y PostgreSQL en tu sistema. Además, deberás crear una base de datos en PostgreSQL para el proyecto (por ejemplo, `ia_db`).

### 2. Creación del entorno virtual
Sitúate en el directorio raíz del backend y crea el entorno virtual:
```bash
python -m venv .venv
```

### 3. Activación del entorno virtual
- En **Linux / macOS**:
  ```bash
  source .venv/bin/activate
  ```
- En **Windows**:
  ```cmd
  .venv\Scripts\activate
  ```

### 4. Instalación de dependencias
Con el entorno virtual activado, instala las librerías necesarias:
```bash
pip install -r requirements.txt
```
*(Nota: El archivo `requirements.txt` contiene las dependencias principales como `fastapi`, `uvicorn`, `numpy`, `psycopg2-binary` y `sqlalchemy`).*

### 5. Configuración de Variables de Entorno
Crea un archivo `.env` en la raíz de `proyect_final_back` y configura tu cadena de conexión a la base de datos PostgreSQL:
```env
DATABASE_URL=postgresql://usuario:contraseña@localhost:5432/ia_db
```

### 6. Ejecutar Migraciones / Crear Tablas
La aplicación se encarga de instanciar las tablas automáticamente al iniciar a través de SQLAlchemy (`Base.metadata.create_all(bind=engine)` en `main.py`).

### 7. Levantar el Servidor
Finalmente, ejecuta el servidor en modo desarrollo (FastAPI y Uvicorn):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

El servidor estará corriendo en `http://localhost:8000`. Podrás acceder a la documentación interactiva (Swagger) en `http://localhost:8000/docs`.

## 🌐 Endpoints Implementados de la API

La API del backend expone los siguientes endpoints para su comunicación con el frontend (todos bajo el prefijo `/api`):

**Rutas del Modelo (`/api`):**
- `POST /train`: Inicia el proceso de entrenamiento asíncrono de la red neuronal. Acepta hiperparámetros como `epochs` (épocas) y `learning_rate`.
- `GET /training-status`: Devuelve el estado actual del entrenamiento incluyendo la iteración, pérdida (loss) y precisión (accuracy).
- `POST /predict`: Recibe una imagen en formato base64, utiliza el motor matemático para predecir y devuelve el dígito (0-9) inferido junto con las probabilidades de todas las clases.
- `GET /network-state`: Retorna los pesos y sesgos actuales de la red neuronal para su renderizado y visualización interactiva en el frontend.
- `POST /step-forward`: Modo Educativo: Ejecuta una única iteración de entrenamiento paso a paso y devuelve las métricas.
- `POST /step-backward`: Modo Educativo: Revierte la red a su estado de pesos anterior en la iteración manual.

**Rutas de Video (`/api/video`):**
- `GET /status`: Verifica y responde con el estado de los endpoints relacionados al procesamiento de video/imágenes.

**Ruta Raíz:**
- `GET /`: Devuelve un mensaje de estado básico asegurando que la API de Inteligencia Artificial está activa.