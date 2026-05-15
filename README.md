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
python -m venv venv
```

### 3. Activación del entorno virtual
- En **Linux / macOS**:
  ```bash
  source venv/bin/activate
  ```
- En **Windows**:
  ```cmd
  venv\Scripts\activate
  ```

### 4. Instalación de dependencias
Con el entorno virtual activado, instala las librerías necesarias:
```bash
pip install -r requirements.txt
```
*(Nota: El archivo `requirements.txt` deberá contener al menos `fastapi`, `uvicorn`, `numpy`, `psycopg2-binary` y `sqlalchemy`).*

### 5. Configuración de Variables de Entorno
Crea un archivo `.env` en la raíz de `proyect_final_back` y configura tu cadena de conexión a la base de datos PostgreSQL:
```env
DATABASE_URL=postgresql://usuario:contraseña@localhost:5432/ia_db
```

### 6. Ejecutar Migraciones / Crear Tablas
Si utilizas SQLAlchemy, debes instanciar las tablas definidas en la carpeta de modelos. (Se puede incluir un script `init_db.py` para esto o hacerlo al arrancar la app).

### 7. Levantar el Servidor
Finalmente, ejecuta el servidor en modo desarrollo (suponiendo uso de FastAPI y Uvicorn):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

El servidor estará corriendo en `http://localhost:8000`. Podrás acceder a la documentación interactiva en `http://localhost:8000/docs`.

## 🌐 Endpoints de la API (Propuesta)

La API del backend expondrá los siguientes endpoints para su comunicación con el frontend:

- `POST /api/train`: Inicia el proceso de entrenamiento de la red. Debe aceptar parámetros como hiperparámetros (learning rate, epochs). Se debe persistir el inicio/fin del entrenamiento en la base de datos.
- `GET /api/training-status`: Endpoint (o conexión WebSocket) para obtener el estado actual del entrenamiento (Época, Iteración, Error, Precisión).
- `POST /api/predict`: Recibe una imagen (en base64 o como archivo) procesada desde la cámara. Utiliza el motor matemático para predecir y devuelve el dígito (0-9) junto con las probabilidades.
- `GET /api/network-state`: Retorna los pesos y sesgos actuales de la red para su renderizado y visualización en el frontend.
- `POST /api/step-forward` / `POST /api/step-backward`: Endpoints para controlar el avance y retroceso del modo "Cámara Lenta" (paso a paso) en el entorno interactivo.