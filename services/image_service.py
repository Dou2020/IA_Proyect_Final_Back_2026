import base64
import io
import numpy as np
from PIL import Image

def process_image(base64_string: str) -> np.ndarray:
    """
    Recibe una imagen en base64 (proveniente del frontend/cámara),
    la convierte a escala de grises, la redimensiona a 28x28 y la aplana.
    Retorna un arreglo de numpy de forma (1, 784) normalizado [0, 1].
    """
    # Remover el encabezado de base64 si existe (e.g. data:image/png;base64,...)
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
        
    image_data = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_data))
    
    # Convertir a escala de grises y redimensionar a 28x28
    image = image.convert('L')
    image = image.resize((28, 28))
    
    # Convertir a numpy array y normalizar a [0, 1]
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Dependiendo si el trazo es blanco sobre negro o negro sobre blanco,
    # el MNIST asume trazo blanco sobre fondo negro (valores cercanos a 1 son trazo).
    # Si la cámara manda fondo blanco, podríamos necesitar invertir:
    # img_array = 1.0 - img_array
    # (Por ahora lo dejamos tal cual asumiendo que el frontend manda trazo blanco)

    # Aplanar a (1, 784)
    flattened_array = img_array.flatten().reshape(1, -1)
    
    return flattened_array
