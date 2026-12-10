# TP3 - Procesamiento de Imágenes I (TUIA - UNR) - Grupo 11

Detección de carril en los videos `ruta_1.mp4` y `ruta_2.mp4`.

## Requisitos

| Software        | Versión utilizada |
|-----------------|-------------------|
| Python          | 3.13              |
| opencv-python   | 4.14.0            |
| numpy           | 2.5.3             |

Instalación:

```bash
pip install opencv-python==4.14.0.* numpy==2.5.3
```

> Nota: el script usa OpenCV 4.x. En entornos sin pantalla puede usarse
> `opencv-python-headless` junto con la opción `--sin-ventana`.

## Archivos de entrada

Descargar `ruta_1.mp4` y `ruta_2.mp4` desde el enlace de la cátedra y ubicarlos
en la misma carpeta que el script.

## Ejecución

```bash
python tp3_deteccion_carril.py
```

Procesa ambos videos uno a continuación del otro. Durante el procesamiento se
muestra una ventana con 4 paneles (máscara de color, Canny + ROI, segmentos de
HoughLinesP y resultado final). Presionar `q` interrumpe el procesamiento.

Para ejecutar sin ventanas (solo consola y archivos de salida):

```bash
python tp3_deteccion_carril.py --sin-ventana
```

## Salidas

- `ruta_1_carril.mp4`, `ruta_2_carril.mp4`: videos con las dos líneas del carril
  resaltadas en azul.
- `etapas/`: capturas `.png` de cada etapa del procesamiento (máscara de color,
  Canny, Canny + ROI, segmentos de Hough y resultado) para 3 frames de cada video.
- Consola: datos de cada video, coordenadas de las líneas cada 50 frames y un
  resumen con el porcentaje de frames en los que se detectó cada línea.

## Resumen del algoritmo

1. Máscara de color en HLS para quedarse con la pintura blanca y amarilla.
2. Escala de grises y suavizado Gaussiano.
3. Detección de bordes con Canny.
4. Región de interés trapezoidal con `cv2.fillPoly`.
5. Detección de segmentos con `cv2.HoughLinesP`.
6. Clasificación de los segmentos en línea izquierda / derecha según pendiente y posición.
7. Ajuste de una recta por lado (mínimos cuadrados ponderados por longitud) y
   suavizado temporal entre frames.
8. Dibujo de las líneas en azul y grabación del video de salida.
