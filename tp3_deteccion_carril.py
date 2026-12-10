"""
TP3 - Procesamiento de Imágenes I (TUIA - UNR)
Problema: Detección de carril en ruta_1.mp4 y ruta_2.mp4.

Pipeline por frame:
    1. Máscara de color en HLS (pintura blanca y amarilla).
    2. Escala de grises + suavizado Gaussiano.
    3. Bordes con Canny.
    4. ROI trapezoidal con cv2.fillPoly (Ayuda #2).
    5. Segmentos con cv2.HoughLinesP (Ayuda #1).
    6. Clasificación de segmentos en izquierda / derecha por pendiente y posición.
    7. Ajuste de una recta por lado (mínimos cuadrados ponderados por longitud)
       y suavizado temporal entre frames.
    8. Dibujo de las dos líneas del carril en AZUL y grabación del video.

Uso:
    python tp3_deteccion_carril.py              # procesa ambos videos y muestra ventanas
    python tp3_deteccion_carril.py --sin-ventana  # idem, sin ventanas (solo consola + archivos)
"""

import argparse
import os

import cv2
import numpy as np

# -----------------------------------------------------------------------------
# Parámetros
# -----------------------------------------------------------------------------
VIDEOS = [
    ("ruta_1.mp4", "ruta_1_carril.mp4"),
    ("ruta_2.mp4", "ruta_2_carril.mp4"),
]
CARPETA_ETAPAS = "etapas"          # capturas .png de cada etapa (para el informe)

# Umbrales HLS (OpenCV: H en [0,180], L y S en [0,255])
BLANCO_BAJO = np.array([0, 195, 0], dtype=np.uint8)       # L alta -> pintura blanca
BLANCO_ALTO = np.array([180, 255, 255], dtype=np.uint8)
AMARILLO_BAJO = np.array([15, 40, 90], dtype=np.uint8)    # H ~ amarillo, S alta
AMARILLO_ALTO = np.array([38, 255, 255], dtype=np.uint8)

CANNY_UMBRAL_BAJO = 50
CANNY_UMBRAL_ALTO = 150

# ROI trapezoidal, en fracciones del ancho (x) y alto (y) del frame
ROI_ABAJO_IZQ = (0.10, 1.00)
ROI_ARRIBA_IZQ = (0.43, 0.60)
ROI_ARRIBA_DER = (0.57, 0.60)
ROI_ABAJO_DER = (0.92, 1.00)

# HoughLinesP
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_UMBRAL = 25
HOUGH_LONG_MIN = 25
HOUGH_GAP_MAX = 80

PENDIENTE_MIN = 0.45               # descarta segmentos casi horizontales
Y_SUPERIOR_LINEAS = 0.61           # hasta qué altura (fracción de H) se dibujan las líneas
ALPHA_SUAVIZADO = 0.25             # peso del frame actual en el suavizado temporal

AZUL = (255, 0, 0)                 # BGR
GROSOR_LINEA = 10


# -----------------------------------------------------------------------------
# Etapas del procesamiento
# -----------------------------------------------------------------------------
def mascara_color(frame):
    """Etapa 1-2: máscara de pintura blanca/amarilla y gris suavizado."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    m_blanco = cv2.inRange(hls, BLANCO_BAJO, BLANCO_ALTO)
    m_amarillo = cv2.inRange(hls, AMARILLO_BAJO, AMARILLO_ALTO)
    mascara = cv2.bitwise_or(m_blanco, m_amarillo)

    resaltado = cv2.bitwise_and(frame, frame, mask=mascara)
    gris = cv2.cvtColor(resaltado, cv2.COLOR_BGR2GRAY)
    suavizado = cv2.GaussianBlur(gris, (5, 5), 0)
    return mascara, suavizado


def vertices_roi(h, w):
    puntos = [ROI_ABAJO_IZQ, ROI_ARRIBA_IZQ, ROI_ARRIBA_DER, ROI_ABAJO_DER]
    return np.array([[(int(w * fx), int(h * fy)) for fx, fy in puntos]], dtype=np.int32)


def aplicar_roi(bordes):
    """Etapa 4: se conservan solo los bordes dentro del trapecio del carril."""
    h, w = bordes.shape[:2]
    vertices = vertices_roi(h, w)
    mascara = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mascara, vertices, 255)
    return cv2.bitwise_and(bordes, mascara), vertices


def detectar_segmentos(bordes_roi):
    """Etapa 5: HoughLinesP. Devuelve un array (N, 4) con (x1, y1, x2, y2)."""
    lineas = cv2.HoughLinesP(
        bordes_roi, HOUGH_RHO, HOUGH_THETA, HOUGH_UMBRAL,
        np.array([]), HOUGH_LONG_MIN, HOUGH_GAP_MAX,
    )
    if lineas is None:
        return np.empty((0, 4), dtype=np.int32)
    # reshape: OpenCV 4.x devuelve (N, 1, 4) y otras versiones (N, 4)
    return lineas.reshape(-1, 4)


def clasificar_segmentos(segmentos, w):
    """Etapa 6: separa segmentos de la línea izquierda y derecha del carril.

    En coordenadas de imagen (y crece hacia abajo), la línea izquierda tiene
    pendiente negativa y la derecha positiva.
    """
    izq, der = [], []
    for x1, y1, x2, y2 in segmentos:
        if x2 == x1:
            continue
        pendiente = (y2 - y1) / (x2 - x1)
        if pendiente < -PENDIENTE_MIN and max(x1, x2) < w * 0.55:
            izq.append((x1, y1, x2, y2))
        elif pendiente > PENDIENTE_MIN and min(x1, x2) > w * 0.45:
            der.append((x1, y1, x2, y2))
    return izq, der


def ajustar_linea(segmentos, y_inf, y_sup):
    """Etapa 7: recta x = a*y + b por mínimos cuadrados, ponderada por longitud.

    Se ajusta x en función de y para no tener problemas con líneas casi verticales.
    """
    if not segmentos:
        return None
    xs, ys, pesos = [], [], []
    for x1, y1, x2, y2 in segmentos:
        longitud = np.hypot(x2 - x1, y2 - y1)
        xs += [x1, x2]
        ys += [y1, y2]
        pesos += [longitud, longitud]
    coef = np.polyfit(ys, xs, deg=1, w=pesos)
    return np.array([np.polyval(coef, y_inf), y_inf, np.polyval(coef, y_sup), y_sup], dtype=float)


def suavizar(actual, previa):
    """Promedio exponencial entre frames; si no hay detección se mantiene la previa."""
    if actual is None:
        return previa
    if previa is None:
        return actual
    return ALPHA_SUAVIZADO * actual + (1 - ALPHA_SUAVIZADO) * previa


def dibujar_carril(frame, linea_izq, linea_der):
    """Etapa 8: dibuja las líneas en azul opaco (sin mezclar con la pintura)."""
    salida = frame.copy()
    for linea in (linea_izq, linea_der):
        if linea is not None:
            x1, y1, x2, y2 = np.round(linea).astype(int)
            cv2.line(salida, (x1, y1), (x2, y2), AZUL, GROSOR_LINEA, cv2.LINE_AA)
    return salida


def procesar_frame(frame, prev_izq, prev_der):
    h, w = frame.shape[:2]
    y_inf, y_sup = h, int(h * Y_SUPERIOR_LINEAS)

    mascara, gris_suav = mascara_color(frame)
    bordes = cv2.Canny(gris_suav, CANNY_UMBRAL_BAJO, CANNY_UMBRAL_ALTO)
    bordes_roi, vertices = aplicar_roi(bordes)
    segmentos = detectar_segmentos(bordes_roi)
    seg_izq, seg_der = clasificar_segmentos(segmentos, w)

    actual_izq = ajustar_linea(seg_izq, y_inf, y_sup)
    actual_der = ajustar_linea(seg_der, y_inf, y_sup)
    linea_izq = suavizar(actual_izq, prev_izq)
    linea_der = suavizar(actual_der, prev_der)

    resultado = dibujar_carril(frame, linea_izq, linea_der)

    # Imagen de diagnóstico: ROI en amarillo, segmentos izq en verde, der en naranja
    img_hough = frame.copy()
    cv2.polylines(img_hough, vertices, True, (0, 255, 255), 2)
    for x1, y1, x2, y2 in seg_izq:
        cv2.line(img_hough, (x1, y1), (x2, y2), (0, 255, 0), 3)
    for x1, y1, x2, y2 in seg_der:
        cv2.line(img_hough, (x1, y1), (x2, y2), (0, 165, 255), 3)

    etapas = {
        "1_mascara_color": mascara,
        "2_canny": bordes,
        "3_canny_roi": bordes_roi,
        "4_hough": img_hough,
        "5_resultado": resultado,
    }
    info = {
        "n_segmentos": len(segmentos),
        "det_izq": actual_izq is not None,   # detección REAL en este frame
        "det_der": actual_der is not None,
    }
    return resultado, etapas, linea_izq, linea_der, info


# -----------------------------------------------------------------------------
# Visualización e informe
# -----------------------------------------------------------------------------
def a_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def panel_etapas(etapas, w, h):
    """Grilla 2x2 con las etapas principales, para mostrar en pantalla."""
    w2, h2 = w // 2, h // 2
    titulos = [
        ("1_mascara_color", "1. Mascara de color (HLS)"),
        ("3_canny_roi", "2. Canny + ROI"),
        ("4_hough", "3. HoughLinesP (izq verde / der naranja)"),
        ("5_resultado", "4. Carril detectado"),
    ]
    celdas = []
    for clave, titulo in titulos:
        celda = cv2.resize(a_bgr(etapas[clave]), (w2, h2))
        cv2.putText(celda, titulo, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        celdas.append(celda)
    return np.vstack((np.hstack(celdas[:2]), np.hstack(celdas[2:])))


def guardar_etapas(etapas, nombre_video, n_frame):
    os.makedirs(CARPETA_ETAPAS, exist_ok=True)
    base = os.path.splitext(os.path.basename(nombre_video))[0]
    for clave, img in etapas.items():
        cv2.imwrite(os.path.join(CARPETA_ETAPAS, f"{base}_f{n_frame:03d}_{clave}.png"), img)


def formato_linea(linea):
    if linea is None:
        return "sin detectar"
    x1, y1, x2, y2 = np.round(linea).astype(int)
    return f"({x1},{y1})->({x2},{y2})"


def procesar_video(entrada, salida, mostrar):
    if not os.path.exists(entrada):
        print(f"[ERROR] No se encontró {entrada}")
        return

    cap = cv2.VideoCapture(entrada)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("=" * 70)
    print(f"Video de entrada : {entrada}  ({w}x{h} px, {fps:.0f} FPS, {total} frames)")
    print(f"Video de salida  : {salida}")
    print("-" * 70)

    out = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Frames de los que se guardan capturas de todas las etapas (para el informe)
    frames_captura = {1, total // 3, 2 * total // 3}

    prev_izq = prev_der = None
    n = det_izq = det_der = det_ambas = seg_total = 0
    interrumpido = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1

        resultado, etapas, prev_izq, prev_der, info = procesar_frame(frame, prev_izq, prev_der)
        seg_total += info["n_segmentos"]
        det_izq += info["det_izq"]
        det_der += info["det_der"]
        det_ambas += info["det_izq"] and info["det_der"]

        if n in frames_captura:
            guardar_etapas(etapas, entrada, n)

        if n == 1 or n % 50 == 0 or n == total:
            print(f"[Frame {n:3d}/{total}] segmentos Hough: {info['n_segmentos']:2d} | "
                  f"izq: {formato_linea(prev_izq)} | der: {formato_linea(prev_der)}")

        out.write(resultado)

        if mostrar:
            cv2.imshow(f"Etapas - {entrada}", panel_etapas(etapas, w, h))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[AVISO] Interrumpido por el usuario.")
                interrumpido = True
                break

    cap.release()
    out.release()
    if mostrar:
        cv2.destroyAllWindows()

    n = max(n, 1)
    print("-" * 70)
    print(f"Resumen {entrada}:")
    print(f"  Frames procesados                    : {n}")
    print(f"  Segmentos Hough promedio por frame   : {seg_total / n:.1f}")
    print(f"  Línea izquierda detectada en el frame: {det_izq}/{n} ({100 * det_izq / n:.1f}%)")
    print(f"  Línea derecha detectada en el frame  : {det_der}/{n} ({100 * det_der / n:.1f}%)")
    print(f"  Ambas líneas detectadas en el frame  : {det_ambas}/{n} ({100 * det_ambas / n:.1f}%)")
    print("  (en los frames sin detección se dibuja la última línea conocida)")
    print(f"  Capturas de etapas en                : {CARPETA_ETAPAS}/")
    print(f"  Video guardado                       : {salida}")
    print("=" * 70 + "\n")
    return interrumpido


def main():
    parser = argparse.ArgumentParser(description="TP3 PDI - Detección de carril")
    parser.add_argument("--sin-ventana", action="store_true",
                        help="no mostrar ventanas (útil en entornos sin pantalla)")
    args = parser.parse_args()

    for entrada, salida in VIDEOS:
        if procesar_video(entrada, salida, mostrar=not args.sin_ventana):
            break


if __name__ == "__main__":
    main()
