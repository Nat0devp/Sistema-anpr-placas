import os
import time
import cv2
from ultralytics import YOLO

# Clases de vehículos según el estándar COCO usado por YOLOv8n
CLASES_VEHICULOS = {
    2: "Auto",
    3: "Moto",
    5: "Bus",
    7: "Camion",
}


def abrir_video(ruta_video: str):
    """Abre un video con OpenCV y retorna el objeto VideoCapture y sus metadatos."""
    if not os.path.isfile(ruta_video):
        raise FileNotFoundError(f"No se encontró el archivo de video: {ruta_video}")

    captura = cv2.VideoCapture(ruta_video)
    if not captura.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir el video: {ruta_video}")

    fps = captura.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    total_frames = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    metadatos = {
        "ancho": int(captura.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "alto": int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": fps,
        "total_frames": total_frames,
        "duracion_seg": round(total_frames / fps, 2) if total_frames > 0 else 0.0,
    }
    return captura, metadatos


class DetectorVehiculosPlacas:
    """Detector en cascada con PyTorch + YOLOv8: primero vehículos, luego placas."""

    def __init__(
        self,
        ruta_modelo_vehiculos: str = "modelos/yolov8n.pt",
        ruta_modelo_placas: str = "modelos/placas_yolov8n.pt",
        conf_vehiculo: float = 0.35,
        conf_placa: float = 0.25,
    ):
        if not os.path.isfile(ruta_modelo_vehiculos):
            raise FileNotFoundError(f"Falta el modelo de vehículos: {ruta_modelo_vehiculos}")
        if not os.path.isfile(ruta_modelo_placas):
            raise FileNotFoundError(f"Falta el modelo de placas: {ruta_modelo_placas}")

        self.conf_vehiculo = conf_vehiculo
        self.conf_placa = conf_placa
        self.modelo_vehiculos = YOLO(ruta_modelo_vehiculos)
        self.modelo_placas = YOLO(ruta_modelo_placas)

    def detectar_fotograma(self, frame):
        """
        Detecta vehículos y realiza sub-búsqueda de placas dentro de cada vehículo.
        Retorna listas de diccionarios con coordenadas exactas y recortes en alta definición.
        """
        alto_img, ancho_img = frame.shape[:2]
        vehiculos_detectados = []
        placas_detectadas = []

        # Etapa 1: localizar vehículos en el fotograma
        resultados_v = self.modelo_vehiculos.predict(
            source=frame,
            imgsz=640,
            conf=self.conf_vehiculo,
            classes=list(CLASES_VEHICULOS.keys()),
            device="cpu",
            verbose=False,
        )[0]

        for caja in resultados_v.boxes:
            vx1, vy1, vx2, vy2 = map(int, caja.xyxy[0].tolist())
            vx1 = max(0, min(ancho_img - 1, vx1))
            vy1 = max(0, min(alto_img - 1, vy1))
            vx2 = max(0, min(ancho_img, vx2))
            vy2 = max(0, min(alto_img, vy2))

            if (vx2 - vx1) < 40 or (vy2 - vy1) < 40:
                continue

            clase_id = int(caja.cls[0])
            tipo_vehiculo = CLASES_VEHICULOS.get(clase_id, "Vehiculo")
            conf_v = float(caja.conf[0])

            vehiculos_detectados.append({
                "bbox": (vx1, vy1, vx2, vy2),
                "tipo": tipo_vehiculo,
                "confianza": round(conf_v, 3),
            })

            # Etapa 2: sub-búsqueda de placa dentro del recorte del vehículo
            recorte_vehiculo = frame[vy1:vy2, vx1:vx2]
            if recorte_vehiculo.size == 0:
                continue

            resultados_p = self.modelo_placas.predict(
                source=recorte_vehiculo,
                imgsz=320,
                conf=self.conf_placa,
                device="cpu",
                verbose=False,
            )[0]

            for caja_p in resultados_p.boxes:
                rx1, ry1, rx2, ry2 = map(int, caja_p.xyxy[0].tolist())

                # Convertir coordenadas relativas del vehículo a coordenadas globales del frame
                px1 = max(0, vx1 + rx1)
                py1 = max(0, vy1 + ry1)
                px2 = min(ancho_img, vx1 + rx2)
                py2 = min(alto_img, vy1 + ry2)

                ancho_p = px2 - px1
                alto_p = py2 - py1

                # Descartar placas demasiado pequeñas para una lectura OCR confiable
                if ancho_p < 28 or alto_p < 10:
                    continue

                # Pequeño margen (4 px) para no cortar caracteres en los bordes al leer con OCR
                mx1 = max(0, px1 - 4)
                my1 = max(0, py1 - 4)
                mx2 = min(ancho_img, px2 + 4)
                my2 = min(alto_img, py2 + 4)
                recorte_placa = frame[my1:my2, mx1:mx2].copy()

                if recorte_placa.size == 0:
                    continue

                placas_detectadas.append({
                    "bbox": (px1, py1, px2, py2),
                    "confianza": round(float(caja_p.conf[0]), 3),
                    "tipo_vehiculo": tipo_vehiculo,
                    "recorte": recorte_placa,
                })

        return {
            "vehiculos": vehiculos_detectados,
            "placas": placas_detectadas,
        }


if __name__ == "__main__":
    # Autoprueba rápida sobre los primeros 150 frames del primer video en videos/
    os.makedirs("resultados", exist_ok=True)
    archivos_mp4 = sorted(f for f in os.listdir("videos") if f.lower().endswith(".mp4"))
    if not archivos_mp4:
        raise SystemExit("No hay archivos .mp4 dentro de la carpeta videos/.")

    ruta_prueba = os.path.join("videos", archivos_mp4[0])
    print(f"=== PRUEBA RAPIDA DE DETECTOR SOBRE: {ruta_prueba} ===")

    cap, meta = abrir_video(ruta_prueba)
    print(
        f"Metadatos -> Resolucion: {meta['ancho']}x{meta['alto']} | "
        f"FPS: {meta['fps']:.2f} | Frames: {meta['total_frames']} | "
        f"Duracion: {meta['duracion_seg']}s"
    )

    detector = DetectorVehiculosPlacas()
    frames_analizados = 0
    total_vehiculos = 0
    total_placas = 0
    captura_guardada = False
    inicio = time.perf_counter()

    for idx in range(150):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 5 != 0:
            continue

        det = detector.detectar_fotograma(frame)
        frames_analizados += 1
        total_vehiculos += len(det["vehiculos"])
        total_placas += len(det["placas"])

        # Guardar 1 captura de evidencia apenas detecte al menos una placa
        if det["placas"] and not captura_guardada:
            vista = frame.copy()
            for v in det["vehiculos"]:
                x1, y1, x2, y2 = v["bbox"]
                cv2.rectangle(vista, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    vista,
                    f"{v['tipo']} {v['confianza']:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 0),
                    2,
                )
            for i, p in enumerate(det["placas"]):
                px1, py1, px2, py2 = p["bbox"]
                cv2.rectangle(vista, (px1, py1), (px2, py2), (0, 215, 255), 3)
                cv2.imwrite(f"resultados/prueba_placa_{i + 1}.jpg", p["recorte"])

            cv2.imwrite("resultados/prueba_frame_detectado.jpg", vista)
            captura_guardada = True

    cap.release()
    tiempo_total = time.perf_counter() - inicio
    ms_por_frame = (tiempo_total / frames_analizados * 1000) if frames_analizados else 0

    print(f"Frames analizados: {frames_analizados} en {tiempo_total:.2f}s ({ms_por_frame:.1f} ms/frame)")
    print(f"Detecciones acumuladas -> Vehiculos: {total_vehiculos} | Placas: {total_placas}")
    if captura_guardada:
        print("Evidencia guardada en resultados/prueba_frame_detectado.jpg y resultados/prueba_placa_1.jpg")
    else:
        print("Aviso: no se detectaron placas en los primeros 150 frames (revisar umbral o escena inicial).")