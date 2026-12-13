import os
import re
import time
import cv2
import numpy as np
import easyocr

# Reglas oficiales de placas colombianas estándar
PATRON_CARRO = re.compile(r"^[A-Z]{3}[0-9]{3}$")
PATRON_MOTO = re.compile(r"^[A-Z]{3}[0-9]{2}[A-Z]$")

# Mapas de corrección conservadora según posición (letra vs. número)
CORRECCION_A_LETRA = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

CORRECCION_A_NUMERO = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "B": "8",
}

CARACTERES_PERMITIDOS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def preprocesar_placa(recorte_bgr: np.ndarray) -> np.ndarray:
    """
    Mejora la nitidez y el contraste de una placa recortada usando OpenCV:
    1) Reescalado bicúbico si es pequeña.
    2) Conversión a escala de grises.
    3) Filtro bilateral para reducir ruido preservando bordes de caracteres.
    4) Ecualización adaptativa de histograma (CLAHE) para mejorar contraste.
    """
    alto, ancho = recorte_bgr.shape[:2]

    # Ampliar placas pequeñas para facilitar la lectura de EasyOCR
    if ancho < 260:
        escala = 260.0 / max(1, ancho)
        recorte_bgr = cv2.resize(
            recorte_bgr,
            (int(ancho * escala), int(alto * escala)),
            interpolation=cv2.INTER_CUBIC,
        )

    gris = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY)
    sin_ruido = cv2.bilateralFilter(gris, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    mejorada = clahe.apply(sin_ruido)
    return mejorada


def _ajustar_formato(candidato: str, es_moto: bool) -> str:
    """Aplica correcciones de caracteres según la plantilla de carro o moto."""
    chars = list(candidato)
    # Posiciones 0, 1 y 2 siempre son letras en placas estándar de Colombia
    for i in (0, 1, 2):
        chars[i] = CORRECCION_A_LETRA.get(chars[i], chars[i])

    # Posiciones 3 y 4 siempre son números
    for i in (3, 4):
        chars[i] = CORRECCION_A_NUMERO.get(chars[i], chars[i])

    # Posición 5: letra en motos, número en carros/buses/camiones
    if es_moto:
        chars[5] = CORRECCION_A_LETRA.get(chars[5], chars[5])
    else:
        chars[5] = CORRECCION_A_NUMERO.get(chars[5], chars[5])

    return "".join(chars)


def normalizar_placa_colombiana(texto_crudo: str, tipo_vehiculo: str = "Auto"):
    """
    Limpia el texto OCR y valida si corresponde a una placa colombiana de 6 caracteres.
    Retorna (placa_limpia, es_valida, tipo_formato).
    """
    limpio = re.sub(r"[^A-Z0-9]", "", texto_crudo.upper())
    if len(limpio) < 6:
        return limpio, False, "Invalida"

    # Si el OCR pegó caracteres extra, evaluamos ventanas consecutivas de 6 caracteres
    candidatos = [limpio[i : i + 6] for i in range(len(limpio) - 5)]
    es_moto_preferido = tipo_vehiculo.lower() == "moto"
    orden_pruebas = [True, False] if es_moto_preferido else [False, True]

    # 1) Primero buscar coincidencia exacta sin correcciones
    for cand in candidatos:
        for probar_moto in orden_pruebas:
            patron = PATRON_MOTO if probar_moto else PATRON_CARRO
            if patron.match(cand):
                etiqueta = "Moto" if probar_moto else "Vehiculo"
                return cand, True, etiqueta

    # 2) Luego aplicar corrección posicional (ej. O->0, 8->B)
    for cand in candidatos:
        for probar_moto in orden_pruebas:
            corregido = _ajustar_formato(cand, es_moto=probar_moto)
            patron = PATRON_MOTO if probar_moto else PATRON_CARRO
            if patron.match(corregido):
                etiqueta = "Moto" if probar_moto else "Vehiculo"
                return corregido, True, etiqueta

    return limpio[:6], False, "Invalida"


class LectorPlacasOCR:
    """Motor de lectura de placas basado en OpenCV + EasyOCR en CPU."""

    def __init__(self, idiomas=None):
        if idiomas is None:
            idiomas = ["en"]
        self.reader = easyocr.Reader(idiomas, gpu=False, verbose=False)

    def _filtrar_y_unir_bloques(self, detecciones, alto_img: int, ancho_img: int):
        """
        Filtra el texto pequeño del municipio en la parte inferior y ordena
        los bloques principales de lectura.
        """
        bloques = []
        for bbox, texto, conf in detecciones:
            limpio = re.sub(r"[^A-Z0-9]", "", texto.upper())
            if not limpio:
                continue
            ys = [p[1] for p in bbox]
            xs = [p[0] for p in bbox]
            h_box = max(ys) - min(ys)
            x_centro = sum(xs) / 4.0
            y_centro = sum(ys) / 4.0
            bloques.append({
                "texto": limpio,
                "conf": float(conf),
                "h": h_box,
                "x": x_centro,
                "y": y_centro,
            })

        if not bloques:
            return "", 0.0

        # Conservar solo los bloques con altura similar a los caracteres principales
        h_max = max(b["h"] for b in bloques)
        principales = [b for b in bloques if b["h"] >= h_max * 0.45]

        # En placas anchas (carros), ordenar de izquierda a derecha; en placas cuadradas (motos), por fila
        relacion_aspecto = ancho_img / max(1, alto_img)
        if relacion_aspecto >= 1.45:
            principales.sort(key=lambda b: b["x"])
        else:
            principales.sort(key=lambda b: (round(b["y"] / max(1.0, h_max * 0.7)), b["x"]))

        texto_unido = "".join(b["texto"] for b in principales)
        conf_promedio = sum(b["conf"] for b in principales) / len(principales)
        return texto_unido, round(conf_promedio, 3)

    def leer_placa(self, recorte_bgr: np.ndarray, tipo_vehiculo: str = "Auto"):
        """
        Preprocesa el recorte de placa, ejecuta EasyOCR y valida el formato colombiano.
        """
        procesada = preprocesar_placa(recorte_bgr)
        alto_p, ancho_p = procesada.shape[:2]

        detecciones = self.reader.readtext(
            procesada,
            allowlist=CARACTERES_PERMITIDOS,
            detail=1,
            paragraph=False,
        )

        texto_crudo, conf = self._filtrar_y_unir_bloques(detecciones, alto_p, ancho_p)
        placa, valida, formato = normalizar_placa_colombiana(texto_crudo, tipo_vehiculo)

        # Segundo intento sobre la imagen original ampliada si el preprocesado no logró lectura válida
        if not valida:
            ampliada = cv2.resize(
                recorte_bgr, (ancho_p, alto_p), interpolation=cv2.INTER_CUBIC
            )
            det_alt = self.reader.readtext(
                ampliada,
                allowlist=CARACTERES_PERMITIDOS,
                detail=1,
                paragraph=False,
            )
            txt_alt, conf_alt = self._filtrar_y_unir_bloques(det_alt, alto_p, ancho_p)
            placa_alt, valida_alt, fmt_alt = normalizar_placa_colombiana(txt_alt, tipo_vehiculo)
            if valida_alt or (not texto_crudo and txt_alt):
                texto_crudo, conf = txt_alt, conf_alt
                placa, valida, formato = placa_alt, valida_alt, fmt_alt

        return {
            "placa": placa,
            "texto_crudo": texto_crudo,
            "confianza": conf,
            "valida": valida,
            "formato": formato,
            "imagen_preprocesada": procesada,
        }


if __name__ == "__main__":
    ruta_imagen = os.path.join("resultados", "prueba_placa_1.jpg")
    if not os.path.isfile(ruta_imagen):
        raise SystemExit("No se encontró resultados/prueba_placa_1.jpg. Ejecuta primero python detector.py")

    print(f"=== PRUEBA RAPIDA DE OCR SOBRE: {ruta_imagen} ===")
    print("Cargando EasyOCR en CPU (la primera vez puede tardar ~20-40s descargando pesos)...")

    inicio_carga = time.perf_counter()
    lector = LectorPlacasOCR()
    print(f"EasyOCR listo en {time.perf_counter() - inicio_carga:.2f}s")

    recorte = cv2.imread(ruta_imagen)
    inicio_ocr = time.perf_counter()
    resultado = lector.leer_placa(recorte, tipo_vehiculo="Auto")
    ms_ocr = (time.perf_counter() - inicio_ocr) * 1000

    # Guardar comparativa antes vs. después del preprocesamiento (evidencia para el Objetivo 2)
    proc_bgr = cv2.cvtColor(resultado["imagen_preprocesada"], cv2.COLOR_GRAY2BGR)
    orig_resized = cv2.resize(
        recorte, (proc_bgr.shape[1], proc_bgr.shape[0]), interpolation=cv2.INTER_CUBIC
    )
    comparativa = np.hstack([orig_resized, proc_bgr])
    cv2.imwrite("resultados/prueba_placa_comparativa_ocr.jpg", comparativa)

    print(f"Tiempo de lectura OCR: {ms_ocr:.1f} ms")
    print(f"Texto crudo:           {resultado['texto_crudo']}")
    print(f"Placa validada:        {resultado['placa']} | Valida: {resultado['valida']} | Formato: {resultado['formato']}")
    print(f"Confianza promedio:    {resultado['confianza']:.3f}")
    print("Comparativa guardada en: resultados/prueba_placa_comparativa_ocr.jpg")