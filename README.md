# Sistema ANPR por Consola — Detección de Vehículos y Placas Colombianas

Este repositorio contiene el código fuente de mi trabajo de grado para el Politécnico Grancolombiano.

El objetivo de este proyecto fue construir un sistema desde la línea de comandos (CLI) en Python capaz de detectar vehículos y leer placas colombianas ("ABC123") a partir de videos locales (.mp4), pero pensado para correr en un computador normal usando solo CPU, sin necesidad de tener una tarjeta gráfica dedicada (GPU) ni interfaces pesadas.

- **Autora:** Sharick Natalia Mahecha García
- **Tutor:** Carlos David Seligmann Trujillo

## ¿Cómo funciona el sistema?

Para que el código fuera ordenado y fácil de mantener, dividí todo el proceso en tres archivos principales dentro de `sistema_anpr/`:

1. `main.py` (Consola y control general): Aquí configuré `argparse` para poder pasarle el video y los parámetros directo desde la terminal. También se encarga de tomar solo ciertos fotogramas para no saturar el procesador, unificar lecturas repetidas usando la distancia de Hamming (máximo 1 carácter de diferencia en ventanas de 5 segundos) y sacar los reportes en consola y en archivos CSV.
2. `detector.py` (Video y detección en cascada): Usa OpenCV para leer el video y luego aplica dos modelos de YOLOv8 Nano sobre PyTorch CPU uno detrás del otro:
   - Primero, `yolov8n.pt` busca únicamente vehículos (Auto, Moto, Bus y Camión).
   - Después, `placas_yolov8n.pt` busca la placa solo dentro de cada vehículo encontrado, descartando recortes muy pequeños (< 28×10 px) y dejando un pequeño margen de 4 px alrededor.
3. `ocr.py` (Mejora de imagen y lectura): Toma el recorte de la placa y lo limpia con OpenCV (reescalado, escala de grises, filtro bilateral y CLAHE para mejorar el contraste). Luego EasyOCR lee los caracteres (`A–Z`, `0–9`), ignora el nombre del municipio que aparece abajo, valida que cumpla el formato colombiano y descarta cualquier lectura con menos del 50 % de confianza.

## Organización de la carpeta

```text
sistema_anpr/
├── main.py                # Ejecución por consola, muestreo, Hamming y reportes
├── detector.py            # Lectura de video (OpenCV) y detección en cascada (YOLOv8)
├── ocr.py                 # Limpieza de recortes (CLAHE) y lectura con EasyOCR
├── modelos/               # Pesos yolov8n.pt y placas_yolov8n.pt
├── videos/                # Aquí van los videos .mp4 (ignorados en Git por peso)
├── resultados/            # Reportes CSV, recortes de placas y video anotado
├── requirements.txt       # Librerías necesarias del proyecto
├── .gitignore             # Evita subir .venv/, archivos temporales y videos .mp4
└── README.md              # Este archivo
```

## Cómo instalarlo y ejecutarlo

Todo el proyecto lo probé en Windows (PowerShell) usando Python 3.11.9 en un portátil con procesador AMD Ryzen 5 (sin GPU).

```powershell
# 1. Clonar este repositorio
git clone [https://github.com/Nat0devp/Sistema-anpr-placas.git]
cd Sistema-anpr-placas

# 2. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar las dependencias
pip install -r requirements.txt
```

## Comandos básicos de uso

```powershell
# Corrida normal (genera los CSV, los recortes y el video anotado)
python main.py --video videos/IMG_5248.mp4

# Modo consola estricto (más rápido porque no guarda el video .mp4 de salida)
python main.py --video videos/IMG_5248.mp4 --sin-video

# Prueba rápida de los primeros 15 segundos viendo la ventana en vivo
python main.py --video videos/IMG_5248.mp4 --max-segundos 15 --mostrar
```

## Resultados principales de las pruebas

Para validar el sistema utilicé el video diurno `IMG_5248.mp4` (1080×1920 px, 119.95 FPS, 59.56 s) y comparé manualmente lo que arrojó el programa contra las 14 placas reales legibles del video:

- Detección de vehículos: ubicó los 14 de 14 vehículos con placa legible (`100 %`).
- Lectura exacta de placa completa: 11 de 14 vehículos únicos (`78.6 %`).
- Exactitud por carácter: 94.0 % (`79/84` caracteres correctos, sin ningún error en los números).
- Vehículos con 3 o más lecturas: 10 de 10 leídos de forma exacta (`100 %`).
- Consolidación (Hamming): redujo los duplicados en un 21.1 % (pasó de 19 a 15 registros).
- Tiempo en CPU: la IA promedió `407.6 ms` por fotograma. Al correrlo con `--sin-video`, terminó en `246.80 s` frente a `271.69 s` generando el video anotado (ahorro del 9.2 %).

## Video de resultado
LINK: (https://poligran-my.sharepoint.com/:v:/r/personal/smahechagarcia_poligran_edu_co/_layouts/15/stream.aspx?id=%2Fpersonal%2Fsmahechagarcia_poligran_edu_co%2FDocuments%2FIMG_5248_anpr.mp4&share=cQrK3Zw0e5KpTrWbYmHkOAv0EgUDqqGr_JqsbY7r1en4fxMLSA&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0)