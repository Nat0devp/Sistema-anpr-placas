import argparse
import csv
import os
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import cv2
from detector import DetectorVehiculosPlacas, abrir_video
from ocr import LectorPlacasOCR
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def fmt_placa(placa: str) -> str:
    return f"{placa[:3]}-{placa[3:]}" if len(placa) == 6 else placa


def hamming(a: str, b: str) -> int:
    return sum(c1 != c2 for c1, c2 in zip(a, b)) if len(a) == len(b) else 99


def texto(img, txt: str, pos, escala: float = 0.52, color=(255, 255, 255), grosor: int = 1):
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def ruta_video_libre(ruta_base: str) -> str:
    """Evita fallos silenciosos si el .mp4 anterior está abierto en un reproductor."""
    base, ext = os.path.splitext(ruta_base)
    for i in range(1, 50):
        cand = ruta_base if i == 1 else f"{base}_{i}{ext}"
        if not os.path.exists(cand):
            if i > 1:
                print(f"Aviso: '{ruta_base}' en uso. Se guardara en '{cand}'.")
            return cand
        try:
            os.remove(cand)
            if i > 1:
                print(f"Aviso: '{ruta_base}' en uso. Se guardara en '{cand}'.")
            return cand
        except OSError:
            continue
    raise RuntimeError(f"No se pudo obtener una ruta libre para '{ruta_base}'.")


def guardar_evidencia(carpeta: str, placa: str, recorte, preproc):
    cv2.imwrite(os.path.join(carpeta, f"{placa}_recorte.jpg"), recorte)
    cv2.imwrite(os.path.join(carpeta, f"{placa}_preprocesada.jpg"), preproc)


def registrar_en_grupos(grupos, item, seg: float, frame_idx: int, carpeta_ev: str, ventana: float = 5.0):
    """Agrupa lecturas del mismo vehículo (Hamming <= 1 en ventana corta) y elige por consenso."""
    placa, conf = item["placa"], item["confianza"]
    grupo = next((g for g in grupos if placa in g["variantes"]), None)
    hubo_fusion = False

    if grupo is None:
        for g in reversed(grupos):
            if (seg - g["ultimo_seg"]) <= ventana and min(hamming(placa, v) for v in g["variantes"]) <= 1:
                grupo, hubo_fusion = g, True
                break

    if grupo is None:
        grupos.append({
            "placa_principal": placa, "formato": item["formato"], "tipo_vehiculo": item["tipo_vehiculo"],
            "variantes": {placa: {"lecturas": 1, "conf_suma": conf, "conf_max": conf,
                                  "formato": item["formato"], "tipo_vehiculo": item["tipo_vehiculo"]}},
            "lecturas_totales": 1, "conf_max": conf, "conf_suma": conf,
            "primer_seg": round(seg, 2), "ultimo_seg": round(seg, 2), "mejor_conf_guardada": conf,
        })
        guardar_evidencia(carpeta_ev, placa, item["recorte"], item["preprocesada"])
        print(f"[{seg:6.2f}s | Frame {frame_idx:5d}] NUEVA PLACA -> {fmt_placa(placa)} | "
              f"{item['tipo_vehiculo']} ({item['formato']}) | Conf OCR: {conf * 100:5.1f}%")
        return placa, False

    anterior = grupo["placa_principal"]
    var = grupo["variantes"].setdefault(placa, {
        "lecturas": 0, "conf_suma": 0.0, "conf_max": 0.0,
        "formato": item["formato"], "tipo_vehiculo": item["tipo_vehiculo"],
    })
    var["lecturas"] += 1
    var["conf_suma"] += conf
    var["conf_max"] = max(var["conf_max"], conf)

    grupo["lecturas_totales"] += 1
    grupo["conf_suma"] += conf
    grupo["ultimo_seg"] = round(seg, 2)

    ganadora, datos_g = max(grupo["variantes"].items(), key=lambda kv: (kv[1]["conf_suma"], kv[1]["conf_max"]))
    grupo.update({
        "placa_principal": ganadora, "formato": datos_g["formato"],
        "tipo_vehiculo": datos_g["tipo_vehiculo"], "conf_max": datos_g["conf_max"],
    })

    if ganadora != anterior:
        print(f"[{seg:6.2f}s | Frame {frame_idx:5d}] CONSOLIDACION -> "
              f"{fmt_placa(anterior)} actualizada a {fmt_placa(ganadora)} (mayor consenso)")

    if placa == ganadora and conf > grupo["mejor_conf_guardada"]:
        grupo["mejor_conf_guardada"] = conf
        guardar_evidencia(carpeta_ev, ganadora, item["recorte"], item["preprocesada"])

    return ganadora, hubo_fusion


def dibujar_panel(frame, panel: dict, grupos: list):
    """Dibuja la tarjeta superior con miniatura de la placa analizada y resultado."""
    pw, ph, x0, y0 = min(500, frame.shape[1] - 40), 205, 20, 20
    capa = frame.copy()
    cv2.rectangle(capa, (x0, y0), (x0 + pw, y0 + ph), (20, 22, 28), -1)
    cv2.addWeighted(capa, 0.78, frame, 0.22, 0, frame)

    estilos = {
        "RECONOCIDA": ((40, 180, 75), "ANPR | PLACA RECONOCIDA", (15, 15, 15)),
        "ANALIZANDO": ((0, 185, 255), "ANPR | ANALIZANDO PLACA...", (15, 15, 15)),
        "ESPERANDO":  ((110, 120, 135), "ANPR | MONITOREANDO VIDEO", (245, 245, 245)),
    }
    estado = panel.get("estado", "ESPERANDO")
    color_b, titulo, color_t = estilos.get(estado, estilos["ESPERANDO"])

    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + 34), color_b, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), color_b, 2)
    texto(frame, titulo, (x0 + 12, y0 + 24), 0.65, color_t, 2)

    tx, ty, tw, th = x0 + 14, y0 + 48, 175, 86
    cv2.rectangle(frame, (tx - 2, ty - 2), (tx + tw + 2, ty + th + 2), color_b, 2)
    recorte = panel.get("recorte")
    if recorte is not None and recorte.size > 0:
        frame[ty : ty + th, tx : tx + tw] = cv2.resize(recorte, (tw, th), interpolation=cv2.INTER_CUBIC)
    else:
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (40, 44, 52), -1)
        texto(frame, "Sin placa", (tx + 36, ty + 49), 0.6, (170, 175, 185))

    ix = tx + tw + 18
    color_p = (255, 255, 255) if estado == "RECONOCIDA" else (0, 215, 255)
    texto(frame, "RESULTADO:", (ix, y0 + 66), 0.52, (185, 195, 205))
    texto(frame, panel.get("placa", "---"), (ix, y0 + 104), 1.15, color_p, 3)
    texto(frame, f"Tipo: {panel.get('tipo_vehiculo', '-')} ({panel.get('formato', '-')})", (ix, y0 + 128), 0.5, (210, 215, 220))
    texto(frame, f"Confianza OCR: {panel.get('confianza', 0.0) * 100:.1f}%", (ix, y0 + 148), 0.5, (210, 215, 220))

    recientes = [fmt_placa(g["placa_principal"]) for g in grupos[-4:]]
    cv2.line(frame, (x0 + 12, y0 + 166), (x0 + pw - 12, y0 + 166), (75, 82, 95), 1)
    texto(frame, f"Unicas ({len(grupos)}): {', '.join(recientes) if recientes else 'Ninguna'}", (x0 + 14, y0 + 190), 0.52, (235, 240, 245))


def dibujar_detecciones(frame, vehiculos: list, placas: list):
    for v in vehiculos:
        x1, y1, x2, y2 = v["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 185, 70), 2)
        texto(frame, f"{v['tipo']} {v['confianza']:.2f}", (x1, max(24, y1 - 8)), 0.6, (40, 220, 85), 2)

    for p in placas:
        x1, y1, x2, y2 = p["bbox"]
        color = (0, 230, 118) if p["confirmada"] else (0, 200, 255)
        etq = f"{fmt_placa(p['placa'])} ({p['confianza'] * 100:.0f}%)" if p["confirmada"] else "Analizando..."
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        (tw, th), _ = cv2.getTextSize(etq, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 12)), (x1 + tw + 12, y1), color, -1)
        texto(frame, etq, (x1 + 6, y1 - 6), 0.72, (15, 15, 15), 2)


def exportar_reportes(ruta_eventos: str, ruta_resumen: str, eventos: list, resumen: list):
    campos_ev = ["frame", "segundo", "placa_leida", "placa_consolidada", "formato",
                 "tipo_vehiculo", "conf_deteccion", "conf_ocr", "texto_crudo"]
    with open(ruta_eventos, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos_ev)
        w.writeheader()
        w.writerows(eventos)

    campos_res = ["placa", "formato", "tipo_vehiculo", "lecturas", "conf_max",
                  "conf_promedio", "primer_seg", "ultimo_seg", "variantes_agrupadas"]
    with open(ruta_resumen, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos_res)
        w.writeheader()
        for g in resumen:
            w.writerow({
                "placa": g["placa_principal"], "formato": g["formato"], "tipo_vehiculo": g["tipo_vehiculo"],
                "lecturas": g["lecturas_totales"], "conf_max": round(g["conf_max"], 3),
                "conf_promedio": round(g["conf_suma"] / g["lecturas_totales"], 3),
                "primer_seg": g["primer_seg"], "ultimo_seg": g["ultimo_seg"],
                "variantes_agrupadas": "; ".join(f"{k} ({v['lecturas']})" for k, v in g["variantes"].items()),
            })


def imprimir_resumen(stats: dict, resumen: list, conf_ocr: float, rutas: dict):
    ms_ia = (stats["tiempo_ia"] / stats["frames_ia"] * 1000) if stats["frames_ia"] else 0.0
    tasa = (stats["validas"] / stats["placas"] * 100.0) if stats["placas"] else 0.0

    print("\n" + "=" * 74)
    print(" RESUMEN DE EJECUCION Y METRICAS DEL SISTEMA")
    print("=" * 74)
    print(f"Frames leidos / analizados con IA: {stats['frames_leidos']} / {stats['frames_ia']}")
    print(f"Tiempo total de proceso:           {stats['tiempo_total']:.2f}s (IA: {ms_ia:.1f} ms/frame analizado)")
    print(f"Vehiculos detectados (acum.):      {stats['vehiculos']}")
    print(f"Placas detectadas (acum.):         {stats['placas']}")
    print(f"Lecturas confirmadas (>= {conf_ocr*100:.0f}%):     {stats['validas']} ({tasa:.1f}% de recortes)")
    print(f"Descartadas por baja confianza:    {stats['baja_conf']}")
    print(f"Variantes duplicadas fusionadas:   {stats['fusiones']}")
    print(f"Placas unicas consolidadas:        {len(resumen)}")
    print("-" * 74)
    if resumen:
        print(f"{'PLACA':<10} {'FORMATO':<10} {'VEHICULO':<9} {'LECT.':<6} {'CONF.MAX':<9} {'VENTANA (s)':<14} {'VARIANTES'}")
        print("-" * 74)
        for g in resumen:
            otros = ", ".join(fmt_placa(k) for k in g["variantes"] if k != g["placa_principal"]) or "-"
            ventana = f"{g['primer_seg']:>4.1f}s-{g['ultimo_seg']:<4.1f}s"
            print(f"{fmt_placa(g['placa_principal']):<10} {g['formato']:<10} {g['tipo_vehiculo']:<9} "
                  f"{g['lecturas_totales']:<6} {g['conf_max']*100:>6.1f}%  {ventana:<14} {otros}")
    else:
        print("No se reconocieron placas validas por encima del umbral configurado.")
    print("=" * 74)
    if rutas.get("video") and os.path.isfile(rutas["video"]):
        tam_mb = os.path.getsize(rutas["video"]) / (1024 * 1024)
        print(f"Video anotado:     {rutas['video']} ({tam_mb:.1f} MB | {stats['dur_salida']:.1f}s)")
    print(f"Reporte resumen:   {rutas['resumen']}\nDetalle eventos:   {rutas['eventos']}\nEvidencias placas: {rutas['evidencias']}")

def construir_argumentos():
    p = argparse.ArgumentParser(description="Sistema CLI ANPR de vehiculos y placas colombianas.")
    p.add_argument("--video", default=os.path.join(BASE_DIR, "videos", "IMG_5248.mp4"),
                   help="Ruta del archivo de video (.mp4). Si se omite, usa IMG_5248.mp4.")
    p.add_argument("--analisis-fps", type=float, default=3.0, help="Analisis IA por segundo (defecto: 3.0).")
    p.add_argument("--conf-vehiculo", type=float, default=0.35, help="Confianza minima vehiculos (defecto: 0.35).")
    p.add_argument("--conf-placa", type=float, default=0.25, help="Confianza minima placas (defecto: 0.25).")
    p.add_argument("--conf-ocr", type=float, default=0.50, help="Confianza minima OCR (defecto: 0.50).")
    p.add_argument("--max-segundos", type=float, default=0.0, help="Limita a los primeros N segundos (0 = todo).")
    p.add_argument("--sin-video", action="store_true", help="Modo consola estricto sin guardar video .mp4.")
    p.add_argument("--mostrar", action="store_true", help="Muestra vista previa en vivo (salir con Q/ESC).")
    p.add_argument("--salida", default=os.path.join(BASE_DIR, "resultados"),
                   help="Carpeta de salida (defecto: resultados).")
    return p.parse_args()

def main():
    args = construir_argumentos()
    os.makedirs(args.salida, exist_ok=True)
    nombre = os.path.splitext(os.path.basename(args.video))[0]
    rutas = {
        "video": None,
        "eventos": os.path.join(args.salida, f"{nombre}_eventos.csv"),
        "resumen": os.path.join(args.salida, f"{nombre}_resumen.csv"),
        "evidencias": os.path.join(args.salida, f"evidencias_{nombre}"),
    }
    os.makedirs(rutas["evidencias"], exist_ok=True)

    print("=" * 74 + "\n SISTEMA CLI DE DETECCION DE VEHICULOS Y PLACAS (ANPR - COLOMBIA)\n" + "=" * 74)
    cap, meta = abrir_video(args.video)
    fps_in, ancho, alto = meta["fps"], meta["ancho"], meta["alto"]
    salto_ia = max(1, int(round(fps_in / max(0.5, args.analisis_fps))))
    salto_vid = max(1, int(round(fps_in / 30.0)))
    fps_out = fps_in / salto_vid
    limite = min(meta["total_frames"], int(args.max_segundos * fps_in)) if args.max_segundos > 0 else meta["total_frames"]
    dur_obj = round(limite / fps_in, 2) if limite > 0 else meta["duracion_seg"]

    print(f"Video entrada:     {args.video}\nResolucion / FPS:  {ancho}x{alto} @ {fps_in:.2f} FPS (Duracion: {meta['duracion_seg']}s)")
    print(f"Frecuencia IA:     1 de cada {salto_ia} frames (~{fps_in / salto_ia:.2f} analisis/seg)")
    print(f"Umbral OCR minimo: {args.conf_ocr*100:.0f}% | Consolidacion temporal: Hamming <= 1 (5s)\n" + "-" * 74)

    t0_carga = time.perf_counter()
    detector = DetectorVehiculosPlacas(
        ruta_modelo_vehiculos=os.path.join(BASE_DIR, "modelos", "yolov8n.pt"),
        ruta_modelo_placas=os.path.join(BASE_DIR, "modelos", "placas_yolov8n.pt"),
        conf_vehiculo=args.conf_vehiculo,
        conf_placa=args.conf_placa,
    )
    lector = LectorPlacasOCR()
    print(f"Modelos cargados en {time.perf_counter() - t0_carga:.2f}s. Iniciando procesamiento...\n")

    escritor = None
    if not args.sin_video:
        rutas["video"] = ruta_video_libre(os.path.join(args.salida, f"{nombre}_anpr.mp4"))
        escritor = cv2.VideoWriter(rutas["video"], cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (ancho, alto))
        if not escritor.isOpened():
            cap.release()
            raise RuntimeError(f"No se pudo abrir VideoWriter para '{rutas['video']}'.")

    eventos, grupos, ult_veh, ult_pla = [], [], [], []
    panel_vacio = {"estado": "ESPERANDO", "placa": "---", "confianza": 0.0, "tipo_vehiculo": "-", "formato": "-", "recorte": None, "ts": -999.0}
    panel = dict(panel_vacio)
    stats = {"frames_leidos": 0, "frames_ia": 0, "vehiculos": 0, "placas": 0,
             "validas": 0, "baja_conf": 0, "fusiones": 0, "tiempo_ia": 0.0, "dur_salida": 0.0}
    frames_escritos, ult_ia_seg, hito_seg = 0, -999.0, 10.0
    inicio = time.perf_counter()

    try:
        while limite <= 0 or stats["frames_leidos"] < limite:
            ok, frame = cap.read()
            if not ok:
                break
            idx = stats["frames_leidos"]
            seg = idx / fps_in

            if idx % salto_ia == 0:
                t_ia = time.perf_counter()
                det = detector.detectar_fotograma(frame)
                stats["frames_ia"] += 1
                stats["vehiculos"] += len(det["vehiculos"])
                stats["placas"] += len(det["placas"])

                evaluadas, mejor_ok, mejor_raw = [], None, None
                for p in det["placas"]:
                    ocr = lector.leer_placa(p["recorte"], tipo_vehiculo=p["tipo_vehiculo"])
                    confirmada = ocr["valida"] and ocr["confianza"] >= args.conf_ocr
                    if ocr["valida"] and not confirmada:
                        stats["baja_conf"] += 1

                    item = {
                        "bbox": p["bbox"], "tipo_vehiculo": p["tipo_vehiculo"], "conf_det": p["confianza"],
                        "placa": ocr["placa"], "texto_crudo": ocr["texto_crudo"], "confianza": ocr["confianza"],
                        "confirmada": confirmada, "formato": ocr["formato"],
                        "recorte": p["recorte"], "preprocesada": ocr["imagen_preprocesada"],
                    }
                    if confirmada:
                        stats["validas"] += 1
                        placa_final, fusion = registrar_en_grupos(grupos, item, seg, idx, rutas["evidencias"])
                        stats["fusiones"] += int(fusion)
                        eventos.append({
                            "frame": idx, "segundo": round(seg, 2), "placa_leida": item["placa"],
                            "placa_consolidada": placa_final, "formato": item["formato"],
                            "tipo_vehiculo": item["tipo_vehiculo"], "conf_deteccion": item["conf_det"],
                            "conf_ocr": item["confianza"], "texto_crudo": item["texto_crudo"],
                        })
                        item["placa"] = placa_final
                        if mejor_ok is None or item["confianza"] > mejor_ok["confianza"]:
                            mejor_ok = item
                    elif mejor_raw is None or item["conf_det"] > mejor_raw["conf_det"]:
                        mejor_raw = item
                    evaluadas.append(item)

                stats["tiempo_ia"] += time.perf_counter() - t_ia
                ult_veh, ult_pla, ult_ia_seg = det["vehiculos"], evaluadas, seg

                if mejor_ok:
                    panel = {"estado": "RECONOCIDA", "placa": fmt_placa(mejor_ok["placa"]), "confianza": mejor_ok["confianza"],
                             "tipo_vehiculo": mejor_ok["tipo_vehiculo"], "formato": mejor_ok["formato"],
                             "recorte": mejor_ok["recorte"], "ts": seg}
                elif mejor_raw:
                    panel = {"estado": "ANALIZANDO", "placa": "Leyendo...", "confianza": mejor_raw["confianza"],
                             "tipo_vehiculo": mejor_raw["tipo_vehiculo"], "formato": "Evaluando",
                             "recorte": mejor_raw["recorte"], "ts": seg}

                if seg >= hito_seg and dur_obj > 0:
                    print(f"  ... Progreso: {seg:5.1f}s / {dur_obj:.1f}s ({min(100.0, seg / dur_obj * 100):5.1f}%) | Vehiculos unicos: {len(grupos)}")
                    hito_seg += 10.0

            if (escritor or args.mostrar) and (idx % salto_vid == 0):
                vista = frame.copy()
                if (seg - ult_ia_seg) <= 0.60:
                    dibujar_detecciones(vista, ult_veh, ult_pla)
                dibujar_panel(vista, panel if (seg - panel["ts"]) <= 2.5 else panel_vacio, grupos)
                if escritor:
                    escritor.write(vista)
                    frames_escritos += 1
                if args.mostrar:
                    esc = min(1.0, 820.0 / alto)
                    cv2.imshow("Sistema ANPR - Vista en vivo (Q o ESC para salir)", cv2.resize(vista, (int(ancho * esc), int(alto * esc))))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                        print("\nEjecucion detenida por el usuario.")
                        break

            stats["frames_leidos"] += 1
    finally:
        cap.release()
        if escritor:
            escritor.release()
        if args.mostrar:
            cv2.destroyAllWindows()

    stats["tiempo_total"] = time.perf_counter() - inicio
    stats["dur_salida"] = (frames_escritos / fps_out) if fps_out > 0 else 0.0
    resumen = sorted(grupos, key=lambda x: (-x["lecturas_totales"], -x["conf_max"]))
    exportar_reportes(rutas["eventos"], rutas["resumen"], eventos, resumen)
    imprimir_resumen(stats, resumen, args.conf_ocr, rutas)


if __name__ == "__main__":
    main()