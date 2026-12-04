"""
medir_tempo2.py - custo do processamento completo das gravacoes de celular (B, H e I), incluindo a
estimativa do movimento da camera feita durante o proprio processamento.

Trechos dos primeiros 30 s de cada video. Configuracoes:
  decode            so a decodificacao;
  stab_estimate     so a estimativa do movimento da camera (rastreamento de pontos e transformacao);
  proposed_cached   contador proposto (mediana global) com as transformacoes ja calculadas (arquivo .npy);
  proposed_online   contador proposto completo: decodificacao, estimativa do movimento quadro a quadro,
                    mapeamento da ROI, redimensionamento, media da ROI, mediana e picos;
  framediff_cached  diferenca de quadros com as transformacoes ja calculadas;
  framediff_online  diferenca de quadros com a estimativa do movimento quadro a quadro;
  mog2_online       MOG2 com estimativa do movimento e reamostragem de cada quadro para o quadro ancora;
  yolo_online       YOLOv8n + ByteTrack (cerca de 10 quadros/s) com estimativa do movimento em todos os
                    quadros e reamostragem dos quadros processados.
Cada configuracao roda num processo separado, com 1 rodada de aquecimento descartada e R repeticoes.
OpenCV limitado a 1 thread (exceto YOLO). Resultado: tempo2_resultados.json e .csv nesta pasta.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CLIP_S = float(os.environ.get("MEDIR_CLIP_S", "30"))
VID = {   # nome: (arquivo, roi, transformacoes, largura de processamento)
    "B": ("videoB_wermar_60fps.mp4", "B.json", "B.npy", 848),
    "S1": ("videosuper1.mp4", "S1.json", "S1.npy", 1280),
    "S2": ("videosuper2.mp4", "S2.json", "S2.npy", 1280),
}
SIZES = {"B": 31148351, "S1": 920529147, "S2": 912104632}


def localizar(nome, tam):
    """Procura o video nesta pasta (videos/), em Downloads, Videos e C:\\Meus documentos."""
    cand = [os.path.join(HERE, "videos", nome), os.path.join(HERE, "..", "medir_tempo", "videos", nome)]
    for c in cand:
        if os.path.exists(c):
            return c
    raizes = [os.path.join(os.path.expanduser("~"), "Downloads"), os.path.join(os.path.expanduser("~"), "Videos"),
              os.path.join(os.path.expanduser("~"), "Documents"), "C:\\Meus documentos"]
    for r in raizes:
        for d, _, fs in os.walk(r):
            for f in fs:
                if f.lower() == nome.lower():
                    p = os.path.join(d, f)
                    if os.path.getsize(p) == tam:
                        return p
    return None


def hw():
    info = {"os": platform.platform(), "python": platform.python_version(), "machine": platform.machine()}
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        info["cpu"] = platform.processor()
    try:
        import psutil
        info["cores_physical"] = psutil.cpu_count(logical=False)
        info["cores_logical"] = psutil.cpu_count(logical=True)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    for mod in ("cv2", "numpy", "scipy", "torch", "ultralytics"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def peak_mem_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round((getattr(mi, "peak_wset", None) or mi.rss) / 2**20, 1)
    except Exception:
        return None


def rodar_uma(cfg):
    import tracemalloc
    import numpy as np
    import cv2
    import tvic
    import baselines as BL
    if not cfg["method"].startswith("yolo"):
        cv2.setNumThreads(1)
    fn, roi_f, stab_f, wproc = VID[cfg["video"]]
    video = cfg["path"]
    roi = tvic.ROI.load(os.path.join(HERE, "rois", roi_f))
    stab = os.path.join(HERE, "stab", stab_f)
    info = tvic.video_info(video)
    fps = info["fps"]; mf = int(round(CLIP_S * fps))
    size = tvic.target_size((info["width"], info["height"]), wproc)
    m = cfg["method"]
    p = tvic.Params(height=12.0, min_sep_s=1.0, baseline="global_median", baseline_win_s=30.0)

    def online_frames(warp=False, step=1):
        """Decodifica, estima o movimento em todos os quadros e devolve (k, quadro redimensionado, A)."""
        cap = tvic.open_video(video); ok, fr0 = cap.read()
        st = tvic.Stabilizer(fr0, roi); A = np.eye(3); k = 0; fr = fr0
        while ok and k < mf:
            if k > 0:
                A = st.update(fr)
            if k % step == 0:
                rs = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
                if warp:
                    rs = tvic.Stabilizer.warp_to_anchor(rs, A)
                yield k, rs, A
            k += 1
            ok, fr = cap.read()
        cap.release()

    def job():
        if m == "decode":
            cap = tvic.open_video(video); k = 0
            while k < mf and cap.read()[0]:
                k += 1
            cap.release(); return k
        if m == "stab_estimate":
            tvic.estimate_motion(video, roi, out=None, max_frames=mf); return mf
        if m in ("proposed_cached", "proposed_online"):
            I, _, meta = tvic.extract_signal(video, roi, size, "area", max_frames=mf,
                                             stabilize=stab if m == "proposed_cached" else True)
            tvic.detect(I, fps, p); return meta["frames"]
        if m == "framediff_cached":
            r = BL.framediff(video, roi, target_w=wproc, height=4.0, min_sep_s=1.0, stab=stab, max_frames=mf)
            return r["frames"]
        if m == "framediff_online":
            w, h = size; prev = None; s = []; A_prev = None; mask = roi.mask(w, h)
            for k, fr, A in online_frames():
                if A_prev is None or not np.allclose(A, A_prev, atol=1e-5):
                    mask = tvic.Stabilizer.roi_in_frame(roi, A).mask(w, h); A_prev = A.copy()
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16)
                s.append(0.0 if prev is None or not mask.any() else float(np.abs(g - prev)[mask].mean()))
                prev = g
            from scipy.signal import find_peaks
            find_peaks(np.asarray(s), height=4.0, distance=int(round(fps)))
            return len(s)
        if m == "mog2_online":
            w, h = size; msk = roi.mask(w, h); occ = []
            bg = cv2.createBackgroundSubtractorMOG2(history=int(20 * fps), varThreshold=16, detectShadows=True)
            for k, fr, A in online_frames(warp=True):
                fg = bg.apply(fr); occ.append(float((fg[msk] == 255).mean()))
            BL.mog2_events(np.asarray(occ), fps, 0.15, 1.0)
            return len(occ)
        if m == "yolo_online":
            from ultralytics import YOLO
            model = YOLO(os.path.join(HERE, "yolov8n.pt"))
            W = 640; h = int(round(W * info["height"] / info["width"]))
            step = max(1, int(round(fps / 10.0))); tracks = []; n = 0
            cap = tvic.open_video(video); ok, fr = cap.read(); st = tvic.Stabilizer(fr, roi); A = np.eye(3); k = 0
            while ok and k < mf:
                if k > 0:
                    A = st.update(fr)
                if k % step == 0:
                    im = tvic.Stabilizer.warp_to_anchor(cv2.resize(fr, (W, h), interpolation=cv2.INTER_AREA), A)
                    r = model.track(im, persist=True, conf=0.1, classes=[2, 3, 5, 7], device="cpu", imgsz=640,
                                    verbose=False, tracker="bytetrack.yaml")[0]
                    n += 1
                    if r.boxes.id is not None:
                        for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                            tracks.append((k / fps, int(tid), float(c), float(x1), float(y1), float(x2), float(y2)))
                k += 1
                ok, fr = cap.read()
            cap.release()
            BL.yolo_events(tracks, roi, (W, h), 0.25, 0.3)
            return n
        raise ValueError(m)

    job()                                       # aquecimento descartado
    times, frames = [], 0
    tracemalloc.start()
    for r in range(cfg["R"]):
        t0 = time.perf_counter(); frames = job(); times.append(time.perf_counter() - t0)
    tm_peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    times = np.array(times)
    return {**cfg, "fps_video": fps, "clip_s": CLIP_S, "frames_processed": int(frames),
            "proc_w": size[0], "proc_h": size[1],
            "time_all_s": times.round(4).tolist(), "time_median_s": float(np.median(times)),
            "time_iqr_s": float(np.subtract(*np.percentile(times, [75, 25]))),
            "throughput_fps": float(mf / np.median(times)),
            "realtime_factor": float(CLIP_S / np.median(times)),
            "tracemalloc_peak_mib": round(tm_peak, 1), "peak_working_set_mib": peak_mem_mb()}


def configs(paths):
    out = []
    for v in ("B", "S1", "S2"):
        if not paths.get(v):
            continue
        for meth, R in (("decode", 5), ("proposed_cached", 5), ("proposed_online", 5), ("stab_estimate", 3),
                        ("framediff_cached", 3), ("framediff_online", 3), ("mog2_online", 3), ("yolo_online", 3)):
            out.append({"video": v, "method": meth, "R": R, "path": paths[v]})
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        print("RESULT " + json.dumps(rodar_uma(json.loads(sys.argv[2]))), flush=True)
        sys.exit(0)
    print("Procurando os videos...", flush=True)
    paths = {v: localizar(VID[v][0], SIZES[v]) for v in VID}
    for v, pth in paths.items():
        print(f"  {VID[v][0]}: {pth or 'NAO ENCONTRADO'}", flush=True)
    if not all(paths.values()):
        print("\nCopie os videos que faltam para a pasta 'videos' ao lado deste arquivo e rode de novo.")
    res = {"hardware": hw(), "results": [], "errors": []}
    print(json.dumps(res["hardware"], indent=1), flush=True)
    cf = configs(paths); t_all = time.time()
    for i, c in enumerate(cf, 1):
        print(f"[{i}/{len(cf)}] {c['video']} {c['method']} ...", end=" ", flush=True)
        pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", json.dumps(c)],
                            capture_output=True, text=True, cwd=HERE)
        line = [l for l in pr.stdout.splitlines() if l.startswith("RESULT ")]
        if line:
            r = json.loads(line[-1][7:]); res["results"].append(r)
            print(f"{r['time_median_s']:.1f} s, {r['throughput_fps']:.0f} quadros/s", flush=True)
        else:
            res["errors"].append({"cfg": c, "stderr": pr.stderr[-3000:]}); print("ERRO", flush=True)
        json.dump(res, open(os.path.join(HERE, "tempo2_resultados.json"), "w"), indent=1)
    keys = ["video", "method", "proc_w", "proc_h", "frames_processed", "time_median_s", "time_iqr_s",
            "throughput_fps", "realtime_factor", "tracemalloc_peak_mib", "peak_working_set_mib", "R"]
    with open(os.path.join(HERE, "tempo2_resultados.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(res["results"])
    print(f"\nPronto em {(time.time()-t_all)/60:.1f} min. Erros: {len(res['errors'])}")
