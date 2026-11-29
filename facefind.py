#!/usr/bin/env python3
"""
facefind - find who's in your home videos, and what they said.

Getting started:

  python3 facefind.py init         # make facefind.toml + a photo folder per person
  python3 facefind.py models       # download the face models
  python3 facefind.py doctor       # check everything, with fixes for anything missing

The work (each reads facefind.toml unless you name another config):

  python3 facefind.py scan         # SLOW: decode every video, save every face
  python3 facefind.py match        # FAST: who is in which video -> spreadsheets
  python3 facefind.py transcribe   # SLOW: whisper.cpp subtitles for every video
  python3 facefind.py index        # one master spreadsheet: who + what was said
  python3 facefind.py reel dad     # every clip of one person, as one video
  python3 facefind.py status       # how far along is everything?

The design point: `scan` saves a fingerprint of every face it sees, for every
video, without caring who anyone is. That's the expensive pass and it's done
once. `match` compares those saved faces against your reference photos in
minutes, so you can add a person, fix their photos or change thresholds and
re-run it as often as you like without decoding a single video again.

scan and transcribe can be stopped (Ctrl-C) and resumed, and they can run
at the same time, even on different machines, against the same share.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

try:
    import numpy as np
    import cv2
except ImportError as _e:
    sys.exit(f"facefind needs OpenCV and numpy ({_e}).\n"
             "  FreeBSD:     pkg install py311-opencv py311-numpy\n"
             "  Mac/Windows: pip install opencv-python-headless numpy\n"
             "Then run:     python3 facefind.py doctor")

VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".mpg", ".mpeg", ".mts", ".m2ts",
              ".ts", ".dv", ".wmv", ".3gp", ".flv", ".webm", ".vob", ".mod", ".tod"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DET_MODEL = "face_detection_yunet_2023mar.onnx"
REC_MODEL = "face_recognition_sface_2021dec.onnx"
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
MODEL_URLS = {DET_MODEL: _ZOO + "face_detection_yunet/" + DET_MODEL,
              REC_MODEL: _ZOO + "face_recognition_sface/" + REC_MODEL}
MODEL_MIN_BYTES = {DET_MODEL: 100_000, REC_MODEL: 30_000_000}   # smaller = failed download
WHISPER_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin"
DEFAULT_CONFIG = "facefind.toml"

# ======================================================================= config


class Cfg:
    def __init__(self, path):
        path = Path(path)
        if not path.exists():
            sys.exit(f"Can't find the config file '{path}'.\n"
                     f"Make one with:  python3 facefind.py init")
        base = path.resolve().parent
        self.path = path
        try:
            c = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            sys.exit(f"There's a typo in {path}: {e}\n"
                     "(Tip: text values need quotes, like  name = \"Dad\")")
        if "videos" not in c:
            sys.exit(f"{path} needs a line like:  videos = \"/path/to/home-videos\"")
        P = lambda v: (base / Path(v).expanduser()).resolve()
        self.videos = P(c["videos"])
        self.out = P(c.get("out", "facefind_out"))
        self.models = P(c.get("models", "models"))
        self.tmp = str(P(c["tmp"])) if c.get("tmp") else None
        s = c.get("scan", {})
        self.interval = float(s.get("interval", 2.0))
        self.workers = int(s.get("workers", max(1, (os.cpu_count() or 2) // 2)))
        self.timeout = float(s.get("timeout_hours", 6)) * 3600   # per video; a hung ffmpeg dies
        self.retries = int(s.get("retries", 2))                  # re-tries per video, per run
        self.max_width = int(s.get("max_width", 1280))
        self.det_score = float(s.get("det_score", 0.7))
        self.min_face_scan = int(s.get("min_face", 24))
        m = c.get("match", {})
        self.threshold = float(m.get("threshold", 0.36))
        self.min_face = int(m.get("min_face", 36))
        self.thumbs = bool(m.get("thumbnails", True))
        self.ref_agree = float(m.get("ref_agree", 0.30))
        self.people = {}
        for key, p in c.get("people", {}).items():
            self.people[key] = dict(
                name=p.get("name", key),
                refs=P(p.get("refs", f"refs/{key}")),
                google_name=p.get("google_name"),
                threshold=float(p.get("threshold", self.threshold)))
        self.takeout = c.get("takeout", {})
        if self.takeout.get("path"):
            self.takeout["path"] = P(self.takeout["path"])
        self.plex = c.get("plex", {})
        self.ui = c.get("ui", {})
        self.tr = c.get("transcribe", {})
        if self.tr.get("model"):
            self.tr["model"] = str(P(self.tr["model"]))
        self.faces_dir = self.out / "faces"
        self.subs_dir = self.out / "transcripts"


def list_videos(cfg):
    return [p for p in sorted(cfg.videos.rglob("*"))
            if p.suffix.lower() in VIDEO_EXTS and p.is_file() and not p.name.startswith("._")]


def rel(cfg, p):
    return p.relative_to(cfg.videos).as_posix()   # stable across Tigger / SMB / NFS mounts


HOST = socket.gethostname()
LOCK_STALE = 12 * 3600   # a lock older than this was left by a crash or a dead machine


def claim(dest):
    """Mark `dest` as being worked on, so other machines on the share skip it.
    Returns False if someone else is on it right now."""
    lock = Path(str(dest) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        if time.time() - lock.stat().st_mtime < LOCK_STALE:
            who = lock.read_text(errors="replace").split()[0]
            if who != HOST:
                return False
    except (OSError, IndexError):
        pass
    try:
        lock.write_text(f"{HOST} {os.getpid()} {time.ctime()}\n")
    except OSError:
        return False
    return True


def release(dest):
    Path(str(dest) + ".lock").unlink(missing_ok=True)


def touch_locks(dests):   # heartbeat for long videos, so locks don't look stale
    for d in dests:
        try:
            os.utime(str(d) + ".lock")
        except OSError:
            pass


class Tee:
    """Copy everything printed into out/facefind.log, so a days-long run leaves a record."""
    def __init__(self, stream, path):
        self.stream, self.fh = stream, open(path, "a", encoding="utf-8", buffering=1)

    def write(self, s):
        self.stream.write(s)
        try:
            self.fh.write(s)
        except (OSError, ValueError):
            pass

    def flush(self):
        self.stream.flush()


def fmt_t(sec):
    sec = int(round(sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

# ======================================================================= faces


def missing_models(models_dir):
    bad = []
    for name, size in MODEL_MIN_BYTES.items():
        f = Path(models_dir) / name
        if not f.exists() or f.stat().st_size < size:
            bad.append(name)
    return bad


def load_models(models_dir, det_score):
    if missing_models(models_dir):
        sys.exit(f"The face models aren't in {models_dir} yet (or the download was cut short).\n"
                 "Get them with:  python3 facefind.py models")
    det = cv2.FaceDetectorYN.create(str(Path(models_dir) / DET_MODEL), "",
                                    (320, 320), det_score, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(str(Path(models_dir) / REC_MODEL), "")
    return det, rec


def detect(det, img):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    return [] if faces is None else faces


def embed(rec, img, face):
    crop = rec.alignCrop(img, face)
    f = rec.feature(crop).flatten().astype(np.float32)
    return f / (np.linalg.norm(f) + 1e-9), crop


def read_image(path, max_side=1600):
    img = cv2.imread(str(path))
    if img is None:
        return None
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def video_filter(cfg, fps=True):
    vf = "scale='trunc(iw*sar/2)*2':ih,setsar=1"   # un-squish anamorphic DV/SD
    if fps:
        vf += f",fps={1.0 / cfg.interval}"
    return vf + f",scale='min({cfg.max_width},iw)':-2"

# ======================================================================= refs (Google Takeout)


def takeout_index(root):
    """Map Takeout media files -> (people names, taken timestamp)."""
    out = []
    for dirpath, _, files in os.walk(root):
        media = [f for f in files if Path(f).suffix.lower() in IMAGE_EXTS]
        if not media:
            continue
        for j in (f for f in files if f.endswith(".json")):
            try:
                meta = json.loads(Path(dirpath, j).read_text(encoding="utf-8"))
            except Exception:
                continue
            people = meta.get("people") or meta.get("person") or []
            names = {p.get("name", "").strip().lower() for p in people if p.get("name")}
            if not names:
                continue
            # sidecar naming is a mess (x.jpg.json, x.jpg.supplemental-metadata.json,
            # truncated variants), so match on title first, then on name prefix
            title = meta.get("title", "")
            hit = title if title in media else next(
                (m for m in sorted(media, key=len, reverse=True) if j.startswith(m)), None)
            if not hit:
                continue
            ts = int((meta.get("photoTakenTime") or {}).get("timestamp", 0) or 0)
            out.append((Path(dirpath, hit), names, ts))
    return out


def cmd_refs(cfg, a):
    root = cfg.takeout.get("path")
    if not root:
        sys.exit("Set [takeout] path in the config first.")
    max_refs = int(cfg.takeout.get("max_refs", 20))
    max_cand = int(cfg.takeout.get("max_candidates", 300))
    print(f"Indexing Takeout at {root} ...")
    idx = takeout_index(root)
    print(f"  {len(idx)} photos have named faces.\n")
    det, rec = load_models(cfg.models, 0.9)
    for key, p in cfg.people.items():
        if not p["google_name"]:
            continue
        gname = p["google_name"].strip().lower()
        dest = p["refs"]
        if any(dest.glob("takeout_*")) and not a.force:
            print(f"{p['name']}: already has Takeout refs (use --force to redo)")
            continue
        for old in dest.glob("takeout_*"):
            old.unlink()
        # solo photos only: tagged with this person and nobody else
        cands = sorted([(ts, f) for f, names, ts in idx if names == {gname}])
        if len(cands) > max_cand:   # spread evenly across the years
            cands = [cands[int(i * len(cands) / max_cand)] for i in range(max_cand)]
        good = []
        for ts, f in cands:
            img = read_image(f)
            if img is None:
                continue
            faces = [x for x in detect(det, img) if min(x[2], x[3]) >= 80]
            if len(faces) != 1:      # one clear face, or it's ambiguous
                continue
            e, _ = embed(rec, img, faces[0])
            good.append((ts, f, img, faces[0], e))
        if not good:
            print(f"{p['name']}: no solo photos found under '{p['google_name']}' "
                  f"(check the name matches Google Photos exactly)")
            continue
        # drop outliers: anything that doesn't look like the consensus face
        E = np.stack([g[4] for g in good])
        keep = np.ones(len(good), bool)
        for _ in range(3):
            c = E[keep].mean(0)
            c /= np.linalg.norm(c)
            keep = (E @ c) >= 0.40
            if keep.sum() < 3:
                keep = np.ones(len(good), bool)
                break
        good = [g for g, k in zip(good, keep) if k]
        if len(good) > max_refs:
            good = [good[int(i * len(good) / max_refs)] for i in range(max_refs)]
        dest.mkdir(parents=True, exist_ok=True)
        for i, (ts, f, img, face, e) in enumerate(good):
            day = time.strftime("%Y-%m-%d", time.gmtime(ts)) if ts else "nodate"
            cv2.imwrite(str(dest / f"takeout_{day}_{i:02d}.jpg"), img)
        years = sorted({time.gmtime(g[0]).tm_year for g in good if g[0]})
        span = f"{years[0]}-{years[-1]}" if years else "unknown years"
        print(f"{p['name']}: {len(good)} refs from {len(cands)} solo candidates ({span}) -> {dest}")
    print("\nFlip through the refs folders and delete anything that isn't them.")

# ======================================================================= scan


_det = _rec = None


def scan_init(models, det_score):
    global _det, _rec
    cv2.setNumThreads(1)
    _det, _rec = load_models(models, det_score)


def scan_video(path, dest, cfg):
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="facefind_", dir=cfg.tmp)
    try:
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2",
               "-i", str(path), "-vf", video_filter(cfg), "-q:v", "3",
               os.path.join(tmp, "%07d.jpg")]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.timeout)
        except subprocess.TimeoutExpired:
            return {"error": f"ffmpeg took over {cfg.timeout / 3600:.0f}h, gave up (damaged file?)"}
        frames = sorted(os.listdir(tmp))
        if not frames:
            return {"error": (r.stderr.strip() or "no frames decoded")[-300:]}
        T, B, S, E, wh = [], [], [], [], (0, 0)
        for i, name in enumerate(frames):
            img = cv2.imread(os.path.join(tmp, name))
            if img is None:
                continue
            wh = (img.shape[1], img.shape[0])
            for face in detect(_det, img):
                if min(face[2], face[3]) < cfg.min_face_scan:
                    continue
                e, _ = embed(_rec, img, face)
                T.append(i * cfg.interval)
                B.append(face[:4])
                S.append(face[14])
                E.append(e)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with open(part, "wb") as fh:
            np.savez_compressed(
                fh, t=np.array(T, np.float32), box=np.array(B, np.float32).reshape(-1, 4),
                score=np.array(S, np.float32),
                emb=np.array(E, np.float16).reshape(-1, 128),
                duration=np.float32(len(frames) * cfg.interval),
                frame_wh=np.array(wh, np.int32), interval=np.float32(cfg.interval))
        os.replace(part, dest)    # only complete files count as done
        return {"faces": len(T), "duration": len(frames) * cfg.interval,
                "secs": time.time() - t0}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cmd_scan(cfg, a):
    vids = list_videos(cfg)
    todo, busy = [], 0
    for v in vids:
        d = cfg.faces_dir / (rel(cfg, v) + ".npz")
        err = d.with_name(d.name + ".err")
        if d.exists() or (err.exists() and not a.retry_errors):
            continue
        todo.append((v, d))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{time.ctime()}  scan on {HOST}: {len(vids)} videos, {len(vids) - len(todo)} done/skipped, "
          f"{len(todo)} to scan, {cfg.workers} workers.\n")
    if not todo:
        return
    t_start, n, media = time.time(), 0, 0.0
    tries = {}
    queue = list(todo)
    while queue:
        # spawn, not fork: forking after OpenCV has started threads can deadlock
        ex = ProcessPoolExecutor(cfg.workers, mp_context=mp.get_context("spawn"),
                                 initializer=scan_init, initargs=(cfg.models, cfg.det_score))
        futs = {}
        for v, d in queue:
            if not claim(d):
                busy += 1
                continue
            futs[ex.submit(scan_video, v, d, cfg)] = (v, d)
        queue, handled = [], set()
        try:
            pending = set(futs)
            while pending:
                done, pending = wait(pending, timeout=600, return_when=FIRST_COMPLETED)
                touch_locks(futs[f][1] for f in pending)
                for fut in done:
                    v, d = futs[fut]
                    handled.add(fut)
                    try:
                        r = fut.result()
                    except BrokenProcessPool:
                        handled.discard(fut)
                        raise
                    except Exception as e:
                        r = {"error": repr(e)}
                    if "error" in r:
                        tries[v] = tries.get(v, 0) + 1
                        if tries[v] <= cfg.retries and "gave up" not in r["error"]:
                            print(f"   retrying {rel(cfg, v)} ({r['error'].splitlines()[-1][:80]})")
                            queue.append((v, d))
                            continue
                        n += 1
                        d.parent.mkdir(parents=True, exist_ok=True)
                        d.with_name(d.name + ".err").write_text(r["error"])
                        release(d)
                        print(f"[{n}/{len(todo)}] ERROR {rel(cfg, v)}: {r['error'].splitlines()[-1]}")
                        continue
                    n += 1
                    release(d)
                    media += r["duration"]
                    el = time.time() - t_start
                    print(f"[{n}/{len(todo)}] {rel(cfg, v)} ({fmt_t(r['duration'])}, {r['faces']} faces)"
                          f"  | {media / max(el, 1):.0f}x realtime, ETA {fmt_t(el / n * (len(todo) - n))}")
        except BrokenProcessPool:
            # a worker died (out of memory, a codec crash...). Start a fresh pool, keep going.
            left = [futs[f] for f in futs if f not in handled
                    and not (f.done() and not f.exception())]
            print(f"   a worker crashed; restarting with {len(left)} videos left")
            for v, d in left:
                tries[v] = tries.get(v, 0) + 1
                if tries[v] <= cfg.retries + 1:
                    queue.append((v, d))
                else:
                    d.with_name(d.name + ".err").write_text("worker crashed repeatedly on this video")
                    release(d)
            ex.shutdown(wait=False, cancel_futures=True)
            continue
        except KeyboardInterrupt:
            print("\nStopping. Finished videos are saved; run scan again to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
            for v, d in futs.values():
                release(d)
            sys.exit(1)
        ex.shutdown()
    if busy:
        print(f"\n{busy} videos were being scanned by another machine, so they were skipped.")
    print(f"{time.ctime()}  scan finished.")

# ======================================================================= match


def choose_ref_faces(cands, agree):
    """cands: one list of (embedding, crop, area) per photo, every face in it.

    Pick the face in each photo that looks most like the person's *other*
    photos, so group shots are safe: in a photo of Dad holding a baby, the
    baby's face won't agree with the rest of Dad's folder, but his will.
    Returns [(chosen_index, agreement or None, ok)] per photo.
    """
    n = len(cands)
    pick = [max(range(len(c)), key=lambda k: c[k][2]) for c in cands]   # start: largest face
    if n < 3:   # too few photos to vote; trust the largest face
        return [(k, None, True) for k in pick]
    for _ in range(4):
        chosen = np.stack([cands[i][pick[i]][0] for i in range(n)])
        new = []
        for i, c in enumerate(cands):
            others = np.delete(chosen, i, axis=0)
            new.append(int(np.argmax([np.median(others @ e) for e, _, _ in c])))
        if new == pick:
            break
        pick = new
    chosen = np.stack([cands[i][pick[i]][0] for i in range(n)])
    out = []
    for i in range(n):
        s = float(np.median(np.delete(chosen, i, axis=0) @ chosen[i]))
        out.append((pick[i], s, s >= agree))
    if sum(o[2] for o in out) < 2:   # nothing agrees: don't throw the whole folder away
        out = [(k, s, True) for k, s, _ in out]
    return out


def load_refs(cfg, quiet=False):
    det, rec = load_models(cfg.models, 0.8)
    refs, report = {}, []
    for key, p in cfg.people.items():
        chk = cfg.out / "refs_check" / key
        shutil.rmtree(chk, ignore_errors=True)
        chk.mkdir(parents=True, exist_ok=True)
        files, cands = [], []
        for f in sorted(p["refs"].glob("*")) if p["refs"].is_dir() else []:
            if f.suffix.lower() not in IMAGE_EXTS or f.name.startswith("._"):
                continue
            img = read_image(f)
            faces = list(detect(det, img)) if img is not None else []
            big = [x for x in faces if min(x[2], x[3]) >= 40]   # ignore tiny background faces
            faces = big or faces
            if not faces:
                print(f"  ! {p['name']}: couldn't find a face in {f.name} (skipped)")
                report.append([p["name"], f.name, 0, "", "", "no face found"])
                continue
            files.append(f)
            cands.append([(*embed(rec, img, x), float(x[2] * x[3])) for x in faces])
        if not files:
            print(f"  ! {p['name']}: no usable photos in {p['refs']} yet, skipping them")
            continue
        feats, flagged = [], []
        for f, c, (k, score, ok) in zip(files, cands, choose_ref_faces(cands, cfg.ref_agree)):
            e, crop, _ = c[k]
            sc = "" if score is None else round(score, 3)
            if ok:
                feats.append(e)
                cv2.imwrite(str(chk / f"{f.stem}.jpg"), crop)
                note = "ok" if len(c) == 1 else f"ok (picked face {k + 1} of {len(c)})"
            else:
                flagged.append(f.name)
                cv2.imwrite(str(chk / f"NOT_USED_{f.stem}.jpg"), crop)
                note = "doesn't look like the others - not used"
            report.append([p["name"], f.name, len(c), k + 1, sc, note])
        refs[key] = np.stack(feats)
        msg = f"  {p['name']}: {len(feats)} reference faces"
        if flagged:
            msg += f", {len(flagged)} set aside: {', '.join(flagged[:4])}"
            msg += " ..." if len(flagged) > 4 else ""
        print(msg)
    write_csv(cfg.out / "refs_report.csv",
              ["person", "photo", "faces_in_photo", "face_used", "agreement", "verdict"], report)
    if not refs:
        sys.exit("Nobody has usable reference photos yet.\n"
                 "Put a few photos of each person in their refs/<person>/ folder "
                 "(run `python3 facefind.py status` to see which folders).")
    return refs


def segments(times_scores, interval):
    segs = []
    for t, s in times_scores:
        if segs and t - segs[-1][1] <= 2.5 * interval:
            segs[-1][1] = t
            segs[-1][2] = max(segs[-1][2], s)
            segs[-1][3] += 1
        else:
            segs.append([t, t, s, 1])
    return segs


def thumbnail(cfg, video, t, box, frame_wh, label, dest):
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        f = os.path.join(td, "f.jpg")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}",
                        "-i", str(video), "-frames:v", "1", "-vf", video_filter(cfg, fps=False),
                        "-q:v", "3", f], capture_output=True)
        img = cv2.imread(f)
    if img is None:
        return ""
    sx, sy = img.shape[1] / max(frame_wh[0], 1), img.shape[0] / max(frame_wh[1], 1)
    x, y, w, h = box
    p1, p2 = (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy))
    cv2.rectangle(img, p1, p2, (0, 220, 0), 2)
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img)
    return str(dest)


def cmd_match(cfg, a):
    print("Reference photos:")
    refs = load_refs(cfg)
    keys = list(refs)
    names = [cfg.people[k]["name"] for k in keys]
    thr = np.array([cfg.people[k]["threshold"] for k in keys], np.float32)
    R = np.concatenate([refs[k] for k in keys])
    owner = np.concatenate([[i] * len(refs[k]) for i, k in enumerate(keys)])
    vids = {rel(cfg, v): v for v in list_videos(cfg)}
    hits_rows, seg_rows, sum_rows, matrix = [], [], [], []
    scanned = sorted(cfg.faces_dir.rglob("*.npz"))
    print(f"\nMatching {len(scanned)} scanned videos...")
    for i, npz in enumerate(scanned, 1):
        r = npz.relative_to(cfg.faces_dir).as_posix()[:-4]
        d = np.load(npz)
        dur, interval = float(d["duration"]), float(d["interval"])
        row = [r, fmt_t(dur)] + [0] * len(keys)
        if len(d["t"]):
            ok = np.minimum(d["box"][:, 2], d["box"][:, 3]) >= cfg.min_face
            t, box = d["t"][ok], d["box"][ok]
            E = d["emb"][ok].astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            sim = E @ R.T                                       # faces x all refs
            per = np.full((len(E), len(keys)), -1.0, np.float32)
            for j in range(len(keys)):
                per[:, j] = sim[:, owner == j].max(1)
            best = per.argmax(1)                                # each face -> one person
            bscore = per[np.arange(len(E)), best]
            matched = bscore >= thr[best]
            for j, key in enumerate(keys):
                m = matched & (best == j)
                if not m.any():
                    continue
                by_t = {}
                for tt, ss, bb in zip(t[m], bscore[m], box[m]):
                    if ss > by_t.get(float(tt), (-1,))[0]:
                        by_t[float(tt)] = (float(ss), bb)
                ts = sorted((tt, v[0]) for tt, v in by_t.items())
                segs = segments(ts, interval)
                hits_rows += [[r, names[j], fmt_t(tt), round(tt, 1), round(s, 3)] for tt, s in ts]
                seg_rows += [[r, names[j], fmt_t(s0), fmt_t(s1), round(s1 - s0 + interval),
                              round(pk, 3), c] for s0, s1, pk, c in segs]
                bt, (bs, bb) = max(by_t.items(), key=lambda kv: kv[1][0])
                thumb = ""
                if cfg.thumbs and r in vids:
                    tp = cfg.out / "thumbs" / key / (r.replace("/", "__") + ".jpg")
                    if not tp.exists() or a.redo_thumbs:
                        thumbnail(cfg, vids[r], bt, bb, d["frame_wh"],
                                  f"{names[j]} {bs:.2f} @ {fmt_t(bt)}", tp)
                    # relative to out/, so every machine sharing out/ can open it
                    thumb = tp.relative_to(cfg.out).as_posix() if tp.exists() else ""
                on = round(len(ts) * interval)
                row[2 + j] = on
                sum_rows.append([r, names[j], fmt_t(dur), on, len(segs), fmt_t(segs[0][0]),
                                 round(bs, 3), fmt_t(bt), thumb])
        matrix.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(scanned)}")
    o = cfg.out
    write_csv(o / "hits.csv", ["file", "person", "time", "seconds", "score"], hits_rows)
    write_csv(o / "segments.csv", ["file", "person", "start", "end", "length_s",
                                   "peak_score", "frames"], seg_rows)
    write_csv(o / "summary.csv", ["file", "person", "duration", "seconds_on_screen",
                                  "appearances", "first_seen", "best_score", "best_at",
                                  "thumbnail"], sum_rows)
    write_csv(o / "matrix.csv", ["file", "duration"] + [f"{n} (s)" for n in names], matrix)
    print("\nPer person:")
    for j, n in enumerate(names):
        vc = sum(1 for m in matrix if m[2 + j])
        secs = sum(m[2 + j] for m in matrix)
        print(f"  {n:20s} {vc:5d} videos  {fmt_t(secs)} on screen")
    print(f"\nWrote summary.csv, segments.csv, matrix.csv, hits.csv to {o}")

# ======================================================================= transcribe


def cmd_transcribe(cfg, a):
    tr = cfg.tr
    if not tr.get("model"):
        sys.exit("Set [transcribe] model in the config (a whisper.cpp ggml .bin file).")
    exe = tr.get("whisper", "whisper-cli")
    if not shutil.which(exe) and not Path(exe).exists():
        sys.exit(f"Can't find whisper.cpp binary '{exe}'. Set [transcribe] whisper = ...")
    threads = str(tr.get("threads", os.cpu_count() or 4))
    lang = tr.get("language", "en")
    sidecar = bool(tr.get("plex_sidecar", False))
    extra = [str(x) for x in tr.get("extra_args", [])]
    vids = list_videos(cfg)
    todo = [v for v in vids if not (cfg.subs_dir / (rel(cfg, v) + ".srt")).exists()
            and (a.retry_errors or not (cfg.subs_dir / (rel(cfg, v) + ".err")).exists())]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{time.ctime()}  transcribe on {HOST}: {len(vids)} videos, {len(todo)} to transcribe.\n")
    t_start, media, done, busy = time.time(), 0.0, 0, 0
    for n, v in enumerate(todo, 1):
        r = rel(cfg, v)
        dest = cfg.subs_dir / (r + ".srt")
        err = dest.with_name(dest.name[:-4] + ".err")
        if dest.exists() or not claim(dest):   # another machine got to it first
            busy += 1
            continue
        try:
            dur = transcribe_one(cfg, v, dest, exe, threads, lang, extra)
        except KeyboardInterrupt:
            release(dest)
            print("\nStopping. Run transcribe again to resume.")
            sys.exit(1)
        except Exception as e:     # one bad file must never stop a days-long run
            dur = f"{type(e).__name__}: {e}"
        release(dest)
        if isinstance(dur, str):
            err.write_text(dur)
            print(f"[{n}/{len(todo)}] skipped {r}: {dur.strip().splitlines()[-1][:150] if dur.strip() else '?'}")
            continue
        err.unlink(missing_ok=True)
        if sidecar:   # Plex picks up "<video name>.en.srt" next to the video
            sc = v.with_name(v.stem + f".{lang}.srt")
            if not sc.exists():
                try:
                    shutil.copyfile(dest, sc)
                except OSError as e:
                    print(f"   (couldn't write Plex sidecar: {e})")
        done += 1
        media += dur
        el = time.time() - t_start
        print(f"[{n}/{len(todo)}] {r} ({fmt_t(dur)})  | {media / max(el, 1):.1f}x realtime,"
              f" ETA {fmt_t(el / done * (len(todo) - n))}")
    if busy:
        print(f"\n{busy} videos were done or in progress on another machine.")
    print(f"{time.ctime()}  transcribe finished.")


def transcribe_one(cfg, v, dest, exe, threads, lang, extra):
    """Returns the audio length in seconds, or an error message (str)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        wav = os.path.join(td, "a.wav")
        try:
            p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(v),
                                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav],
                               capture_output=True, text=True, timeout=cfg.timeout)
        except subprocess.TimeoutExpired:
            return "no audio: ffmpeg timed out"
        if not os.path.exists(wav) or os.path.getsize(wav) < 1000:
            return "no audio: " + (p.stderr or "no audio track")
        dur = (os.path.getsize(wav) - 44) / 32000
        base = os.path.join(td, "out")
        try:
            p = subprocess.run([exe, "-m", cfg.tr["model"], "-f", wav, "-l", lang, "-t", threads,
                                "-osrt", "-of", base, "-np"] + extra,
                               capture_output=True, text=True, timeout=cfg.timeout)
        except subprocess.TimeoutExpired:
            return f"whisper took over {cfg.timeout / 3600:.0f}h"
        if not os.path.exists(base + ".srt"):
            return "whisper failed: " + p.stderr[-2000:]
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(base + ".srt", part)
        os.replace(part, dest)    # only complete transcripts count as done
    return dur

# ======================================================================= index


def parse_srt(path):
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    ts = r"(\d+):(\d+):(\d+)[,.](\d+)"
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = block.strip().splitlines()
        for k, line in enumerate(lines):
            m = re.match(ts + r"\s*-->\s*" + ts, line)
            if m:
                g = list(map(int, m.groups()))
                s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                text = " ".join(lines[k + 1:]).strip()
                if text:
                    yield s, e, text
                break


def cmd_index(cfg, a):
    rows = []
    segf = cfg.out / "segments.csv"
    if segf.exists():
        with open(segf, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                h, m, s = map(int, r["start"].split(":"))
                rows.append((r["file"], h * 3600 + m * 60 + s, r["start"], r["end"],
                             "on screen", r["person"], ""))
    else:
        print("(no segments.csv yet; run match first for faces)")
    n_srt = 0
    for srt in sorted(cfg.subs_dir.rglob("*.srt")) if cfg.subs_dir.exists() else []:
        n_srt += 1
        r = srt.relative_to(cfg.subs_dir).as_posix()[:-4]
        for s, e, text in parse_srt(srt):
            rows.append((r, s, fmt_t(s), fmt_t(e), "speech", "", text))
    rows.sort(key=lambda x: (x[0], x[1], x[4]))
    write_csv(cfg.out / "index.csv", ["file", "start", "end", "type", "who", "said"],
              [[r[0], r[2], r[3], r[4], r[5], r[6]] for r in rows])
    print(f"index.csv: {len(rows)} rows ({n_srt} transcripts). "
          f"Filter 'who' for a person or search 'said' for a word.")

# ======================================================================= helpers for humans


def cmd_init(a):
    dest = Path(a.config)
    ex = Path(__file__).with_name("facefind.example.toml")
    if dest.exists():
        print(f"{dest} already exists. Leaving it alone.")
    else:
        shutil.copyfile(ex, dest)
        print(f"Created {dest}. Open it and set:")
        print('  videos = "..."     where your home videos live')
        print("  [people.x]         one block per person you want to find")
    cfg = Cfg(dest)
    for p in cfg.people.values():
        p["refs"].mkdir(parents=True, exist_ok=True)
    print("\nReference photo folders (drop 10-20 photos of each person in theirs):")
    for p in cfg.people.values():
        print(f"  {p['name']:12s} {p['refs']}")
    print("\nNext:  python3 facefind.py models   then   python3 facefind.py doctor")


def cmd_models(cfg, a):
    import urllib.request
    cfg.models.mkdir(parents=True, exist_ok=True)
    want = dict(MODEL_URLS)
    if a.whisper:
        want[Path(WHISPER_URL).name] = WHISPER_URL
    for name, url in want.items():
        f = cfg.models / name
        if f.exists() and f.stat().st_size >= MODEL_MIN_BYTES.get(name, 1_000_000):
            print(f"  ok   {name} (already have it)")
            continue
        print(f"  get  {name} ...", end="", flush=True)
        part = f.with_name(name + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            os.replace(part, f)
            print(f" {f.stat().st_size / 1e6:.1f} MB")
        except Exception as e:
            part.unlink(missing_ok=True)
            print(f" failed ({e}).\n       Download it by hand from {url}\n       into {cfg.models}")
    if not a.whisper:
        print("\n(For transcripts, add --whisper to also fetch the 470 MB whisper model.)")


def cmd_doctor(cfg, a):
    """Check everything a run needs, and say how to fix what's missing."""
    problems = 0

    def say(ok, what, fix="", optional=False):
        nonlocal problems
        problems += not ok and not optional
        print(f"  {'ok ' if ok else 'NO '} {what}" + ("" if ok or not fix else f"\n        -> {fix}"))

    print(f"Checking {cfg.path}\n")
    say(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "needs Python 3.11 or newer")
    say(hasattr(cv2, "FaceDetectorYN"), f"OpenCV {cv2.__version__} with face detection",
        "OpenCV is too old; it needs 4.8+")
    say(bool(shutil.which("ffmpeg")), "ffmpeg", "install ffmpeg and make sure it's on PATH")
    bad = missing_models(cfg.models)
    say(not bad, f"face models in {cfg.models}", "python3 facefind.py models")
    vok = cfg.videos.is_dir()
    say(vok, f"videos folder {cfg.videos}",
        "check `videos` in the config, and that the share is mounted")
    if vok:
        n = len(list_videos(cfg))
        say(n > 0, f"{n} videos found", "no video files in there (looked recursively)")
    try:
        cfg.out.mkdir(parents=True, exist_ok=True)
        (cfg.out / ".write_test").write_text("x")
        (cfg.out / ".write_test").unlink()
        say(True, f"can write results to {cfg.out}")
    except OSError as e:
        say(False, f"can write results to {cfg.out}", str(e))
    for p in cfg.people.values():
        n = sum(1 for f in p["refs"].glob("*") if f.suffix.lower() in IMAGE_EXTS) \
            if p["refs"].is_dir() else 0
        say(n >= 3, f"{p['name']}: {n} reference photos",
            f"put 10-20 photos of {p['name']} in {p['refs']}")
    exe = cfg.tr.get("whisper", "whisper-cli")
    w = bool(shutil.which(exe) or Path(exe).exists())
    m = bool(cfg.tr.get("model")) and Path(cfg.tr["model"]).exists()
    print("\n  (transcripts are optional)")
    say(w, f"whisper.cpp ({exe})", "install whisper.cpp, or set [transcribe] whisper = full path",
        optional=True)
    say(m, "whisper model", "python3 facefind.py models --whisper", optional=True)
    print("\nAll good! Try:  python3 facefind.py scan --limit 5" if not problems
          else f"\n{problems} thing(s) to fix above.")


def cmd_status(cfg, a):
    """Where am I? How far along is each step?"""
    vids = list_videos(cfg) if cfg.videos.is_dir() else []
    if not vids:
        print(f"No videos found in {cfg.videos}. Is the share mounted?")
    rs = [rel(cfg, v) for v in vids]
    sc = sum((cfg.faces_dir / (r + ".npz")).exists() for r in rs)
    se = sum((cfg.faces_dir / (r + ".npz.err")).exists() for r in rs)
    tc = sum((cfg.subs_dir / (r + ".srt")).exists() for r in rs)
    te = sum((cfg.subs_dir / (r + ".err")).exists() for r in rs)

    def bar(done, total):
        k = int(20 * done / total) if total else 0
        return f"[{'#' * k}{'.' * (20 - k)}] {done}/{total}"
    print(f"Videos:      {len(vids)} in {cfg.videos}")
    print(f"Scanned:     {bar(sc, len(vids))}" + (f"  ({se} failed, see *.err)" if se else ""))
    print(f"Transcribed: {bar(tc, len(vids))}" + (f"  ({te} no audio/failed)" if te else ""))
    print("\nPeople:")
    for p in cfg.people.values():
        n = sum(1 for f in p["refs"].glob("*") if f.suffix.lower() in IMAGE_EXTS) \
            if p["refs"].is_dir() else 0
        print(f"  {p['name']:12s} {n:3d} reference photos  ({p['refs']})")
    for f in ["summary.csv", "matrix.csv", "segments.csv", "index.csv", "refs_report.csv"]:
        q = cfg.out / f
        if q.exists():
            print(f"  {f:16s} updated {time.strftime('%Y-%m-%d %H:%M', time.localtime(q.stat().st_mtime))}")
    nxt = ("scan" if sc + se < len(vids) else "match" if not (cfg.out / "summary.csv").exists()
           else "transcribe" if tc + te < len(vids) and cfg.tr.get("model") else "index")
    print(f"\nSuggested next step:  python3 facefind.py {nxt}")

# ======================================================================= plex


def plex_call(cfg, path, method="GET", **params):
    import urllib.parse
    import urllib.request
    url = cfg.plex["url"].rstrip("/") + path
    q = urllib.parse.urlencode({**params, "X-Plex-Token": cfg.plex["token"]})
    req = urllib.request.Request(url + ("&" if "?" in url else "?") + q, method=method,
                                 headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
    return json.loads(body)["MediaContainer"] if body.strip() else {}


def cmd_plex(cfg, a):
    """Tag each video in Plex with a collection per person who's in it."""
    if not cfg.plex.get("url") or not cfg.plex.get("token"):
        sys.exit("Add a [plex] section to the config with url, token and library.\n"
                 "Find your token: https://support.plex.tv/articles/204059436")
    summ = cfg.out / "summary.csv"
    if not summ.exists():
        sys.exit("No summary.csv yet. Run `python3 facefind.py match` first.")
    min_s = float(cfg.plex.get("min_seconds", 4))
    who = {}   # relpath -> set of names
    with open(summ, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if float(r["seconds_on_screen"]) >= min_s:
                who.setdefault(r["file"], set()).add(r["person"])
    try:
        secs = plex_call(cfg, "/library/sections").get("Directory", [])
    except Exception as e:
        sys.exit(f"Couldn't reach Plex at {cfg.plex['url']}: {e}")
    lib = cfg.plex.get("library", "")
    sec = next((d for d in secs if d["title"].lower() == lib.lower()), None)
    if not sec:
        sys.exit(f"No Plex library called '{lib}'. You have: " + ", ".join(d["title"] for d in secs))
    items = plex_call(cfg, f"/library/sections/{sec['key']}/all").get("Metadata", [])
    by_name = {}
    for r in who:
        by_name.setdefault(Path(r).name.lower(), []).append(r)
    tagged = unmatched = 0
    print(f"Plex library '{sec['title']}': {len(items)} items, {len(who)} videos with people\n")
    for it in items:
        files = [pt.get("file", "") for m in it.get("Media", []) for pt in m.get("Part", [])]
        r = None
        for f in files:   # Plex's path differs per machine; match on the path's tail
            f = f.replace("\\", "/")
            r = next((c for c in by_name.get(Path(f).name.lower(), [])
                      if f.lower().endswith("/" + c.lower()) or f.lower() == c.lower()), None)
            if r:
                break
        if not r:
            unmatched += 1
            continue
        have = {c["tag"] for c in plex_call(cfg, f"/library/metadata/{it['ratingKey']}")
                .get("Metadata", [{}])[0].get("Collection", [])}
        want = have | who[r]
        if want == have:
            continue
        print(f"  {r}: + {', '.join(sorted(want - have))}")
        if not a.dry_run:
            params = {"type": {"movie": 1, "episode": 4, "clip": 12}.get(it.get("type"), 1),
                      "id": it["ratingKey"], "collection.locked": 1}
            for i, c in enumerate(sorted(want)):   # Plex wants the full list, not a delta
                params[f"collection[{i}].tag.tag"] = c
            plex_call(cfg, f"/library/sections/{sec['key']}/all", method="PUT", **params)
        tagged += 1
    print(f"\n{'Would tag' if a.dry_run else 'Tagged'} {tagged} videos. "
          f"({unmatched} Plex items had nobody in them, or aren't under `videos`.)")

# ======================================================================= reel


def video_date(cfg, r):
    """Best guess at when a video was shot: a date in its path, else its file time."""
    m = re.search(r"((?:19|20)\d\d)[-_. ]?(\d\d)?[-_. ]?(\d\d)?", r)
    if m:
        y, mo, d = m.groups()
        if mo and d and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{mo}-{d}"
        if mo and 1 <= int(mo) <= 12:
            return f"{y}-{mo}"
        return y
    try:
        return time.strftime("%Y-%m-%d", time.localtime((cfg.videos / r).stat().st_mtime))
    except OSError:
        return "?"


def hms(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def cmd_reel(cfg, a):
    """Cut every appearance of one person into one date-ordered video."""
    who = a.person.lower()
    match = [p for k, p in cfg.people.items() if who in (k.lower(), p["name"].lower())]
    if not match:
        sys.exit(f"Don't know '{a.person}'. People in the config: "
                 + ", ".join(f"{k} ({p['name']})" for k, p in cfg.people.items()))
    name = match[0]["name"]
    segf = cfg.out / "segments.csv"
    if not segf.exists():
        sys.exit("No segments.csv yet. Run `python3 facefind.py match` first.")
    with open(segf, encoding="utf-8") as fh:
        segs = [r for r in csv.DictReader(fh) if r["person"] == name]
    segs = [r for r in segs if int(r["length_s"]) >= a.min_length]
    if not segs:
        sys.exit(f"No appearances of {name} at least {a.min_length}s long.")
    clips = []
    for r in segs:
        s0 = max(0, hms(r["start"]) - a.pad)
        s1 = hms(r["end"]) + cfg.interval + a.pad
        clips.append((video_date(cfg, r["file"]), r["file"], s0, min(s1 - s0, a.max_clip)))
    clips.sort()
    # merge clips from the same video that overlap once padded
    merged = []
    for c in clips:
        if merged and merged[-1][1] == c[1] and c[2] <= merged[-1][2] + merged[-1][3]:
            d, f, s, ln = merged[-1]
            merged[-1] = (d, f, s, max(ln, c[2] + c[3] - s))
        else:
            merged.append(c)
    total = sum(c[3] for c in merged)
    print(f"{name}: {len(merged)} clips, {fmt_t(total)} total, "
          f"{merged[0][0]} to {merged[-1][0]}")
    key = next(k for k, p in cfg.people.items() if p is match[0])
    rdir = cfg.out / "reels"
    rdir.mkdir(parents=True, exist_ok=True)
    out = rdir / f"{key}.mp4"
    write_csv(rdir / f"{key}.csv", ["#", "date", "file", "from", "length_s", "reel_at"],
              [[i + 1, d, f, fmt_t(s), round(ln), fmt_t(sum(c[3] for c in merged[:i]))]
               for i, (d, f, s, ln) in enumerate(merged)])
    if a.dry_run:
        print(f"Clip list written to {rdir / (key + '.csv')} (dry run, no video made).")
        return
    W, H = 1280, 720
    vf = (f"scale='trunc(iw*sar/2)*2':ih,setsar=1,scale={W}:{H}:force_original_aspect_ratio=decrease,"
          f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p")
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        parts = []
        for i, (d, f, s, ln) in enumerate(merged, 1):
            src = cfg.videos / f
            if not src.exists():
                print(f"  [{i}/{len(merged)}] missing {f}, skipping")
                continue
            part = os.path.join(td, f"{i:05d}.mp4")
            label = f"{d}  {Path(f).stem}".replace("\\", "").replace(":", "\\:").replace("'", "")
            vfi = vf + (f",drawtext=text='{label}':x=20:y=h-50:fontsize=26:fontcolor=white:"
                        "box=1:boxcolor=black@0.5:boxborderw=8" if a.captions else "")
            cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{s:.2f}", "-t",
                   f"{ln:.2f}", "-i", str(src), "-f", "lavfi", "-t", f"{ln:.2f}", "-i",
                   "anullsrc=r=48000:cl=stereo", "-filter_complex",
                   f"[0:v]{vfi}[v];[0:a]aresample=48000,aformat=channel_layouts=stereo[a]",
                   "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "20", "-c:a", "aac", "-b:a", "160k", part]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:   # no audio track (or drawtext missing): retry with silence
                cmd[cmd.index("-filter_complex") + 1] = f"[0:v]{vf}[v];[1:a]anull[a]"
                p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                print(f"  [{i}/{len(merged)}] couldn't cut {f}: {p.stderr.strip()[-150:]}")
                continue
            parts.append(part)
            print(f"  [{i}/{len(merged)}] {d}  {f} @ {fmt_t(s)} ({ln:.0f}s)")
        if not parts:
            sys.exit("No clips could be cut.")
        lst = os.path.join(td, "list.txt")
        Path(lst).write_text("".join(f"file '{p}'\n" for p in parts))
        p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat",
                            "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart",
                            str(out)], capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"Joining the clips failed: {p.stderr.strip()[-300:]}")
    print(f"\nDone: {out}  (clip list with timestamps: {key}.csv)")

# ======================================================================= run (all of it, for days)


def cmd_run(cfg, a):
    """Every step that still has work, in order. With --watch it never stops:
    a crash in one step is logged, and the loop carries on after a pause."""
    a.redo_thumbs = a.dry_run = a.force = False
    while True:
        steps = [("scan", cmd_scan), ("match", cmd_match)]
        if cfg.tr.get("model"):
            steps.append(("transcribe", cmd_transcribe))
        steps.append(("index", cmd_index))
        if cfg.plex.get("token"):
            steps.append(("plex", cmd_plex))
        for name, fn in steps:
            print(f"\n===== {name} =====")
            try:
                fn(cfg, a)
            except KeyboardInterrupt:
                print("\nStopped. Run again to pick up where it left off.")
                return
            except SystemExit as e:   # a step said "nothing to do" or "fix X first"
                if e.code not in (None, 0):
                    print(f"({name}: {e.code})")
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"{name} hit an error ({e}); carrying on with the next step.")
        if not a.watch:
            print(f"\n{time.ctime()}  all done.")
            return
        print(f"\n{time.ctime()}  sleeping {a.watch:g}h, then checking for new videos...")
        try:
            time.sleep(a.watch * 3600)
        except KeyboardInterrupt:
            return

# ======================================================================= ui

UI_RUNNABLE = ["scan", "match", "transcribe", "index", "plex", "run"]
UI_CSVS = ["summary", "segments", "matrix", "index", "refs_report"]


def cmd_ui(cfg, a):
    import http.server
    import urllib.parse
    jobs = {}   # name -> Popen
    logs = cfg.out / "ui_logs"
    logs.mkdir(exist_ok=True)
    me = Path(__file__).resolve()

    def inside(base, sub):
        f = (base / sub).resolve()
        f.relative_to(base.resolve())   # raises if someone tries ../../
        return f

    def status():
        vids = list_videos(cfg) if cfg.videos.is_dir() else []
        rs = [rel(cfg, v) for v in vids]
        people = []
        for k, p in cfg.people.items():
            chk = cfg.out / "refs_check" / k
            people.append(dict(key=k, name=p["name"], refs_dir=str(p["refs"]),
                               faces=sorted(f.name for f in chk.glob("*.jpg")) if chk.is_dir() else []))
        return dict(
            videos=len(vids), videos_dir=str(cfg.videos), host=HOST,
            scanned=sum((cfg.faces_dir / (r + ".npz")).exists() for r in rs),
            scan_err=sum((cfg.faces_dir / (r + ".npz.err")).exists() for r in rs),
            transcribed=sum((cfg.subs_dir / (r + ".srt")).exists() for r in rs),
            tr_err=sum((cfg.subs_dir / (r + ".err")).exists() for r in rs),
            interval=cfg.interval, people=people, plex=bool(cfg.plex.get("token")),
            reels=sorted(f.name for f in (cfg.out / "reels").glob("*.mp4")),
            jobs={n: (p.poll() is None) for n, p in jobs.items()})

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def send(self, body, ctype="application/json", code=200):
            if not isinstance(body, bytes):
                body = (json.dumps(body) if ctype == "application/json" else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, f):
            ctype = {".jpg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4",
                     ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
                     ".csv": "text/csv"}.get(f.suffix.lower(), "application/octet-stream")
            size = f.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else end
                else:
                    start = size - int(m.group(2))
                end = min(end, size - 1)
            self.send_response(206 if m else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if m:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = fh.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass   # the browser seeked elsewhere

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(u.path)
            try:
                if path == "/":
                    return self.send(UI_HTML, "text/html; charset=utf-8")
                if path == "/api/status":
                    return self.send(status())
                if path.startswith("/api/csv/"):
                    name = path[9:]
                    f = cfg.out / f"{name}.csv"
                    if name not in UI_CSVS or not f.exists():
                        return self.send([])
                    with open(f, encoding="utf-8") as fh:
                        return self.send(list(csv.DictReader(fh)))
                if path.startswith("/api/log/"):
                    f = logs / (path[9:] + ".log")
                    txt = f.read_text(errors="replace")[-20000:] if f.exists() else ""
                    return self.send(txt, "text/plain; charset=utf-8")
                if path.startswith("/out/"):
                    return self.send_file(inside(cfg.out, path[5:]))
                if path.startswith("/video/"):
                    return self.send_file(inside(cfg.videos, path[7:]))
            except (ValueError, OSError):
                pass
            self.send("not found", "text/plain", 404)

        def do_POST(self):
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            if path.startswith("/api/run/"):
                name = path[9:]
                if name not in UI_RUNNABLE:
                    return self.send({"error": "unknown"}, code=400)
                if name in jobs and jobs[name].poll() is None:
                    return self.send({"ok": False, "msg": f"{name} is already running"})
                fh = open(logs / f"{name}.log", "w", encoding="utf-8")
                # its own session: closing the UI doesn't kill a days-long scan
                jobs[name] = subprocess.Popen(
                    [sys.executable, "-u", str(me), name, str(cfg.path)], stdout=fh,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                return self.send({"ok": True})
            if path.startswith("/api/reel/"):
                key = path[10:]
                if key not in cfg.people:
                    return self.send({"error": "unknown"}, code=400)
                fh = open(logs / "reel.log", "w", encoding="utf-8")
                jobs["reel"] = subprocess.Popen(
                    [sys.executable, "-u", str(me), "reel", key, str(cfg.path), "--captions"],
                    stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                return self.send({"ok": True})
            self.send("not found", "text/plain", 404)

    srv = http.server.ThreadingHTTPServer((a.host, a.port), H)
    shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"facefind is open at  http://{shown}:{a.port}   (Ctrl-C to close it)")
    if a.host == "0.0.0.0":
        print(f"Other machines at home: http://{HOST}:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed. (Anything you started from the page keeps running.)")


UI_HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>facefind</title>
<style>
:root{--bg:#faf8f5;--card:#fff;--ink:#222;--mut:#777;--acc:#2a6f62;--line:#e6e1da;--warn:#b5532b}
@media (prefers-color-scheme:dark){:root{--bg:#1b1a19;--card:#262523;--ink:#eee;--mut:#999;--acc:#6cc1ae;--line:#3a3835;--warn:#e98a5f}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:16px 20px 0}h1{margin:0;font-size:22px}h1 small{color:var(--mut);font-weight:400;font-size:14px}
nav{display:flex;gap:4px;padding:12px 16px;flex-wrap:wrap;border-bottom:1px solid var(--line)}
nav button{border:0;background:none;padding:8px 14px;border-radius:8px;cursor:pointer;color:var(--ink);font-size:15px}
nav button.on{background:var(--acc);color:#fff}
main{padding:16px 20px;max-width:1200px}section{display:none}section.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
.bar{height:10px;background:var(--line);border-radius:5px;overflow:hidden;margin:6px 0 2px}.bar i{display:block;height:100%;background:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.mut{color:var(--mut)}.warn{color:var(--warn)}
button.go{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin:3px}
button.go:disabled{opacity:.5}
input,select{font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
table{border-collapse:collapse;width:100%}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
tr.click{cursor:pointer}tr.click:hover{background:var(--line)}
.faces img{width:72px;height:72px;border-radius:8px;margin:2px;object-fit:cover}.faces img.bad{outline:3px solid var(--warn);opacity:.6}
.thumb{width:100%;border-radius:8px;cursor:pointer;display:block}
a{color:var(--acc)}.pcard{display:flex;gap:14px;align-items:center;cursor:pointer}.pcard:hover{border-color:var(--acc)}
.av{width:64px;height:64px;border-radius:50%;object-fit:cover;background:var(--line);flex:none}.big .av{width:96px;height:96px}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin:8px 0 18px}.pager button{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer}.pager button:disabled{opacity:.4;cursor:default}
.chips span{display:inline-block;border:1px solid var(--line);border-radius:12px;padding:1px 8px;margin:2px;font-size:13px;cursor:pointer}.chips span:hover{background:var(--acc);color:#fff}.chips span.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.bar2{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
pre{background:var(--bg);padding:10px;border-radius:8px;max-height:320px;overflow:auto;white-space:pre-wrap;font-size:12px}
#player{position:fixed;inset:0;background:#000c;display:none;align-items:center;justify-content:center;padding:16px;z-index:9}
#player div{max-width:960px;width:100%}#player video{width:100%;max-height:80vh;background:#000}
#player p{color:#fff}
</style></head><body>
<header><h1>facefind <small id="sub"></small></h1></header>
<nav id="tabs"></nav>
<main>
<section id="home"></section>
<section id="people"></section>
<section id="videos"><div class="card bar2"><select id="vp"></select><select id="vs"><option value="time">Most screen time</option><option value="date">Oldest first</option><option value="file">By file name</option></select><input id="vq" placeholder="filter by file name"><span id="vn" class="mut"></span></div><div id="vt"></div><div class="grid" id="vg"></div><div id="vb"></div></section>
<section id="search"><div class="card"><input id="sq" placeholder='what was said: birthday   cake or candles   "happy birthday"   -grandma' style="width:100%">
<div class="bar2" style="margin-top:10px"><span class="mut">Who:</span><span id="spp" class="chips"></span>
<select id="sm"><option value="together">on screen together</option><option value="video">in the same video</option><option value="any">any of them</option></select>
<span id="sn" class="mut"></span></div></div><div id="stp"></div><div class="card"><table id="st"></table></div><div id="sbp"></div></section>
<section id="reels"></section>
</main>
<div id="player" onclick="if(event.target===this)closeP()"><div><video id="pv" controls></video><p id="pt"></p></div></div>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const secs=t=>{const p=(t||'0:0:0').split(':').map(Number);return p[0]*3600+p[1]*60+p[2]};
const enc=p=>p.split('/').map(encodeURIComponent).join('/');
const T={home:'Home',people:'People',videos:'Videos',search:'Search',reels:'Highlight reels'};
let S={},cache={};
$('#tabs').innerHTML=Object.entries(T).map(([k,v])=>`<button data-t="${k}">${v}</button>`).join('');
$('#tabs').onclick=e=>{if(e.target.dataset.t)show(e.target.dataset.t)};
function show(h){const [t,arg]=h.split('/');if(!T[t])return show('home');
 document.querySelectorAll('section,nav button').forEach(x=>x.classList.toggle('on',x.id===t||x.dataset.t===t));
 if(location.hash.slice(1)!==h)location.hash=h;
 if(t==='people')arg?loadPerson(decodeURIComponent(arg)):loadPeople();
 if(t==='videos')loadVideos();if(t==='search')loadSearch();window.scrollTo(0,0)}
// ---- paging: render(page) draws a page; pager() draws Prev / Page x of y / Next
function pager(el,total,per,page,go){const n=Math.ceil(total/per);if(n<=1){el.innerHTML='';return}
 el.className='pager';el.innerHTML=`<button ${page<=1?'disabled':''}>‹ Prev</button><span class="mut">Page ${page} of ${n}</span><button ${page>=n?'disabled':''}>Next ›</button>`;
 const [p,,x]=el.children;p.onclick=()=>{go(page-1);el.scrollIntoView({block:'nearest'})};x.onclick=()=>{go(page+1)}}
function guessDate(f){const m=f.match(/((?:19|20)\d\d)(?:[-_. ]?(\d\d))?(?:[-_. ]?(\d\d))?/);return m?[m[1],m[2],m[3]].filter(Boolean).join('-'):''}
const thumbOf=r=>r.thumbnail?'/out/'+enc('thumbs/'+r.thumbnail.split('thumbs/').pop()):'';
const q1=s=>String(s).replace(/\\/g,'\\\\').replace(/'/g,"\\'");
function vcard(r,segs){const th=thumbOf(r),d=guessDate(r.file);
 return `<div class="card">${th?`<img loading="lazy" class="thumb" src="${th}" onclick="play('${esc(q1(r.file))}',${secs(r.best_at)},'${esc(r.person)} @ ${r.best_at}')">`:''}
 <b>${esc(r.person)}</b> · ${r.seconds_on_screen}s on screen${d?' · '+d:''}<br><span class="mut">${esc(r.file)}</span>
 ${segs?`<div class="chips">${segs.map(g=>`<span title="play from here" onclick="play('${esc(q1(r.file))}',${Math.max(0,secs(g.start)-1)},'${esc(r.person)} @ ${g.start}')">▶ ${g.start}</span>`).join('')}</div>`:`<br><span class="mut">${r.appearances} appearances · first at ${r.first_seen}</span>`}</div>`}
function sortRows(rows,how){const k={time:(a,b)=>b.seconds_on_screen-a.seconds_on_screen,date:(a,b)=>(guessDate(a.file)||'9').localeCompare(guessDate(b.file)||'9')||a.file.localeCompare(b.file),file:(a,b)=>a.file.localeCompare(b.file)}[how];return rows.slice().sort(k)}
const SORT='<option value="time">Most screen time</option><option value="date">Oldest first</option><option value="file">By file name</option>';
function avatar(p){const f=p.faces.find(f=>!f.startsWith('NOT_USED'));return f?`<img class="av" src="/out/refs_check/${p.key}/${encodeURIComponent(f)}">`:'<div class="av"></div>'}
async function loadPeople(){const sum=await csv('summary');
 $('#people').innerHTML='<div class="grid">'+S.people.map(p=>{const mine=sum.filter(r=>r.person===p.name),t=mine.reduce((a,r)=>a+ +r.seconds_on_screen,0);
  return `<div class="card pcard" onclick="show('people/${p.key}')">${avatar(p)}<div><b style="font-size:17px">${esc(p.name)}</b><br>
  <span class="mut">${mine.length} videos · ${fmt(t)} on screen</span></div></div>`}).join('')+'</div>'}
const fmt=t=>{t=Math.round(t);const h=Math.floor(t/3600),m=Math.floor(t%3600/60);return h?`${h}h ${m}m`:m?`${m}m ${t%60}s`:`${t}s`};
async function loadPerson(key){const p=S.people.find(x=>x.key===key);if(!p)return show('people');
 const [sum,seg,rep]=await Promise.all([csv('summary'),csv('segments'),csv('refs_report')]);
 const mine=sum.filter(r=>r.person===p.name),bad=rep.filter(r=>r.person===p.name&&!r.verdict.startsWith('ok'));
 const t=mine.reduce((a,r)=>a+ +r.seconds_on_screen,0);
 $('#people').innerHTML=`<p><a href="#people">‹ Everyone</a></p>
 <div class="card pcard big" style="cursor:default">${avatar(p)}<div><b style="font-size:22px">${esc(p.name)}</b><br>
 <span class="mut">${mine.length} videos · ${fmt(t)} on screen · ${seg.filter(g=>g.person===p.name).length} appearances</span><br>
 <button class="go" onclick="fetch('/api/reel/${p.key}',{method:'POST'}).then(()=>alert('Making the reel — it will appear under Highlight reels.'))">Make highlight reel</button></div></div>
 <details class="card"><summary><b>Reference faces</b> <span class="mut">(${p.faces.filter(f=>!f.startsWith('NOT_USED')).length} used${bad.length?`, <span class="warn">${bad.length} set aside</span>`:''})</span></summary>
 <div class="faces">${p.faces.map(f=>`<img loading="lazy" class="${f.startsWith('NOT_USED')?'bad':''}" title="${esc(f)}" src="/out/refs_check/${p.key}/${encodeURIComponent(f)}">`).join('')||'<p class="mut">No faces yet — add photos, then Match faces.</p>'}</div>
 ${bad.length?`<p class="warn">Not used: ${bad.map(r=>esc(r.photo)+' ('+esc(r.verdict)+')').join(', ')}</p>`:''}<p class="mut">Photos go in ${esc(p.refs_dir)}</p></details>
 <div class="card bar2"><select id="pps">${SORT}</select><input id="ppq" placeholder="filter by file name"><span id="ppn" class="mut"></span></div>
 <div id="ppt"></div><div class="grid" id="ppg"></div><div id="ppb"></div>`;
 const segsBy={};for(const g of seg)if(g.person===p.name)(segsBy[g.file]??=[]).push(g);
 const draw=page=>{const q=$('#ppq').value.toLowerCase(),f=sortRows(mine.filter(r=>r.file.toLowerCase().includes(q)),$('#pps').value),per=24;
  $('#ppn').textContent=`${f.length} videos`+(mine.length?'':' — run Match faces first');
  $('#ppg').innerHTML=f.slice((page-1)*per,page*per).map(r=>vcard(r,segsBy[r.file])).join('');
  for(const el of [$('#ppt'),$('#ppb')])pager(el,f.length,per,page,draw)};
 $('#pps').onchange=$('#ppq').oninput=()=>draw(1);draw(1)}
async function csv(n){return cache[n]??=await (await fetch('/api/csv/'+n)).json()}
function play(file,t,label){const v=$('#pv');v.src='/video/'+enc(file);$('#pt').textContent=label||file;$('#player').style.display='flex';
 v.onloadedmetadata=()=>{v.currentTime=t;v.play()};v.onerror=()=>{$('#pt').textContent=file+' — this browser can\'t play this kind of file (try Plex or VLC at '+label+')'}}
function closeP(){const v=$('#pv');v.pause();v.removeAttribute('src');$('#player').style.display='none'}
document.onkeydown=e=>{if(e.key==='Escape')closeP()};
async function run(n){const r=await (await fetch('/api/run/'+n,{method:'POST'})).json();if(!r.ok&&r.msg)alert(r.msg);cache={};setTimeout(refresh,500)}
function bar(a,b){return `<div class="bar"><i style="width:${b?100*a/b:0}%"></i></div><span class="mut">${a} of ${b}</span>`}
const JOB={scan:'Scan new videos',match:'Match faces',transcribe:'Transcribe',index:'Build index',plex:'Update Plex',run:'Do everything'};
async function refresh(){
 S=await (await fetch('/api/status')).json();
 $('#sub').textContent=`${S.videos} videos · ${S.host}`;
 const running=Object.entries(S.jobs).filter(([k,v])=>v).map(([k])=>k);
 let h=`<div class="card"><b>Faces scanned</b>${bar(S.scanned,S.videos)}${S.scan_err?` <span class="warn">· ${S.scan_err} couldn't be read</span>`:''}
  <br><br><b>Transcribed</b>${bar(S.transcribed,S.videos)}${S.tr_err?` <span class="mut">· ${S.tr_err} with no audio</span>`:''}</div>
  <div class="card"><b>Start something</b><br>`+Object.entries(JOB).filter(([k])=>k!=='plex'||S.plex).map(([k,v])=>
  `<button class="go" ${running.includes(k)?'disabled':''} onclick="run('${k}')">${running.includes(k)?v+' (running…)':v}</button>`).join('')+
  `<p class="mut">These keep going even if you close this page. Safe to stop and restart any time — finished videos are kept.</p></div>`;
 for(const j of Object.keys(S.jobs)){const t=await (await fetch('/api/log/'+j)).text();
  h+=`<div class="card"><b>${JOB[j]||j}</b> ${S.jobs[j]?'<span class="mut">running</span>':'<span class="mut">finished</span>'}<pre>${esc(t.split('\n').slice(-40).join('\n'))}</pre></div>`}
 $('#home').innerHTML=h;
 const opts='<option value="">Everyone</option>'+S.people.map(p=>`<option>${esc(p.name)}</option>`).join('');
 if(!$('#vp').options.length)$('#vp').innerHTML=opts;
 if(!$('#spp').children.length)$('#spp').innerHTML=S.people.map(p=>`<span data-n="${esc(p.name)}">${esc(p.name)}</span>`).join('');
 $('#reels').innerHTML=`<div class="card"><p>A highlight reel is every clip of one person, oldest first, in one video.</p>`+
  S.people.map(p=>`<button class="go" onclick="fetch('/api/reel/${p.key}',{method:'POST'}).then(()=>setTimeout(refresh,800))">Make ${esc(p.name)}'s reel</button>`).join('')+`</div>`+
  S.reels.map(r=>`<div class="card"><b>${esc(r)}</b><video controls preload="metadata" style="width:100%" src="/out/reels/${encodeURIComponent(r)}"></video></div>`).join('');
}
async function loadVideos(){const rows=await csv('summary');
 const draw=page=>{const p=$('#vp').value,q=$('#vq').value.toLowerCase(),per=24;
  const f=sortRows(rows.filter(r=>(!p||r.person===p)&&r.file.toLowerCase().includes(q)),$('#vs').value);
  $('#vn').textContent=`${f.length} results`+(rows.length?'':' — run Match faces first');
  $('#vg').innerHTML=f.slice((page-1)*per,page*per).map(r=>vcard(r)).join('');
  for(const el of [$('#vt'),$('#vb')])pager(el,f.length,per,page,draw)};
 $('#vp').onchange=$('#vq').oninput=$('#vs').onchange=()=>draw(1);draw(1)}
// ---- search. Words: all must appear; "or" between alternatives; "quoted phrase"; -word excludes.
function parseQ(q){return q.toLowerCase().split(/\s+or\s+/).map(alt=>{const t=[],x=[];
 for(const m of alt.matchAll(/(-?)"([^"]+)"|(-?)(\S+)/g)){const neg=m[1]||m[3],w=m[2]||m[4];if(w&&w!=='-')(neg?x:t).push(w)}
 return {t,x}}).filter(a=>a.t.length||a.x.length)}
const hit=(alts,said)=>{said=said.toLowerCase();return alts.some(a=>a.t.every(w=>said.includes(w))&&!a.x.some(w=>said.includes(w)))};
// intersect sorted interval lists: [[s,e],...]
function inter(A,B){const o=[];for(const [a0,a1] of A)for(const [b0,b1] of B){const s=Math.max(a0,b0),e=Math.min(a1,b1);if(s<e)o.push([s,e])}return o.sort((x,y)=>x[0]-y[0])}
const SLACK=2;   // seconds of leeway when matching a spoken line to who was on screen
const hms=t=>{t=Math.round(t);return `${Math.floor(t/3600)}:${String(Math.floor(t%3600/60)).padStart(2,'0')}:${String(t%60).padStart(2,'0')}`};
async function loadSearch(){const rows=await csv('index');
 const alts=parseQ($('#sq').value.trim()),P=[...$('#spp').querySelectorAll('.on')].map(x=>x.dataset.n),mode=$('#sm').value;
 $('#sm').style.display=P.length>1?'':'none';
 // who is on screen when: file -> person -> [[s,e]]
 // a face seen at the last sample is on screen until about the next sample
 const I=S.interval||2,seg={};for(const r of rows)if(r.type!=='speech')((seg[r.file]??={})[r.who]??=[]).push([secs(r.start),secs(r.end)+I]);
 const files=Object.keys(seg).filter(f=>P.every(p=>seg[f][p]));
 let f=[];
 if(P.length){
  if(mode==='any'){const W=new Set(P);
   f=rows.filter(r=>r.type!=='speech'&&W.has(r.who)).map(r=>({file:r.file,t:secs(r.start),when:r.start,what:`<b>${esc(r.who)}</b> on screen until ${r.end}`,iv:[[secs(r.start),secs(r.end)+I]]}))}
  else if(mode==='video'||P.length===1){
   f=files.map(fl=>{const first=Math.min(...P.map(p=>seg[fl][p][0][0]));
    return {file:fl,t:first,when:hms(first),what:P.map(p=>`<b>${esc(p)}</b> ${seg[fl][p].length}×`).join(' · '),iv:P.length===1?seg[fl][P[0]]:[[0,1e9]]}})}
  else{for(const fl of files){let iv=seg[fl][P[0]];for(const p of P.slice(1))iv=inter(iv,seg[fl][p]);
    for(const [a,b] of iv)
     f.push({file:fl,t:a,when:hms(a),what:`<b>${P.map(esc).join(' + ')}</b> together for ${Math.round(b-a)}s`,iv:[[a,b]]})}}
  if(alts.length){   // words too: lines said during those moments
   const by={};for(const m of f)(by[m.file]??=[]).push(...m.iv);
   f=rows.filter(r=>r.type==='speech'&&by[r.file]&&hit(alts,r.said)&&by[r.file].some(([a,b])=>secs(r.start)<=b+SLACK&&secs(r.end)>=a-SLACK))
    .map(r=>({file:r.file,t:secs(r.start),when:r.start,what:'“'+esc(r.said)+'”'}))}
 }else if(alts.length)f=rows.filter(r=>r.type==='speech'&&hit(alts,r.said)).map(r=>({file:r.file,t:secs(r.start),when:r.start,what:'“'+esc(r.said)+'”'}));
 f.sort((a,b)=>a.file.localeCompare(b.file)||a.t-b.t);
 $('#sn').textContent=!rows.length?'— run Build index first':(alts.length||P.length)?`${f.length} matches`+(P.length>1&&mode==='video'?` (${f.length} videos)`:''):'type words, pick people, or both';
 const draw=page=>{const per=100;
  $('#st').innerHTML='<tr><th>File</th><th>When</th><th>What</th></tr>'+f.slice((page-1)*per,page*per).map(r=>
  `<tr class="click" onclick="play('${esc(q1(r.file))}',${Math.max(0,r.t-2)},'${esc(r.file)} @ ${r.when}')"><td>${esc(r.file)}</td><td>${r.when}</td><td>${r.what}</td></tr>`).join('');
  for(const el of [$('#stp'),$('#sbp')])pager(el,f.length,per,page,draw)};
 draw(1)}
$('#spp').onclick=e=>{if(e.target.dataset.n){e.target.classList.toggle('on');loadSearch()}};
$('#sm').onchange=loadSearch;
$('#sq').oninput=loadSearch;
const ready=refresh();setInterval(()=>{if(location.hash.slice(1)==='home'||!location.hash)refresh()},5000);
window.onhashchange=()=>show(location.hash.slice(1)||'home');
ready.then(()=>show(location.hash.slice(1)||'home'));
</script></body></html>"""

# ======================================================================= main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", metavar="command")

    def cmd(name, help):
        p = sub.add_parser(name, help=help, description=help)
        p.add_argument("config", nargs="?", default=DEFAULT_CONFIG,
                       help=f"config file (default: {DEFAULT_CONFIG})")
        return p
    cmd("init", "create facefind.toml and the reference photo folders")
    cmd("models", "download the face models").add_argument(
        "--whisper", action="store_true", help="also get the whisper model for transcripts")
    cmd("doctor", "check that everything is set up, and say how to fix what isn't")
    cmd("status", "show how far along everything is")
    cmd("refs", "pull reference photos from a Google Takeout").add_argument(
        "--force", action="store_true", help="redo Takeout refs")
    p = cmd("scan", "SLOW: find every face in every video (run once, resumable)")
    p.add_argument("--limit", type=int, default=0, help="only do N videos (test run)")
    p.add_argument("--retry-errors", action="store_true", help="retry videos that failed")
    cmd("match", "FAST: who is in which video -> spreadsheets").add_argument(
        "--redo-thumbs", action="store_true", help="regenerate thumbnails")
    p = cmd("transcribe", "SLOW: whisper.cpp subtitles for every video")
    p.add_argument("--limit", type=int, default=0, help="only do N videos (test run)")
    p.add_argument("--retry-errors", action="store_true", help="retry videos that failed")
    cmd("index", "one master spreadsheet: who's on screen + what was said")
    cmd("plex", "add a Plex collection per person (Dad, Rory...) to each video").add_argument(
        "--dry-run", action="store_true", help="show what would change, change nothing")
    p = cmd("run", "do everything that still needs doing: scan, match, transcribe, index")
    p.add_argument("--watch", type=float, default=0, metavar="HOURS",
                   help="keep going: check for new videos every HOURS")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p = cmd("ui", "open the web page (status, people, search, play clips)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 to reach it from other machines at home")
    p = sub.add_parser("reel", help="cut one person's appearances into a single video",
                       description="Cut one person's appearances into one date-ordered video.")
    p.add_argument("person", help="the person's key or name, e.g. dad")
    p.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    p.add_argument("--pad", type=float, default=2, help="seconds added before/after each clip (2)")
    p.add_argument("--min-length", type=int, default=2, help="skip appearances shorter than this (2s)")
    p.add_argument("--max-clip", type=float, default=60, help="cap each clip at this many seconds (60)")
    p.add_argument("--captions", action="store_true", help="burn in the date and file name")
    p.add_argument("--dry-run", action="store_true", help="just write the clip list CSV")
    a = ap.parse_args()
    if not a.command:
        ap.print_help()
        print("\nNew here? Start with:  python3 facefind.py init")
        return
    if a.command == "init":
        return cmd_init(a)
    cfg = Cfg(a.config)
    cfg.out.mkdir(parents=True, exist_ok=True)
    if a.command in ("scan", "transcribe", "match", "run", "plex", "refs"):
        sys.stdout = Tee(sys.stdout, cfg.out / "facefind.log")
    {"refs": cmd_refs, "scan": cmd_scan, "match": cmd_match, "transcribe": cmd_transcribe,
     "index": cmd_index, "models": cmd_models, "doctor": cmd_doctor, "status": cmd_status,
     "reel": cmd_reel, "plex": cmd_plex, "run": cmd_run, "ui": cmd_ui}[a.command](cfg, a)


if __name__ == "__main__":
    main()
