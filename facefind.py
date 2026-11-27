#!/usr/bin/env python3
"""
facefind - find who's in your home videos, and what they said.

Commands (all driven by one config file, see facefind.toml):

  python3 facefind.py refs       facefind.toml   # pull reference photos from a Google Takeout
  python3 facefind.py scan       facefind.toml   # SLOW: decode every video, save every face
  python3 facefind.py match      facefind.toml   # FAST: who is in which video -> spreadsheets
  python3 facefind.py transcribe facefind.toml   # SLOW: whisper.cpp subtitles for every video
  python3 facefind.py index      facefind.toml   # one master spreadsheet: who + what was said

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
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".mpg", ".mpeg", ".mts", ".m2ts",
              ".ts", ".dv", ".wmv", ".3gp", ".flv", ".webm", ".vob", ".mod", ".tod"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DET_MODEL = "face_detection_yunet_2023mar.onnx"
REC_MODEL = "face_recognition_sface_2021dec.onnx"

# ======================================================================= config


class Cfg:
    def __init__(self, path):
        base = Path(path).resolve().parent
        c = tomllib.loads(Path(path).read_text())
        P = lambda v: (base / Path(v).expanduser()).resolve()
        self.videos = P(c["videos"])
        self.out = P(c.get("out", "facefind_out"))
        self.models = P(c.get("models", "models"))
        self.tmp = str(P(c["tmp"])) if c.get("tmp") else None
        s = c.get("scan", {})
        self.interval = float(s.get("interval", 2.0))
        self.workers = int(s.get("workers", max(1, (os.cpu_count() or 2) // 2)))
        self.max_width = int(s.get("max_width", 1280))
        self.det_score = float(s.get("det_score", 0.7))
        self.min_face_scan = int(s.get("min_face", 24))
        m = c.get("match", {})
        self.threshold = float(m.get("threshold", 0.36))
        self.min_face = int(m.get("min_face", 36))
        self.thumbs = bool(m.get("thumbnails", True))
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


def fmt_t(sec):
    sec = int(round(sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

# ======================================================================= faces


def load_models(models_dir, det_score):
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
        r = subprocess.run(cmd, capture_output=True, text=True)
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
    todo = []
    for v in vids:
        d = cfg.faces_dir / (rel(cfg, v) + ".npz")
        err = d.with_name(d.name + ".err")
        if d.exists() or (err.exists() and not a.retry_errors):
            continue
        todo.append((v, d))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(vids)} videos, {len(vids) - len(todo)} done/skipped, "
          f"{len(todo)} to scan, {cfg.workers} workers.\n")
    if not todo:
        return
    t_start, n, media = time.time(), 0, 0.0
    # spawn, not fork: forking after OpenCV has started threads can deadlock
    with ProcessPoolExecutor(cfg.workers, mp_context=mp.get_context("spawn"),
                             initializer=scan_init, initargs=(cfg.models, cfg.det_score)) as ex:
        futs = {ex.submit(scan_video, v, d, cfg): (v, d) for v, d in todo}
        try:
            for fut in as_completed(futs):
                v, d = futs[fut]
                n += 1
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"error": repr(e)}
                if "error" in r:
                    d.parent.mkdir(parents=True, exist_ok=True)
                    d.with_name(d.name + ".err").write_text(r["error"])
                    print(f"[{n}/{len(todo)}] ERROR {rel(cfg, v)}: {r['error'].splitlines()[-1]}")
                    continue
                media += r["duration"]
                el = time.time() - t_start
                print(f"[{n}/{len(todo)}] {rel(cfg, v)} ({fmt_t(r['duration'])}, {r['faces']} faces)"
                      f"  | {media / max(el, 1):.0f}x realtime, ETA {fmt_t(el / n * (len(todo) - n))}")
        except KeyboardInterrupt:
            print("\nStopping. Finished videos are saved; run scan again to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(1)

# ======================================================================= match


def load_refs(cfg):
    det, rec = load_models(cfg.models, 0.8)
    refs = {}
    for key, p in cfg.people.items():
        chk = cfg.out / "refs_check" / key
        shutil.rmtree(chk, ignore_errors=True)
        chk.mkdir(parents=True, exist_ok=True)
        feats = []
        for f in sorted(p["refs"].glob("*")) if p["refs"].is_dir() else []:
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            img = read_image(f)
            faces = detect(det, img) if img is not None else []
            if len(faces) == 0:
                print(f"  ! {key}: no face in {f.name}")
                continue
            e, crop = embed(rec, img, max(faces, key=lambda x: x[2] * x[3]))
            feats.append(e)
            cv2.imwrite(str(chk / f"{f.stem}.jpg"), crop)
        if feats:
            refs[key] = np.stack(feats)
            print(f"  {p['name']}: {len(feats)} reference faces")
        else:
            print(f"  ! {p['name']}: no usable reference photos in {p['refs']}, skipping")
    if not refs:
        sys.exit("No people with usable reference photos.")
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
                    thumb = tp.as_posix() if tp.exists() and not a.redo_thumbs else thumbnail(
                        cfg, vids[r], bt, bb, d["frame_wh"],
                        f"{names[j]} {bs:.2f} @ {fmt_t(bt)}", tp)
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
            and not (cfg.subs_dir / (rel(cfg, v) + ".err")).exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(vids)} videos, {len(todo)} to transcribe.\n")
    t_start, media = time.time(), 0.0
    for n, v in enumerate(todo, 1):
        r = rel(cfg, v)
        dest = cfg.subs_dir / (r + ".srt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
                wav = os.path.join(td, "a.wav")
                p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(v),
                                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav],
                                   capture_output=True, text=True)
                if not os.path.exists(wav) or os.path.getsize(wav) < 1000:
                    dest.with_name(dest.name[:-4] + ".err").write_text(p.stderr or "no audio")
                    print(f"[{n}/{len(todo)}] no audio: {r}")
                    continue
                dur = (os.path.getsize(wav) - 44) / 32000
                base = os.path.join(td, "out")
                p = subprocess.run([exe, "-m", tr["model"], "-f", wav, "-l", lang, "-t", threads,
                                    "-osrt", "-of", base, "-np"] + extra,
                                   capture_output=True, text=True)
                if not os.path.exists(base + ".srt"):
                    dest.with_name(dest.name[:-4] + ".err").write_text(p.stderr[-2000:])
                    print(f"[{n}/{len(todo)}] ERROR {r}: {p.stderr.strip()[-200:]}")
                    continue
                shutil.copyfile(base + ".srt", dest)
            if sidecar:   # Plex picks up "<video name>.en.srt" next to the video
                sc = v.with_name(v.stem + f".{lang}.srt")
                if not sc.exists():
                    try:
                        shutil.copyfile(dest, sc)
                    except OSError as e:
                        print(f"   (couldn't write Plex sidecar: {e})")
            media += dur
            el = time.time() - t_start
            print(f"[{n}/{len(todo)}] {r} ({fmt_t(dur)})  | {media / max(el, 1):.1f}x realtime,"
                  f" ETA {fmt_t(el / n * (len(todo) - n))}")
        except KeyboardInterrupt:
            print("\nStopping. Run transcribe again to resume.")
            sys.exit(1)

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

# ======================================================================= main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["refs", "scan", "match", "transcribe", "index"])
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=0, help="only do N videos (test run)")
    ap.add_argument("--force", action="store_true", help="refs: redo Takeout refs")
    ap.add_argument("--retry-errors", action="store_true", help="scan: retry failed videos")
    ap.add_argument("--redo-thumbs", action="store_true", help="match: regenerate thumbnails")
    a = ap.parse_args()
    cfg = Cfg(a.config)
    cfg.out.mkdir(parents=True, exist_ok=True)
    {"refs": cmd_refs, "scan": cmd_scan, "match": cmd_match,
     "transcribe": cmd_transcribe, "index": cmd_index}[a.command](cfg, a)


if __name__ == "__main__":
    main()
