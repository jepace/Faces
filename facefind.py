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
    import os as _os
    _os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # hide harmless backend warnings
    _os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")   # not used; its threads can block exit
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
WHISPER_SIZES = {"tiny.en": 75, "base.en": 142, "small.en": 466, "medium.en": 1500}   # MB; bigger = better, slower
DEFAULT_CONFIG = "facefind.toml"

# ======================================================================= config


class Cfg:
    def __init__(self, path):
        path = Path(path)
        if not path.exists():
            sys.exit(f"Can't find the config file '{path}'.\n"
                     f"Make one with:  python3 facefind.py init")
        base = path.resolve().parent
        self.path = Path(os.path.abspath(path))   # always a full path (the wall refuses relative ones)
        try:
            c = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            sys.exit(f"There's a typo in {path}: {e}\n"
                     "(Tip: text values need quotes, like  name = \"Dad\")")
        if "videos" not in c:
            sys.exit(f"{path} needs a line like:  videos = \"/path/to/home-videos\"")
        P = lambda v: (base / Path(v).expanduser()).resolve()
        self.videos = P(c["videos"])
        # more folders of videos (an iPhone dump...). Their videos are named "<folder name>/...",
        # the main folder's keep their plain names, so nothing already done is redone.
        self.roots, seen = [("", self.videos)], {""}
        for x in c.get("more_videos", []) or []:
            root = P(x)
            label = root.name or "videos"
            n = 2
            while label in seen:
                label, n = f"{root.name}{n}", n + 1
            seen.add(label)
            self.roots.append((label, root))
        self.out = P(c.get("out", "facefind_out"))
        self.models = P(c.get("models", "models"))
        # scratch: its own private folder (never all of /tmp: the wall lets facefind write here)
        self.tmp = str(P(c["tmp"])) if c.get("tmp") else \
            os.path.join(tempfile.gettempdir(), f"facefind-{os.getuid() if hasattr(os, 'getuid') else 'user'}")
        try:
            os.makedirs(self.tmp, mode=0o700, exist_ok=True)
            st = os.lstat(self.tmp)
            if not c.get("tmp") and (os.path.islink(self.tmp) or (hasattr(os, "getuid") and st.st_uid != os.getuid())):
                self.tmp = tempfile.mkdtemp(prefix="facefind-")   # someone else's, or a link: make our own
        except OSError:
            pass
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
        self.min_score = float(m.get("min_score", 0.8))   # detector confidence; lower ones are often not faces
        self.people = {}
        for key, p in c.get("people", {}).items():
            self.people[key] = dict(
                name=p.get("name", key),
                refs=P(p.get("refs", f"refs/{key}")),
                google_name=p.get("google_name"),
                threshold=float(p.get("threshold", self.threshold)),
                born=int(p["born"]) if str(p.get("born", "")).isdigit() else None,
                picture=str(p.get("picture", "")))
        self.takeout = c.get("takeout", {})
        if self.takeout.get("path"):
            self.takeout["path"] = P(self.takeout["path"])
        self.plex = c.get("plex", {})
        self.ui = c.get("ui", {})
        self.play_cache_gb = float(self.ui.get("play_cache_gb", 20))
        self.public_url = str(self.ui.get("public_url", "")).rstrip("/")   # what share links start with
        self.notify = c.get("notify", {})
        self.tr = c.get("transcribe", {})
        if self.tr.get("model"):
            self.tr["model"] = str(P(self.tr["model"]))
        self.faces_dir = self.out / "faces"
        self.subs_dir = self.out / "transcripts"
        WRITABLE.extend(Path(x).resolve() for x in [self.out, self.models, self.tmp,
                                                    *(p["refs"] for p in self.people.values())])
        cp = path.resolve()   # the config and the password file, and their atomic-write temp files
        WRITE_FILES.update({cp, cp.with_name(cp.name + ".part"), cp.with_name("facefind.auth"),
                            cp.with_name("facefind.auth.part")})
        READABLE.extend(Path(x).resolve() for x in [cp.parent, *(root for _, root in self.roots)])
        for x in [cp.parent, *(root for _, root in self.roots), self.out, self.models, self.tmp,
                  *(p["refs"] for p in self.people.values())]:   # facefind's own areas: no symlinks inside them
            USER_ROOTS.add((os.path.normpath(os.path.abspath(str(x))), os.path.realpath(str(x))))
        self.wall = bool(c.get("security", {}).get("wall", True))


STILL_EXTS = IMAGE_EXTS | {".heic", ".heif", ".dng", ".gif"}


def list_videos(cfg, everything=False):
    """Every video in every videos folder. Skips the 2-3 second clips iPhones keep next to each
    Live Photo (IMG_1234.MOV beside IMG_1234.HEIC): in a phone dump there are thousands."""
    out = []
    for label, root in cfg.roots:
        if not root.is_dir():
            continue
        files = [p for p in sorted(root.rglob("*")) if not p.name.startswith("._")]
        stills = {(p.parent, p.stem.lower()) for p in files if p.suffix.lower() in STILL_EXTS}
        for p in files:
            if p.suffix.lower() in VIDEO_EXTS and (p.parent, p.stem.lower()) not in stills and p.is_file() \
                    and (everything or wanted(cfg, rel(cfg, p))):
                out.append(p)
    return out


def vpath(cfg, r):
    """A video's name in facefind ("iPhone/2019/IMG_1.MOV") -> where it really is."""
    for label, root in cfg.roots[1:]:
        if r == label or r.startswith(label + "/"):
            return root / r[len(label) + 1:]
    return cfg.videos / r


def inside_video(cfg, r):
    """vpath, refusing anything that escapes its videos folder (../../etc)."""
    q = vpath(cfg, r).resolve()
    for _, root in cfg.roots:
        try:
            q.relative_to(root.resolve())
            return q
        except ValueError:
            pass
    raise ValueError("not inside a videos folder")


def videos_ok(cfg):
    return any(root.is_dir() for _, root in cfg.roots)


def set_only(cfg, paths):
    """--only: limit work to some videos or folders (absolute, or relative to `videos`)."""
    cfg.only = []
    for x in paths or []:
        q = Path(x).expanduser()
        q = q.resolve() if q.is_absolute() or q.exists() else vpath(cfg, x.strip("/")).resolve()
        try:
            r = rel(cfg, q)
        except ValueError:
            sys.exit(f"{x} isn't inside your videos folders ({', '.join(str(r) for _, r in cfg.roots)}).\n"
                     f"Add its folder in Settings (or `more_videos` in the config).")
        if not q.exists():
            sys.exit(f"Can't find {q}")
        cfg.only.append("" if r == "." else r)


def wanted(cfg, r):
    only = getattr(cfg, "only", None)
    return not only or any(o == "" or r == o or r.startswith(o + "/") for o in only)


def rel(cfg, p):
    """A video's name in facefind: relative to its videos folder (stable across Tigger / SMB / NFS
    mounts), with the folder's name in front for the extra folders."""
    p = Path(p)
    for label, root in sorted(cfg.roots[1:], key=lambda x: -len(str(x[1]))):
        for base in {root, root.resolve()}:
            try:
                r = p.relative_to(base).as_posix()
                return label if r == "." else f"{label}/{r}"
            except ValueError:
                pass
    for base in {cfg.videos, cfg.videos.resolve()}:
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            pass
    raise ValueError(f"{p} isn't in a videos folder")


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
    """Copy everything printed into out/facefind.log (time-stamped), so a days-long run
    leaves a record."""
    def __init__(self, stream, path, tag=""):
        self.stream, self.fh, self.bol = stream, open(path, "a", encoding="utf-8", buffering=1), True
        self.tag = tag

    def write(self, s):
        self.stream.write(s)
        try:
            out = []
            for part in s.splitlines(keepends=True):
                if self.bol:
                    out.append(time.strftime("%Y-%m-%d %H:%M:%S ") + self.tag)
                out.append(part)
                self.bol = part.endswith("\n")
            self.fh.write("".join(out))
        except (OSError, ValueError):
            pass

    def flush(self):
        self.stream.flush()


def log_error(cfg, where, extra=""):
    """Full traceback of the exception being handled, into out/errors.log."""
    import traceback
    try:
        with open(cfg.out / "errors.log", "a", encoding="utf-8") as fh:
            fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {HOST} {where} {extra}\n")
            if sys.exc_info()[0] is not None:
                fh.write(traceback.format_exc())
    except OSError:
        pass
    e = sys.exc_info()[1]
    console(f"{where} {extra}".strip() + (f": {type(e).__name__}: {e}" if e else ""))


_said = {}


def added_time(v):
    """When an answer was given ('YYYY-MM-DD HH:MM'); 0 if it wasn't recorded (older rows, hand edits)."""
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return time.mktime(time.strptime((v or "").strip(), fmt))
        except ValueError:
            pass
    return 0


def console(msg):
    """One line on the console (the window facefind runs in), so trouble is visible there too.
    The same message is shown at most once a minute, with a count of how often it happened."""
    msg = " ".join(str(msg).split())[:300]
    n, last = _said.get(msg, (0, 0))
    if time.time() - last < 60:
        _said[msg] = (n + 1, last)
        return
    more = f" (and {n} more times)" if n else ""
    _said[msg] = (0, time.time())
    try:
        print(f"{time.strftime('%H:%M:%S')}  ! {msg}{more}  — details in out/errors.log", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def probe(path):
    """What's in a video file, in one line (codec, size, length) for error reports."""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "format=format_name,duration,size:stream=codec_type,codec_name,width,height,"
                            "sample_rate,channels", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=60)
        j = json.loads(p.stdout or "{}")
        f = j.get("format", {})
        if not f:
            return "unreadable: " + (p.stderr.strip().splitlines() or ["ffprobe says nothing"])[-1][-200:]
        st = ", ".join(f"{x.get('codec_type')}:{x.get('codec_name')}" +
                       (f" {x.get('width')}x{x.get('height')}" if x.get("width") else "")
                       for x in j.get("streams", []))
        return (f"{f.get('format_name')} {float(f.get('duration') or 0):.0f}s "
                f"{int(f.get('size') or 0) / 1e6:.0f}MB [{st}]" + (f" ffprobe: {p.stderr.strip()[-200:]}"
                                                                   if p.stderr.strip() else ""))
    except Exception as e:
        return f"(ffprobe failed: {e})"


def notify(cfg, title, body=""):
    """Phone (ntfy) and/or email. Messages carry counts only, never names or file paths."""
    n = cfg.notify
    title = f"facefind on {HOST}: {title}"
    sent = False
    if n.get("ntfy"):
        import urllib.request
        try:
            req = urllib.request.Request(n["ntfy"], data=(body or title).encode(),
                                         headers={"Title": title.encode("ascii", "replace").decode()})
            urllib.request.urlopen(req, timeout=20).close()
            sent = True
        except Exception as e:
            print(f"   (couldn't send phone notification: {e})")
    if n.get("email_to") and n.get("smtp_host"):
        import smtplib
        from email.message import EmailMessage
        try:
            m = EmailMessage()
            m["Subject"], m["To"] = title, n["email_to"]
            m["From"] = n.get("email_from", n["email_to"])
            m.set_content(body or title)
            port = int(n.get("smtp_port", 587))
            with (smtplib.SMTP_SSL if port == 465 else smtplib.SMTP)(n["smtp_host"], port, timeout=30) as sm:
                if port != 465:
                    sm.starttls()
                if n.get("smtp_user"):
                    sm.login(n["smtp_user"], n.get("smtp_password", ""))
                sm.send_message(m)
            sent = True
        except Exception as e:
            print(f"   (couldn't send email: {e})")
    return sent


def fmt_t(sec):
    sec = int(round(sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def unreadable_videos(cfg, sample=200):
    """Videos this user can't open (a sample, spread over the library) -> (n checked, [names], hint)."""
    import grp
    import pwd
    vids = list_videos(cfg, everything=True)
    pick = vids[::max(1, len(vids) // sample)][:sample]
    bad, links = [], []
    for v in pick:
        try:
            with open(v, "rb") as fh:
                fh.read(1)
        except OSError as e:
            (links if "symbolic link" in str(e) else bad).append(v)
    hint = ""
    if links:
        hint = (f"{len(links)} are symbolic links (e.g. {links[0]}), which facefind refuses inside its folders. "
                "Point `videos` / `more_videos` at the real folders instead. ")
        bad = links + bad
    elif bad:
        try:
            st = bad[0].stat()
            me = pwd.getpwuid(os.geteuid()).pw_name
            g = grp.getgrgid(st.st_gid).gr_name
            hint = (f"{bad[0]} belongs to group '{g}' (mode {oct(st.st_mode & 0o777)}). Let facefind's user in that group "
                    f"(nothing on the read-only media changes):  pw groupmod {g} -m {me}   then restart facefind.")
        except (OSError, KeyError, ImportError):
            hint = "the videos' folders/files aren't readable by this user; add it to their group"
    return len(pick), [rel(cfg, v) for v in bad], hint


def drop_root(config):
    """Never keep running as root. Started as root (e.g. by rc.d), become the user named by
    FACEFIND_USER, or else the owner of the config file; Unix permissions then decide what it can touch
    (the videos only need to be readable). Only if the config itself is root's does it stay root, loudly."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    import pwd
    try:
        who = os.environ.get("FACEFIND_USER")
        u = pwd.getpwnam(who) if who else pwd.getpwuid(Path(config).stat().st_uid)
    except (KeyError, OSError):
        u = None
    if not u or u.pw_uid == 0:
        print("WARNING: facefind is running as root. Give it its own user (see contrib/rc.d/facefind):\n"
              "         anything wrong in it could then only touch facefind's own files.", file=sys.stderr)
        return
    os.setgroups(os.getgrouplist(u.pw_name, u.pw_gid))
    os.setgid(u.pw_gid)
    os.setuid(u.pw_uid)
    os.environ.update(HOME=u.pw_dir, USER=u.pw_name, LOGNAME=u.pw_name)


WRITABLE = []        # folders facefind may write in (out/, refs, models, scratch); set by Cfg
WRITE_FILES = set()  # single files it may write (the config, the password file)
READABLE = []        # extra folders it may read (the videos, its own folder); set by Cfg
USER_ROOTS = set()   # (as written, real) for every facefind area: links inside these are refused


def _under(p, dirs):
    return any(p == d or d in p.parents for d in dirs)


def may_write(path):
    p = Path(path).resolve()
    if WRITABLE and not (_under(p, WRITABLE) or p in WRITE_FILES):
        raise PermissionError(f"facefind won't write outside its own folders: {p}")
    return p


# ---------------------------------------------------------------- the wall
# facefind may run as root. Every file open, listing, delete, rename and program start in this process goes
# through `_wall`: it may READ only the videos, its own folder and what Python/OpenCV need to run, WRITE only
# its out/, refs/, models/, scratch and its config/password files, and START only ffmpeg, ffprobe, nice,
# whisper.cpp and itself. Anything else raises PermissionError (and is logged). ffmpeg runs in its own process,
# outside this wall: for a wall the OS enforces, use the jail (contrib/jail).
_WALL = {"on": False, "progs": set()}
_SYS_READ = ["/dev/null", "/dev/urandom", "/dev/random", "/dev/tty", "/proc", "/sys", "/usr/share", "/usr/local/share",
             "/usr/lib", "/usr/local/lib", "/lib", "/lib64", "/usr/lib64", "/etc/ssl", "/usr/local/etc/ssl",
             "/etc/localtime", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/services",
             "/etc/protocols", "/etc/mime.types", "/usr/local/etc/mime.types", "/etc/httpd/mime.types",
             "/etc/httpd/conf/mime.types", "/etc/apache/mime.types", "/etc/apache2/mime.types",
             "/usr/local/etc/httpd/conf/mime.types", "/etc/pki", "/etc/ca-certificates", "/var/db/zoneinfo",
             "/usr/share/zoneinfo", "/etc/os-release", "/usr/local/etc/fonts", "/etc/fonts", "/etc/ld.so.cache",
             "/etc/gai.conf", "/etc/host.conf", "/etc/locale.alias", "/var/run/ld-elf.so.hints"]
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_RMTREE = __import__("threading").local()   # a folder removal the wall already approved, in this thread


def _wall_read_ok(p):
    sysdirs = [Path(x) for x in _SYS_READ] + [Path(x).resolve() for x in
               {sys.prefix, sys.base_prefix, sys.exec_prefix, *[q for q in sys.path if q]} if x]
    return _under(p, sysdirs) or _under(p, READABLE) or _under(p, WRITABLE) or p in WRITE_FILES \
        or _under(p, [Path(__file__).resolve().parent])


def _wall_path(x):
    """The real location of a path, after the two hard rules: full paths only (no relative paths, no '..'),
    and no symbolic links inside facefind's own areas (videos, results, refs, models, config folder, scratch)."""
    if isinstance(x, int) or x is None:
        return None
    raw = os.fsdecode(x) if isinstance(x, bytes) else os.fspath(x)
    if not os.path.isabs(raw):
        rt = getattr(_RMTREE, "root", None)
        if rt is not None and raw and os.sep not in raw and raw not in (".", ".."):
            return rt / raw   # a bare name inside a folder removal already approved (see shutil.rmtree below)
        _wall_say(f"relative path {raw!r} (full paths only)")
    rt = getattr(_RMTREE, "root", None)
    if rt is not None and not (os.path.realpath(raw) == str(rt) or os.path.realpath(raw).startswith(str(rt) + os.sep)):
        _RMTREE.root = None   # a full path elsewhere: that folder removal has finished
    if ".." in Path(raw).parts:
        _wall_say(f"'..' in {raw!r}")
    lit, real = os.path.normpath(raw), os.path.realpath(raw)
    for root_lit, root_real in USER_ROOTS:
        for root in (root_lit, root_real):
            if lit == root or lit.startswith(root.rstrip(os.sep) + os.sep):
                expect = os.path.join(root_real, os.path.relpath(lit, root)) if lit != root else root_real
                if os.path.normpath(expect) != real:
                    _wall_say(f"symbolic link in {raw!r} (it leads to {real})")
                return Path(real)
    return Path(real)


def _wall_say(what):
    msg = f"facefind's wall blocked: {what}"
    try:
        print(f"{time.strftime('%H:%M:%S')}  ! {msg}", file=sys.__stderr__, flush=True)
    except Exception:
        pass
    raise PermissionError(msg)


def _wall(event, args):
    if not _WALL["on"]:
        return
    if event == "open":
        path, mode, flags = args
        p = _wall_path(path)
        if p is None:
            return
        writing = (mode and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing and not (_under(p, WRITABLE) or p in WRITE_FILES or str(p) == os.devnull):
            _wall_say(f"writing {p}")
        if not writing and not _wall_read_ok(p):
            _wall_say(f"reading {p}")
    elif event in ("os.listdir", "os.scandir"):
        p = _wall_path(args[0] if args and args[0] is not None else os.getcwd())
        if p is not None and not _wall_read_ok(p):
            _wall_say(f"listing {p}")
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime", "os.truncate",
                   "shutil.rmtree", "os.rename", "os.symlink", "os.link"):
        if event == "shutil.rmtree":   # check the folder once; its insides are then removed relative to it
            p = _wall_path(args[0])
            if p is None or not _under(p, WRITABLE):
                _wall_say(f"removing folder {p}")
            _RMTREE.root = p   # set after the check above (which clears it)
            return
        if event in ("os.remove", "os.rmdir") and len(args) > 1 and isinstance(args[1], int) and args[1] >= 0 \
                and not os.path.isabs(os.fsdecode(args[0]) if not isinstance(args[0], int) else "/"):   # dir_fd-relative
            name = os.fsdecode(args[0]) if not isinstance(args[0], int) else ""
            if getattr(_RMTREE, "root", None) is not None and name and "/" not in name and name not in ("..", "."):
                return   # inside the folder removal approved above
            _wall_say(f"{event} {name!r} relative to an open folder")
        _RMTREE.root = None
        for a in (args[:2] if event in ("os.rename", "os.symlink", "os.link") else args[:1]):
            p = _wall_path(a)
            if p is not None and not (_under(p, WRITABLE) or p in WRITE_FILES):
                _wall_say(f"{event} on {p}")
    elif event in ("subprocess.Popen", "os.posix_spawn"):
        exe, argv = args[0], args[1]
        prog = os.fsdecode(exe if exe else (argv[0] if isinstance(argv, (list, tuple)) else str(argv).split()[0]))
        if os.path.basename(prog) not in _WALL["progs"] and os.path.realpath(prog) != os.path.realpath(sys.executable):
            _wall_say(f"starting {prog}")
    elif event in ("os.system", "os.exec", "os.spawn", "os.fork", "os.forkpty", "pty.spawn"):
        _wall_say(event)


def install_wall(cfg):
    """Turn the wall on for this process (and the jobs it starts: they turn on their own). Can't be turned off."""
    if not cfg.wall or _WALL["on"]:
        return
    _WALL["progs"] = {"ffmpeg", "ffprobe", "nice", os.path.basename(str(cfg.tr.get("whisper", "whisper-cli"))),
                      "whisper-cli", os.path.basename(sys.executable)}
    import mimetypes   # warm up what http.server and friends read on first use, before the wall goes up
    mimetypes.init()
    sys.addaudithook(_wall)
    _WALL["on"] = True


def write_csv(path, header, rows):
    may_write(path)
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


def seek_args(t):
    """ffmpeg input options for the exact frame at t: jump fast to a few seconds before, then decode
    up to t. (A plain fast seek lands on a keyframe in camcorder .mts/.ts files: the wrong picture.)"""
    pre = max(0.0, t - 3)
    return ["-ss", f"{pre:.2f}", "-i"], ["-ss", f"{t - pre:.2f}"]


def video_filter(cfg, fps=True):
    vf = "scale='trunc(iw*sar/2)*2':ih,setsar=1"   # un-squish anamorphic DV/SD
    if fps:
        vf += f",fps={1.0 / cfg.interval}"
    # small old video (320/640 wide): enlarge to 960 so faces across the room are big enough to
    # detect; large video: shrink to max_width to keep scanning fast
    lo = min(960, cfg.max_width)
    return vf + f",scale='if(lt(iw,{lo}),{lo},min({cfg.max_width},iw))':-2:flags=bicubic"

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
    try:
        r = _scan_video(path, dest, cfg)
    except Exception:
        import traceback
        r = {"error": traceback.format_exc()}
    if "error" in r:   # enough to diagnose without the file in hand
        r["error"] += f"\n-- file: {probe(path)}"
    return r


def _scan_video(path, dest, cfg):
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
            return {"error": (r.stderr.strip() or "no frames decoded")[-1500:] +
                    f"\n-- command: {' '.join(cmd)}"}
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
                # ffmpeg's fps filter hands over the last frame of each interval-long window centred
                # on i*interval, i.e. the picture from ~i*interval + interval/2: record that time
                T.append(i * cfg.interval + cfg.interval / 2)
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
                frame_wh=np.array(wh, np.int32), interval=np.float32(cfg.interval),
                tmid=np.int8(1))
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
        if getattr(a, "rescan", False) and cfg.only and d.exists():
            d.unlink()     # asked to look at these again
        if d.exists() and err.exists():
            err.unlink()   # an old failure that has since been fixed
        if d.exists() or (err.exists() and not a.retry_errors and not cfg.only):
            continue   # (picked by name with --only: a past failure is retried)
        todo.append((v, d))
    if todo:   # an identical copy of a video that's scanned (or about to be) is skipped, not scanned twice
        names = [rel(cfg, v) for v in vids]
        fps = fingerprints(cfg, names)
        done_fp = {fps[n] for n in names if n in fps and (cfg.faces_dir / (n + ".npz")).exists()}
        keep, n_same = [], 0
        for v, d in todo:
            fp = fps.get(rel(cfg, v))
            if fp and fp in done_fp:
                n_same += 1
                continue
            if fp:
                done_fp.add(fp)
            keep.append((v, d))
        if n_same:
            print(f"  {n_same} video{'s are' if n_same > 1 else ' is'} an identical copy of one already scanned: skipped")
        todo = keep
    if a.limit:
        todo = todo[:a.limit]
    if todo:
        ensure_models(cfg)
        try:   # fail here, once, with a clear message, not in every worker against every video
            load_models(cfg.models, cfg.det_score)
        except cv2.error as e:
            sys.exit(OPENCV_NO_PROTOBUF if "Protobuf" in str(e) else
                     f"OpenCV couldn't load the face models: {e}\nTry deleting {cfg.models} and "
                     f"running again, or make a problem report.")
    print(f"{time.ctime()}  scan on {HOST}: {len(vids)} videos, {len(vids) - len(todo)} done/skipped, "
          f"{len(todo)} to scan, {cfg.workers} workers.\n")
    if not todo:
        return
    t_start, n, media = time.time(), 0, 0.0
    tries, nerr, streak = {}, 0, 0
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
                        nerr, streak = nerr + 1, streak + 1
                        if streak == 5:
                            notify(cfg, "scan: 5 videos failed in a row",
                                   "Is the share still mounted? Run `facefind.py status` to check.")
                        continue
                    streak = 0
                    n += 1
                    release(d)
                    d.with_name(d.name + ".err").unlink(missing_ok=True)   # an old failure is now fixed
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
    if n and not getattr(a, "quiet_notify", False):
        notify(cfg, "scan finished", f"{n - nerr} videos scanned, {nerr} failed, "
                    f"{busy} left to another machine. Took {fmt_t(time.time() - t_start)}.")

# ======================================================================= face database
# Every face from every scan, in a few flat arrays (memory-mapped), so match / review / naming read
# one place instead of thousands of .npz files. Kept up to date from the .npz files (which stay the
# source of truth): new scans are appended, re-scans append a fresh copy and drop the old one,
# and the dead space is compacted now and then. Readers never see a half-written state.


class FaceDB:
    FIELDS = {"emb": ("f2", 128), "t": ("f4", 1), "box": ("f4", 4), "score": ("f2", 1)}

    def __init__(self, cfg):
        self.dir = cfg.out / "facedb"
        self.meta = {"gen": 0, "n": 0, "videos": {}}
        f = self.dir / "meta.json"
        if f.exists():
            try:
                self.meta = json.loads(f.read_text())
            except ValueError:
                pass
        self._open()

    def _path(self, k, gen=None):
        return self.dir / f"{k}.{self.meta['gen'] if gen is None else gen}.bin"

    def _open(self):
        n = self.meta["n"]
        self.a = {}
        for k, (dt, w) in self.FIELDS.items():
            f = self._path(k)
            if n and f.exists():
                arr = np.memmap(f, dtype=dt, mode="r", shape=(n * w,))
                self.a[k] = arr.reshape(n, w) if w > 1 else arr
            else:
                self.a[k] = np.zeros((0, w) if w > 1 else (0,), dt)

    def get(self, r):
        """One video's faces, like its .npz: t, box, emb, score, duration, interval, frame_wh."""
        v = self.meta["videos"].get(r)
        if not v:
            return None
        sl = slice(v["start"], v["start"] + v["n"])
        return {"t": self.a["t"][sl], "box": self.a["box"][sl], "emb": self.a["emb"][sl],
                "score": self.a["score"][sl], "duration": v["duration"], "interval": v["interval"],
                "frame_wh": np.array(v["wh"], np.int32)}

    def names(self):
        return list(self.meta["videos"])

    @staticmethod
    def sync(cfg, quiet=False):
        """Bring the database up to date with the .npz files; returns a fresh FaceDB."""
        db = FaceDB(cfg)
        db.dir.mkdir(parents=True, exist_ok=True)
        lock = db.dir / "update"
        if not claim(lock):          # another job is updating it: use what's there
            return db
        try:
            have = {}
            if cfg.faces_dir.exists():
                for root, _, fs in os.walk(cfg.faces_dir):
                    for fn in fs:
                        if fn.endswith(".npz"):
                            full = os.path.join(root, fn)
                            r = os.path.relpath(full, cfg.faces_dir).replace(os.sep, "/")[:-4]
                            have[r] = (full, os.path.getmtime(full))
            vids = db.meta["videos"]
            gone = [r for r in vids if r not in have]
            new = [r for r in have if r not in vids or abs(vids[r]["mtime"] - have[r][1]) > 1e-3]
            if db.meta.get("tfix") != 1:   # older databases hold times half an interval early: rebuild once
                gone, new = list(vids), list(have)
                vids = {}
                db.meta.update(n=0, gen=db.meta["gen"] + 1, tfix=1)
            if not gone and not new:
                return db
            live = sum(v["n"] for r, v in vids.items() if r not in gone and r not in new)
            if db.meta["n"] and (live + 1) / (db.meta["n"] + 1) < 0.6:   # lots of dead space: rebuild
                vids, gone, new = {}, [], list(have)
                db.meta.update(n=0, gen=db.meta["gen"] + 1)
            for r in gone:
                vids.pop(r, None)
            gen, n = db.meta["gen"], db.meta["n"]
            if len(new) > 200 or (not quiet and len(new) > 20):
                print(f"  Adding {len(new)} scanned videos to the face database (one time; later runs only add new ones)...",
                      flush=True)
            fhs = {k: open(db._path(k, gen), "ab") for k in FaceDB.FIELDS}
            try:
                for i, r in enumerate(sorted(new)):
                    if len(new) > 200 and i and i % 250 == 0:
                        print(f"  face database: {i} of {len(new)} videos added", flush=True)
                    try:
                        d = np.load(have[r][0])
                        k = len(d["t"])
                        fhs["emb"].write(np.asarray(d["emb"], np.float16).reshape(-1, 128).tobytes())
                        t = np.asarray(d["t"], np.float32)
                        if "tmid" not in d.files:   # scanned before the time fix
                            t = t + np.float32(d["interval"]) / 2
                        fhs["t"].write(t.tobytes())
                        fhs["box"].write(np.asarray(d["box"], np.float32).reshape(-1, 4).tobytes())
                        fhs["score"].write(np.asarray(d["score"], np.float16).tobytes())
                        vids[r] = dict(start=n, n=k, mtime=have[r][1], duration=float(d["duration"]),
                                       interval=float(d["interval"]), wh=[int(x) for x in d["frame_wh"]])
                        n += k
                    except Exception:
                        log_error(cfg, "face database", r)
            finally:
                for fh in fhs.values():
                    fh.close()
            db.meta.update(n=n, videos=vids)
            tmp = db.dir / "meta.json.part"
            tmp.write_text(json.dumps(db.meta))
            os.replace(tmp, db.dir / "meta.json")   # readers switch to the new state in one step
            for f in db.dir.glob("*.bin"):           # files of older generations
                if not f.name.endswith(f".{gen}.bin"):
                    f.unlink(missing_ok=True)
        finally:
            release(lock)
        return FaceDB(cfg)


# ======================================================================= match


def choose_ref_faces(cands, agree):
    """cands: one list of (embedding, crop, area) per photo, every face in it.

    Pick the face in each photo that looks most like the person's *other*
    photos, so group shots are safe: in a photo of Dad holding a baby, the
    baby's face won't agree with the rest of Dad's folder, but his will.
    Returns [(chosen_index, agreement or None, ok)] per photo.

    "Agrees" means: looks like its closest few photos, not the average of all of them.
    A person photographed from 0 to 26 years old has baby pictures that look like
    the other baby pictures and nothing like the adult ones; they must not be thrown out.
    """
    n = len(cands)

    def agreement(others, e):   # mean of the best few matches among the other photos
        sims = np.sort(others @ e)[::-1]
        return float(sims[:min(3, len(sims))].mean())
    pick = [max(range(len(c)), key=lambda k: c[k][2]) for c in cands]   # start: largest face
    if n < 3:   # too few photos to vote; trust the largest face
        return [(k, None, True) for k in pick]
    for _ in range(4):
        chosen = np.stack([cands[i][pick[i]][0] for i in range(n)])
        new = []
        for i, c in enumerate(cands):
            others = np.delete(chosen, i, axis=0)
            new.append(int(np.argmax([agreement(others, e) for e, _, _ in c])))
        if new == pick:
            break
        pick = new
    chosen = np.stack([cands[i][pick[i]][0] for i in range(n)])
    out = []
    for i in range(n):
        s = agreement(np.delete(chosen, i, axis=0), chosen[i])
        out.append((pick[i], s, s >= agree))
    if sum(o[2] for o in out) < 2:   # nothing agrees: don't throw the whole folder away
        out = [(k, s, True) for k, s, _ in out]
    return out


def load_refs(cfg, quiet=False):
    """Each person's reference faces. Prints a short summary; details go to refs_report.csv."""
    ensure_models(cfg)
    det_loose, _ = load_models(cfg.models, 0.3)
    if quiet:
        cfg = type("C", (), {**cfg.__dict__, "people": {k: p for k, p in cfg.people.items()
                                                        if p["refs"].is_dir() and any(p["refs"].iterdir())}})()
    det, rec = load_models(cfg.models, 0.8)
    refs, report, unread, aside, empty = {}, [], [], [], []
    for key, p in cfg.people.items():
        chk = cfg.out / "refs_check" / key
        shutil.rmtree(chk, ignore_errors=True)
        chk.mkdir(parents=True, exist_ok=True)
        files, cands = [], []
        for f in sorted(p["refs"].glob("*")) if p["refs"].is_dir() else []:
            if f.suffix.lower() not in IMAGE_EXTS or f.name.startswith("._"):
                continue
            img = read_image(f)
            fp = f.with_suffix(".npy")
            if fp.exists() and img is not None:
                # named from a video: we already know exactly which face it is; don't look for it again
                e = np.load(fp).astype(np.float32).reshape(128)
                crop = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
                files.append(f)
                cands.append([(e / (np.linalg.norm(e) + 1e-9), crop, 1.0)])
                continue
            faces = list(detect(det, img)) if img is not None else []
            if not faces and img is not None:
                # small, soft crops (named from video before fingerprints were kept): enlarge, look
                # harder, and take the face nearest the middle (the crop was centred on it)
                k = max(1.0, 640 / max(img.shape[:2]))
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else img
                cx, cy = img.shape[1] / 2, img.shape[0] / 2
                faces = sorted(detect(det_loose, img), key=lambda x: (x[0] + x[2] / 2 - cx) ** 2 +
                               (x[1] + x[3] / 2 - cy) ** 2)[:1]
            big = [x for x in faces if min(x[2], x[3]) >= 40]   # ignore tiny background faces
            faces = big or faces
            if not faces:
                unread.append(f"{p['name']}: {f.name}")
                report.append([p["name"], f.name, 0, "", "", "no face found"])
                continue
            files.append(f)
            cands.append([(*embed(rec, img, x), float(x[2] * x[3])) for x in faces])
        if not files:
            empty.append(p["name"])
            continue
        feats = []
        for f, c, (k, score, ok) in zip(files, cands, choose_ref_faces(cands, cfg.ref_agree)):
            e, crop, _ = c[k]
            sc = "" if score is None else round(score, 3)
            if ok:
                feats.append(e)
                cv2.imwrite(str(chk / f"{f.stem}.jpg"), crop)
                note = "ok" if len(c) == 1 else f"ok (picked face {k + 1} of {len(c)})"
            else:
                aside.append(f"{p['name']}: {f.name}")
                cv2.imwrite(str(chk / f"NOT_USED_{f.stem}.jpg"), crop)
                note = "doesn't look like the others - not used"
            report.append([p["name"], f.name, len(c), k + 1, sc, note])
        refs[key] = np.stack(feats)
    write_csv(cfg.out / "refs_report.csv",
              ["person", "photo", "faces_in_photo", "face_used", "agreement", "verdict"], report)
    n = sum(len(v) for v in refs.values())
    few = sorted(refs.items(), key=lambda kv: len(kv[1]))[:3]
    few_txt = ", ".join("%s %d" % (cfg.people[k]["name"], len(v)) for k, v in few)
    print(f"  {len(refs)} people, {n} reference faces" + (f" (fewest: {few_txt})" if len(refs) > 3 else ""))
    if aside:
        print(f"  {len(aside)} photo{'s' if len(aside) > 1 else ''} not used because they don't look like the "
              f"rest of that person's (outlined on their People page)")
    if unread:
        print(f"  {len(unread)} photo{'s' if len(unread) > 1 else ''} with no face found (listed in refs_report.csv)")
    if empty and not quiet:
        print(f"  No photos or named faces yet: {', '.join(empty)}")
    return refs


def no_refs_exit():
    sys.exit("Nobody has usable reference photos yet.\n"
             "Put a few photos of each person in their refs/<person>/ folder "
             "(run `python3 facefind.py status` to see which folders).")


CORR_HEADER = ["file", "seconds", "time", "person", "verdict", "added", "box"]


# ======================================================================= duplicates
# The same video can be in two places (an iPhone dump and the main library). Identical files are found
# by a fingerprint (size + three 256 KB samples; cheap even over the network, remembered in
# fingerprints.csv); the same footage saved differently (re-encoded, resized) by its faces: same length,
# the same faces in the same places. One copy is used, the others are skipped. Nothing is deleted.


def file_fingerprint(path, size):
    import hashlib
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as fh:
        for pos in (0, max(0, size // 2 - 131072), max(0, size - 262144)):
            fh.seek(pos)
            h.update(fh.read(262144))
    return h.hexdigest()[:20]


def fingerprints(cfg, names):
    """{video: fingerprint}, reading only files that are new or changed since last time."""
    f = cfg.out / "fingerprints.csv"
    old = {}
    if f.exists():
        old = {r["file"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}
    out, rows, changed = {}, [], False
    for r in names:
        try:
            st = vpath(cfg, r).stat()
        except OSError:
            continue
        o = old.get(r)
        if o and o["size"] == str(st.st_size) and o["mtime"] == str(int(st.st_mtime)):
            fp = o["fp"]
        else:
            try:
                fp = file_fingerprint(vpath(cfg, r), st.st_size)
            except OSError:
                continue
            changed = True
        out[r] = fp
        rows.append([r, st.st_size, int(st.st_mtime), fp])
    moved = find_moves(cfg, old, out)
    if moved:
        follow_moves(cfg, moved)
    # remember every video ever seen (not just this run's): a later move or rename is then recognized
    rows += [[r, o["size"], o["mtime"], o["fp"]] for r, o in old.items() if r not in out and r not in moved]
    if changed or moved or len(rows) != len(old):
        write_csv(f, ["file", "size", "mtime", "fp"], rows)
    return out


def root_of(cfg, r):
    for label, root in cfg.roots[1:]:
        if r == label or r.startswith(label + "/"):
            return root
    return cfg.videos


def find_moves(cfg, old, now):
    """Videos that were moved or renamed: an old name whose file is gone (its folder's drive is there,
    so it's not just offline) and a new name with the same fingerprint. Only one-to-one matches count."""
    gone = {}
    for r, o in old.items():
        if r not in now and root_of(cfg, r).exists() and not vpath(cfg, r).exists():
            gone.setdefault(o["fp"], []).append(r)
    if not gone:
        return {}
    new = {}
    for r, fp in now.items():
        if r not in old:
            new.setdefault(fp, []).append(r)
    return {g[0]: new[fp][0] for fp, g in gone.items() if len(g) == 1 and len(new.get(fp, [])) == 1}


def follow_moves(cfg, moved):
    """Carry everything known about a video to its new name: scan results, transcripts, your answers,
    dates, 'nobody we know', Later, duplicate choices, Faces-to-name examples. Logged in moved.csv."""
    print(f"  {len(moved)} video{'s' if len(moved) != 1 else ''} moved or renamed: keeping what's known about "
          f"{'them' if len(moved) != 1 else 'it'} (see moved.csv)", flush=True)
    for a, b in moved.items():   # files named after the video
        for d in (cfg.faces_dir, cfg.subs_dir):
            src_dir = (d / a).parent
            if not src_dir.is_dir():
                continue
            for f in src_dir.glob(glob_escape(Path(a).name) + ".*"):
                dst = d / (b + f.name[len(Path(a).name):])
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(f, dst)

    def fix_file_col(path, cols=("file",), lists=(), examples=()):
        if not path.exists():
            return
        with open(path, encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            head, rows = rd.fieldnames, list(rd)
        hit = False
        for row in rows:
            for c in cols:
                if row.get(c) in moved:
                    row[c], hit = moved[row[c]], True
            for c in lists:   # "a.mp4;b.mp4"
                v = [moved.get(x, x) for x in (row.get(c) or "").split(";")]
                if ";".join(v) != row.get(c, ""):
                    row[c], hit = ";".join(v), True
            for c in examples:   # "a.mp4@12.0;..."
                v = []
                for x in (row.get(c) or "").split(";"):
                    fn, _, t = x.rpartition("@")
                    v.append(f"{moved[fn]}@{t}" if fn in moved else x)
                if ";".join(v) != row.get(c, ""):
                    row[c], hit = ";".join(v), True
        if hit:
            write_csv(path, head, [[row.get(k, "") for k in head] for row in rows])
    o = cfg.out
    for name in ("corrections.csv", "excluded.csv", "dates.csv", "review_later.csv", "unused_refs.csv",
                 "catalog.csv", "shares.csv", "scores.csv", "summary.csv", "segments.csv", "hits.csv", "index.csv"):
        fix_file_col(o / name)
    fix_file_col(o / "dup_choices.csv", cols=("a", "b"))
    fix_file_col(o / "others.csv", lists=("files",), examples=("examples",))
    fix_file_col(o / "others" / "later" / "later.csv", lists=("files",), examples=("examples",))
    log = o / "moved.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["from", "to", "when"])
        for a, b in moved.items():
            w.writerow([a, b, time.strftime("%Y-%m-%d %H:%M")])


def glob_escape(s):
    return re.sub(r"([*?\[])", r"[\1]", s)


def dup_choices(cfg):
    """Your calls: {file: 'use'} for a copy you picked, and pairs you said aren't duplicates."""
    f = cfg.out / "dup_choices.csv"
    use, notdup = set(), set()
    if f.exists():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["choice"] == "use":
                use.add(r["a"])
            elif r["choice"] == "notdup":
                notdup.add(frozenset((r["a"], r["b"])))
    return use, notdup


def find_dupes(cfg, quiet=False):
    """Work out duplicates.csv; returns {skipped copy: copy that's used}."""
    names = [rel(cfg, v) for v in list_videos(cfg, everything=True)]
    fps = fingerprints(cfg, names)
    use, notdup = dup_choices(cfg)
    sizes = {r: vpath(cfg, r).stat().st_size for r in fps}
    groups = {}
    for r, fp in fps.items():
        groups.setdefault(fp, []).append(r)
    pairs = [(g, "identical file") for g in groups.values() if len(g) > 1]
    # same footage, different file: same length, and moment by moment the same faces
    db = FaceDB(cfg)
    vids = sorted((v["duration"], r) for r, v in db.meta["videos"].items() if v["n"] >= 4 and r in fps)

    def faces(r):
        d = db.get(r)
        e = d["emb"].astype(np.float32)
        return d["t"], e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9), float(d["interval"])

    def same_footage(a, b):
        ta, ea, ia = faces(a)
        tb, eb, _ = faces(b)
        hits = []
        for k in range(len(ta)):   # each face in a: the best match among b's faces at the same moment
            near = np.abs(tb - ta[k]) <= ia * 0.6
            hits.append(float((eb[near] @ ea[k]).max()) if near.any() else 0.0)
        hits = np.array(hits)
        return (hits >= 0.6).mean() >= 0.8 and float(np.median(hits)) >= 0.75
    for i in range(len(vids)):
        for j in range(i + 1, len(vids)):
            if vids[j][0] - vids[i][0] > max(1.5, vids[i][0] * 0.01):
                break
            a, b = vids[i][1], vids[j][1]
            if fps.get(a) != fps.get(b) and frozenset((a, b)) not in notdup and same_footage(a, b) and same_footage(b, a):
                pairs.append(([a, b], "same footage"))
    # merge into groups (a copy of a copy is one group), then pick the copy to use
    parent, how = {}, {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for g, kind in pairs:
        for x in g[1:]:
            if frozenset((g[0], x)) in notdup:
                continue
            parent[find(x)] = find(g[0])
            how[x] = kind
            how.setdefault(g[0], kind)
    clusters = {}
    for x in list(parent):
        clusters.setdefault(find(x), set()).add(x)
    skip, rows = {}, []
    for members in clusters.values():
        members = sorted(members)
        if len(members) < 2:
            continue
        chosen = [m for m in members if m in use]
        main = [m for m in members if "/" not in m or not any(m.startswith(l + "/") for l, _ in cfg.roots[1:])]
        keep = chosen[0] if chosen else max(members, key=lambda m: (m in main, sizes.get(m, 0), -len(m)))
        kf = cfg.faces_dir / (keep + ".npz")
        if not kf.exists():   # the copy to use was never scanned (an identical twin was): same file, same faces
            twin = next((m for m in members if fps.get(m) == fps.get(keep) and (cfg.faces_dir / (m + ".npz")).exists()), None)
            if twin:
                kf.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cfg.faces_dir / (twin + ".npz"), kf.with_name(kf.name + ".part"))
                os.replace(kf.with_name(kf.name + ".part"), kf)
        for m in members:
            if m != keep:
                skip[m] = keep
                rows.append([m, keep, how.get(m, ""), sizes.get(m, 0), sizes.get(keep, 0)])
    write_csv(cfg.out / "duplicates.csv", ["skipped", "same_as", "how", "skipped_size", "used_size"], sorted(rows))
    if rows and not quiet:
        print(f"  {len(rows)} duplicate video{'s' if len(rows) > 1 else ''} (another copy is used instead; see duplicates.csv)")
    return skip


# ======================================================================= catalog
# What you know about a video that the video files can't hold (the drive is read-only): a title, place,
# tags, notes, a favourite star. catalog.csv is the record, keyed by the file's fingerprint as well as its
# name, so an entry finds its video again after the file is moved or renamed on the drive.
CATALOG_COLS = ["file", "fp", "title", "place", "tags", "notes", "favorite", "updated"]


ABOUT_FIELDS = ["aka", "relation", "died", "notes"]


def read_about(cfg):
    """people.csv: what you know about each person (key, aka, relation, died, notes, updated)."""
    f = cfg.out / "people.csv"
    if not f.exists():
        return {}
    return {r["key"]: r for r in csv.DictReader(open(f, encoding="utf-8")) if r.get("key")}


def save_about(cfg, key, fields):
    rows = read_about(cfg)
    row = rows.setdefault(key, {"key": key})
    for k in ABOUT_FIELDS:
        if k in fields:
            row[k] = str(fields[k]).strip()[:5000]
    row["updated"] = time.strftime("%Y-%m-%d %H:%M")
    write_csv(cfg.out / "people.csv", ["key", *ABOUT_FIELDS, "updated"],
              [[r.get(k, "") for k in ["key", *ABOUT_FIELDS, "updated"]] for r in rows.values()])


def read_catalog(cfg, names=None):
    """{video name: entry}. Entries whose file has moved are re-attached by fingerprint."""
    f = cfg.out / "catalog.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    out, lost = {}, []
    for r in rows:
        if names is None or r["file"] in names:
            out[r["file"]] = r
        else:
            lost.append(r)
    if lost and names is not None:
        fpf = cfg.out / "fingerprints.csv"
        byfp = {}
        if fpf.exists():
            for x in csv.DictReader(open(fpf, encoding="utf-8")):
                byfp.setdefault(x["fp"], x["file"])
        moved = False
        for r in lost:
            new = byfp.get(r["fp"])
            if new and new not in out:
                r["file"], moved = new, True
                out[new] = r
        if moved:
            write_catalog(cfg, list(out.values()) + [r for r in lost if r["file"] not in out])
    return out


def write_catalog(cfg, rows):
    write_csv(cfg.out / "catalog.csv", CATALOG_COLS,
              sorted([[r.get(k, "") for k in CATALOG_COLS] for r in rows]))


def dupes(cfg):
    """{skipped copy: copy that's used}, from duplicates.csv (find_dupes writes it)."""
    f = cfg.out / "duplicates.csv"
    if not f.exists():
        return {}
    return {r["skipped"]: r["same_as"] for r in csv.DictReader(open(f, encoding="utf-8"))}


def excluded(cfg):
    """Videos marked 'nobody we know is in here' (a yearbook, a school play...): skipped for faces."""
    f = cfg.out / "excluded.csv"
    if not f.exists():
        return set()
    with open(f, encoding="utf-8") as fh:
        return {r["file"] for r in csv.DictReader(fh)}


def set_excluded(cfg, files, on):
    cur = excluded(cfg)
    cur = (cur | set(files)) if on else (cur - set(files))
    write_csv(cfg.out / "excluded.csv", ["file"], [[f] for f in sorted(cur)])


class SearchIndex:
    """index.csv held in memory (reloaded only when it changes), searched on Tigger so the page
    never downloads the whole thing. Same rules the page used: words with AND, 'or', "phrases",
    -excluded; people on screen together / in the same video / any of them."""
    def __init__(self):
        self.key, self.speech, self.seg = None, [], {}

    def load(self, cfg):
        f = cfg.out / "index.csv"
        key = f.stat().st_mtime if f.exists() else None
        if key == self.key:
            return
        speech, seg = [], {}
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                a, b = hms_to_s(r["start"]), hms_to_s(r["end"])
                if r["type"] == "speech":
                    speech.append((r["file"], a, b, r["start"], r["said"], r["said"].lower()))
                else:
                    seg.setdefault(r["file"], {}).setdefault(r["who"], []).append((a, b + cfg.interval))
        self.key, self.speech, self.seg = key, speech, seg

    @staticmethod
    def parse(q):
        alts = []
        for alt in re.split(r"\s+or\s+", q.lower().strip()):
            t, x = [], []
            for m in re.finditer(r'(-?)"([^"]+)"|(-?)(\S+)', alt):
                neg, w = m.group(1) or m.group(3), m.group(2) or m.group(4)
                if w and w != "-":
                    (x if neg else t).append(w)
            if t or x:
                alts.append((t, x))
        return alts

    def search(self, cfg, q, people, mode, order, dates, proc):
        self.load(cfg)
        alts = self.parse(q)
        hit = lambda said: any(all(w in said for w in t) and not any(w in said for w in x) for t, x in alts)
        out = []
        if people:
            files = [f for f, d in self.seg.items() if all(p in d for p in people)]
            if mode == "any":
                for f, d in self.seg.items():
                    for p in people:
                        for a, b in d.get(p, []):
                            out.append(dict(file=f, t=a, kind="seen", who=[p], until=b, iv=[(a, b)]))
            elif mode == "video" or len(people) == 1:
                for f in files:
                    first = min(self.seg[f][p][0][0] for p in people)
                    out.append(dict(file=f, t=first, kind="video", who=people,
                                    counts=[len(self.seg[f][p]) for p in people],
                                    iv=self.seg[f][people[0]] if len(people) == 1 else [(0, 1e9)]))
            else:
                for f in files:
                    iv = self.seg[f][people[0]]
                    for p in people[1:]:
                        iv = sorted((max(a0, b0), min(a1, b1)) for a0, a1 in iv for b0, b1 in self.seg[f][p]
                                    if max(a0, b0) < min(a1, b1))
                    out += [dict(file=f, t=a, kind="together", who=people, secs=round(b - a), iv=[(a, b)])
                            for a, b in iv]
            if alts:   # words too: lines said during those moments
                by = {}
                for m in out:
                    by.setdefault(m["file"], []).extend(m["iv"])
                out = [dict(file=f, t=a, kind="speech", said=said) for f, a, b, _, said, low in self.speech
                       if f in by and hit(low) and any(a <= y + 2 and b >= x - 2 for x, y in by[f])]
        elif alts:
            out = [dict(file=f, t=a, kind="speech", said=said) for f, a, b, _, said, low in self.speech if hit(low)]
        for m in out:
            m.pop("iv", None)
        # order the videos, then moments within each video by time
        files = list(dict.fromkeys(m["file"] for m in out))

        def dkey(f):
            d, src = dates.get(f, ("", ""))
            return "" if src == "file time" else d
        if order == "recent":
            files.sort(key=lambda f: (-proc.get(f, 0), f))
        elif order in ("newest", "oldest"):
            dated = sorted((f for f in files if dkey(f)), key=lambda f: (dkey(f), f), reverse=order == "newest")
            files = dated + sorted(f for f in files if not dkey(f))
        else:
            files.sort()
        rank = {f: i for i, f in enumerate(files)}
        out.sort(key=lambda m: (rank[m["file"]], m["t"]))
        return out


def crop_path(cfg, file, t, box):
    """Where the Review picture of one appearance is kept (the web page and the thumbs job agree)."""
    import hashlib
    key = hashlib.sha1(f"{file}|{t}|{box}|marked".encode()).hexdigest()[:20]
    return cfg.out / "crops" / f"{key}.jpg"


def cmd_thumbs(cfg, a):
    """Cut the Review face pictures ahead of time, in the order Review shows them."""
    from concurrent.futures import ThreadPoolExecutor
    groups = review_groups(cfg)
    first = [g for grp in groups for g in grp["items"][:6]]           # what each card shows first
    rest = [g for grp in groups for g in grp["items"][6:]]
    todo = [g for g in first + rest if not crop_path(cfg, g["file"], g["peak_at"], g["box"]).exists()
            and not crop_path(cfg, g["file"], g["peak_at"], g["box"]).with_suffix(".failed").exists()]
    print(f"{time.ctime()}  {len(todo)} face pictures to cut for Review"
          + (f" ({len(first) + len(rest) - len(todo)} already done)" if len(todo) < len(first) + len(rest) else ""))
    if not todo:
        return
    t0, done, bad = time.time(), 0, 0

    def one(g):
        dest = crop_path(cfg, g["file"], g["peak_at"], g["box"])
        try:
            ok = grab_face(cfg, vpath(cfg, g["file"]), float(g["peak_at"]), [float(v) for v in g["box"].split()],
                           [int(v) for v in g["frame_wh"].split()], dest, mark=True)
        except Exception as e:
            ok = False
            dest.with_suffix(".failed").write_text(f"{type(e).__name__}: {e}")
        if not ok and not dest.with_suffix(".failed").exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.with_suffix(".failed").write_text(f"ffmpeg couldn't get a frame at {g['peak_at']}s")
        return ok
    try:
        with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as ex:
            for ok in ex.map(one, todo):
                done += 1
                bad += not ok
                if done % 200 == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"[{done}/{len(todo)}] face pictures cut ({bad} couldn't be)  | ETA {fmt_t(el / done * (len(todo) - done))}")
    except KeyboardInterrupt:
        print("\nStopped. Pictures already cut are kept.")


def removed_as_not(cfg, no):
    """Faces you ✕'d on someone's page (kept in refs/<key>/removed/ with their fingerprint) count
    as "not them", exactly like a ✗ answer, so they aren't guessed as that person again."""
    for k, p in cfg.people.items():
        d = p["refs"] / "removed"
        fps = [np.load(f).astype(np.float32).reshape(128) for f in sorted(d.glob("*.npy"))] if d.is_dir() else []
        if fps:
            e = np.stack(fps)
            e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
            no[k] = np.concatenate([no[k], e]) if k in no else e
    return no


def forget_not(cfg, key, fps):
    """You named a face as someone after ✕-ing it on their page: the newer answer wins."""
    d = cfg.people[key]["refs"] / "removed"
    if not d.is_dir() or not len(fps):
        return
    F = np.stack([f / (np.linalg.norm(f) + 1e-9) for f in fps])
    for f in d.glob("*.npy"):
        e = np.load(f).astype(np.float32).reshape(128)
        if (F @ (e / (np.linalg.norm(e) + 1e-9))).max() >= 0.95:
            f.unlink()


def person_score(S):
    """How much a face looks like one person, from its similarities to their reference faces (columns):
    the mean of its 3 closest, not just the closest one. With hundreds of refs, some stranger is always
    close to one of them by chance; being close to several is what a real match looks like."""
    if S.shape[1] <= 1:
        return S.max(1) if S.shape[1] else np.full(len(S), -1.0, np.float32)
    k = min(3, S.shape[1])
    return np.sort(np.partition(S, S.shape[1] - k, axis=1)[:, -k:], axis=1).mean(1)


def facelike(cfg, d, min_px=None, min_score=None):
    """Which detections to trust as faces: big enough, confident, and face-shaped (not a long thin box)."""
    w, h = d["box"][:, 2], d["box"][:, 3]
    ar = w / np.maximum(h, 1)
    return ((np.minimum(w, h) >= (min_px or cfg.min_face)) & (d["score"] >= (min_score or cfg.min_score))
            & (ar >= 0.5) & (ar <= 1.5))


def drop_outliers(cfg, refs, yes_rows=None, say=False):
    """Tagging is error-prone: a face that looks like none of a person's other faces is probably a mistake
    (a wrong ✓, the wrong face in a group answer). Set it aside rather than let it pull in strangers.
    Writes out/unused_refs.csv (person, file, seconds) for the ✓ answers set aside."""
    unused = []
    for k in list(refs):
        R = refs[k].astype(np.float32)
        n = len(R)
        if n < 6:   # too few to vote
            continue
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        S = R @ R.T
        np.fill_diagonal(S, -1)
        agree = np.sort(S, 1)[:, ::-1][:, :3].mean(1)
        keep = agree >= cfg.ref_agree
        if keep.sum() < n / 2:   # most disagree: don't throw the person away, trust them
            continue
        if not keep.all():
            if say:
                print(f"  {cfg.people[k]['name']}: {int((~keep).sum())} face(s) set aside: they don't look like the rest "
                      f"(probably tagged by mistake)")
            rows = (yes_rows or {}).get(k, [])
            off = n - len(rows)            # ✓ answers come after the photos
            for i in np.flatnonzero(~keep):
                if i >= off:
                    c = rows[i - off]
                    unused.append([k, c["file"], c["seconds"]])
            refs[k] = refs[k][keep]
    if yes_rows is not None:
        write_csv(cfg.out / "unused_refs.csv", ["person", "file", "seconds"], unused)


def drop_rejected(cfg, refs, no, say=False):
    """✗ beats ✓: a reference (photo or ✓ face) that is one of that person's ✗ faces stops counting."""
    for k, n in no.items():
        if k in refs:
            keep = (refs[k] @ n.T).max(1) < 0.9
            if not keep.all():
                if say:
                    print(f"  {cfg.people[k]['name']}: {int((~keep).sum())} reference face(s) dropped (you said ✗ on them)")
                refs[k] = refs[k][keep]
                if not len(refs[k]):
                    del refs[k]


def review_clusters(seg_emb, same=0.5):
    """Group appearances guessed as the same person by how alike their faces are -> 'j-k' labels."""
    out, by = [""] * len(seg_emb), {}
    for i, (j, e) in enumerate(seg_emb):
        by.setdefault(j, []).append(i)
    for j, idx in by.items():
        E = np.stack([seg_emb[i][1] for i in idx]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        C = np.zeros_like(E)
        k = 0
        for n, i in enumerate(idx):
            if k:
                sims = C[:k] @ E[n]
                b = int(np.argmax(sims))
                if sims[b] >= same:
                    out[i] = f"{j}-{b}"
                    continue
            C[k] = E[n]
            out[i] = f"{j}-{k}"
            k += 1
    return out


def read_review_later(cfg):
    f = cfg.out / "review_later.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def review_groups(cfg, only_file=None, later=False):
    """Unchecked automatic matches, by the look-alike groups match already worked out
    (segments.csv 'rgroup'), so a stack of strangers mistaken for Ethan is one click."""
    f = cfg.out / "segments.csv"
    if not f.exists():
        return []
    segs = [r for r in csv.DictReader(open(f, encoding="utf-8"))
            if (not only_file or r["file"] == only_file) and r.get("box")]
    names = {p["name"]: k for k, p in cfg.people.items()}
    by = {}
    for c in read_corrections(cfg):
        by.setdefault(c["file"], []).append(c)

    def checked(g):
        k, a, b = names.get(g["person"]), hms_to_s(g["start"]) - 1, hms_to_s(g["end"]) + cfg.interval + 1
        return any(c["person"] in (k, g["person"]) and a <= float(c["seconds"]) <= b for c in by.get(g["file"], []))
    # 'Later': you didn't want to answer these now (not a yes or a no); they wait on their own list
    lat = {}
    for c in read_review_later(cfg):
        lat.setdefault((c["file"], c["person"]), []).append(float(c["seconds"]))

    def put_off(g):
        a, b = hms_to_s(g["start"]) - 1, hms_to_s(g["end"]) + cfg.interval + 1
        return any(a <= t <= b for t in lat.get((g["file"], g["person"]), []))
    grp = {}
    for g in segs:
        if not checked(g) and put_off(g) == later:
            grp.setdefault(g.get("rgroup") or f"{g['person']}|{g['file']}|{g['start']}", []).append(g)
    groups = []
    for m in grp.values():
        m.sort(key=lambda g: -float(g["peak_score"]))
        groups.append(dict(person=m[0]["person"], items=m, videos=len({g["file"] for g in m}),
                           score=round(float(np.mean([float(g["peak_score"]) for g in m])), 3)))
    groups.sort(key=lambda x: -len(x["items"]))
    return groups


def hms_to_s(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def read_corrections(cfg):
    f = cfg.out / "corrections.csv"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r.get("verdict") in ("yes", "no", "noface")]


CORR_LOCK = __import__("threading").RLock()   # answers arrive in parallel: one writer at a time


def add_correction(cfg, file, seconds, person, verdict, box=""):
    """box: "x y w h" of the exact face (from the scan) when the user picked one."""
    with CORR_LOCK:
        _add_correction(cfg, file, seconds, person, verdict, box)


def _add_correction(cfg, file, seconds, person, verdict, box=""):
    f = cfg.out / "corrections.csv"
    if f.exists():   # files from before the box column: add it once
        head = f.read_text(encoding="utf-8").split("\n", 1)[0]
        if "box" not in head.split(","):
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            write_csv(f, CORR_HEADER, [[r.get(k, "") for k in CORR_HEADER] for r in rows])
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(CORR_HEADER)
        w.writerow([file, round(float(seconds), 1), fmt_t(float(seconds)), person, verdict,
                    time.strftime("%Y-%m-%d %H:%M"), box])


def correction_faces(cfg, refs, corr):
    """Turn each ✓/✗ (video, time, person) into the face embedding it points at:
    the face seen nearest that moment that looks most like the person."""
    yes, no, missing, junk, rows = {}, {}, 0, [], {}
    db = FaceDB.sync(cfg, quiet=True)
    for c in corr:
        key = next((k for k, p in cfg.people.items() if c["person"] in (k, p["name"])), None)
        if key is None:
            continue
        d = db.get(c["file"])
        if d is None or not len(d["t"]):
            missing += 1
            continue
        t0 = float(c["seconds"])
        near = np.abs(d["t"] - t0) <= float(d["interval"]) * 0.75 + 0.01
        if not near.any():
            near = np.abs(d["t"] - t0) == np.abs(d["t"] - t0).min()
        E = d["emb"][near].astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        R = refs.get(key)
        if c.get("box"):   # the user pointed at this exact face
            bx = np.array([float(v) for v in c["box"].split()])
            B = d["box"][near]
            e = E[int(np.argmin(np.abs(B - bx).sum(1)))]
        else:              # otherwise: the face at that moment that looks most like them
            if R is not None:
                sims = (E @ R.T).max(1)
                e = E[int(np.argmax(sims))]
                if c["verdict"] == "yes" and sims.max() < cfg.people[key]["threshold"] - 0.08:
                    continue   # nobody there looks like them: probably a mis-click, don't learn from it
            else:
                e = E[0]
        if c["verdict"] == "noface":   # not a face at all (a pattern, a shadow): drop it for everyone
            junk.append(e)
        else:
            (yes if c["verdict"] == "yes" else no).setdefault(key, []).append(e)
            if c["verdict"] == "yes":
                rows.setdefault(key, []).append(c)
    if missing:
        print(f"  ({missing} corrections point at videos that haven't been scanned)")
    correction_faces.junk = np.stack(junk) if junk else None
    correction_faces.rows = rows
    return ({k: np.stack(v) for k, v in yes.items()}, {k: np.stack(v) for k, v in no.items()})


def ffprobe_date(path):
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "format_tags=creation_time,com.apple.quicktime.creationdate,date",
                            "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
        tags = json.loads(p.stdout or "{}").get("format", {}).get("tags", {})
    except Exception:
        return ""
    for k in ("com.apple.quicktime.creationdate", "creation_time", "date"):
        v = tags.get(k) or tags.get(k.upper())
        m = re.match(r"((?:19|20)\d\d)-(\d\d)-(\d\d)", v or "")
        if m and m.group(1) > "1970":
            return "-".join(m.groups())
    return ""


def update_dates(cfg, rels):
    """dates.csv: when each video was shot. Rows you edit (set source to "you") are kept.
    Otherwise: a date in the file/folder name, then the video's own metadata, then file time.
    (Metadata comes after the name because a digitized tape is stamped with the day it was
    digitized, not the day it was filmed.)"""
    f = cfg.out / "dates.csv"
    old = {}
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            old = {r["file"]: r for r in csv.DictReader(fh)}
    rows, probed = [], 0
    for r in rels:
        o = old.get(r)
        if o and (o.get("source") == "you" or o.get("source") in ("name", "metadata")):
            rows.append([r, o["date"], o["source"]])
            continue
        d = path_date(r)
        if d:
            rows.append([r, d, "name"])
            continue
        d = ffprobe_date(vpath(cfg, r))
        probed += 1
        if d:
            rows.append([r, d, "metadata"])
            continue
        try:
            d = time.strftime("%Y-%m-%d", time.localtime(vpath(cfg, r).stat().st_mtime))
        except OSError:
            d = o["date"] if o else ""
        rows.append([r, d, "file time"])
    for r, o in old.items():          # keep rows for videos that are offline right now
        if r not in set(rels):
            rows.append([r, o["date"], o.get("source", "")])
    rows.sort()
    write_csv(f, ["file", "date", "source"], rows)
    return {r[0]: (r[1], r[2]) for r in rows}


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
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", *seek_args(t)[0],
                        str(video), *seek_args(t)[1], "-frames:v", "1", "-vf", video_filter(cfg, fps=False),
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
    corr = read_corrections(cfg)
    yes, no = correction_faces(cfg, refs, corr) if corr else ({}, {})
    JUNK = getattr(correction_faces, "junk", None) if corr else None
    for k, e in yes.items():   # a ✓ in the player = that exact face is a reference
        refs[k] = np.concatenate([refs[k], e]) if k in refs else e
    no = removed_as_not(cfg, dict(no))
    drop_rejected(cfg, refs, no, say=True)   # ✗ beats ✓
    drop_outliers(cfg, refs, getattr(correction_faces, "rows", {}) if corr else {}, say=True)
    if corr:
        print(f"  + your corrections: {sum(len(v) for v in yes.values())} ✓ (used as references), "
              f"{sum(len(v) for v in no.values())} ✗ (faces that are NOT that person)")
    if not refs:   # nobody to look for (yet, or any more): clear old results, keep 'Faces to name' current
        o = cfg.out
        print("  Nobody has reference faces right now, so no one is matched. Name faces on the People tab.")
        write_csv(o / "hits.csv", ["file", "person", "time", "seconds", "score"], [])
        write_csv(o / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                                       "peak_at", "box", "frame_wh", "rgroup"], [])
        write_csv(o / "summary.csv", ["file", "person", "duration", "seconds_on_screen", "appearances",
                                      "first_seen", "best_score", "best_at", "thumbnail", "date", "date_from"], [])
        write_csv(o / "scores.csv", ["file", "person", "best_score", "best_at", "frames_matched"], [])
        write_csv(o / "matrix.csv", ["file", "duration"], [])
        cmd_index(cfg, a)
        if getattr(a, "then_others", False):
            a.top, a.min_videos, a.scanned = getattr(a, "top", 40), None, True
            cmd_others(cfg, a)
        return
    keys = list(refs)
    NEG = [no.get(k) for k in keys]
    names = [cfg.people[k]["name"] for k in keys]
    thr = np.array([cfg.people[k]["threshold"] for k in keys], np.float32)
    R = np.concatenate([refs[k] for k in keys])
    owner = np.concatenate([[i] * len(refs[k]) for i, k in enumerate(keys)])
    vids = {rel(cfg, v): v for v in list_videos(cfg, everything=True)}   # match is always whole-library
    hits_rows, seg_rows, sum_rows, matrix, near_rows, seg_emb = [], [], [], [], [], []
    second = set(find_dupes(cfg))   # first: it may give the copy you chose its twin's scan
    db = FaceDB.sync(cfg)
    scanned = sorted(db.names())
    dates = update_dates(cfg, sorted(set(vids) | set(scanned)))
    nobody = excluded(cfg)   # 'nobody we know' videos; `second` = duplicate copies
    skip = nobody | second
    born = np.array([cfg.people[k]["born"] or 0 for k in keys])
    print(f"\nMatching {len(scanned)} scanned videos" + (f" ({len(nobody)} marked 'nobody we know')" if nobody else "")
          + (f" ({len(second)} duplicates skipped)" if second else "") + "...")
    for i, r in enumerate(scanned, 1):
        if r in skip:
            continue
        d = db.get(r)
        dt, dsrc = dates.get(r, ("", ""))
        vyear = int(dt[:4]) if dt[:4].isdigit() and dsrc != "file time" else None
        dur, interval = float(d["duration"]), float(d["interval"])
        row = [r, fmt_t(dur)] + [0] * len(keys)
        if len(d["t"]):
            ok = facelike(cfg, d)
            t, box = d["t"][ok], d["box"][ok]
            E = d["emb"][ok].astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            sim = E @ R.T                                       # faces x all refs
            per = np.full((len(E), len(keys)), -1.0, np.float32)
            for j in range(len(keys)):
                if vyear and born[j] and vyear < born[j]:
                    continue                                     # filmed before they were born
                per[:, j] = person_score(sim[:, owner == j])
            for j in range(len(keys)):   # closer to a face you marked ✗ than to their refs: not them,
                if NEG[j] is not None:     # so it falls to whoever it looks like next (or to nobody)
                    per[(E @ NEG[j].T).max(1) >= per[:, j], j] = -1
            best = per.argmax(1)                                # each face -> one person
            bscore = per[np.arange(len(E)), best]
            if JUNK is not None:   # looks like something you marked "not a face"
                bscore[(E @ JUNK.T).max(1) >= 0.5] = -1
            matched = bscore >= thr[best]
            for j, key in enumerate(keys):   # best score per video, even below threshold (slider)
                m = (best == j) & (bscore >= 0.15)
                if m.any():
                    k = np.flatnonzero(m)[int(np.argmax(bscore[m]))]
                    near_rows.append([r, names[j], round(float(bscore[k]), 3), fmt_t(float(t[k])),
                                      int((m & (bscore >= thr[j])).sum())])
            for j, key in enumerate(keys):
                m = matched & (best == j)
                if not m.any():
                    continue
                by_t, emb_t = {}, {}
                for tt, ss, bb, ee in zip(t[m], bscore[m], box[m], E[m]):
                    if ss > by_t.get(float(tt), (-1,))[0]:
                        by_t[float(tt)] = (float(ss), bb)
                        emb_t[float(tt)] = ee
                ts = sorted((tt, v[0]) for tt, v in by_t.items())
                segs = segments(ts, interval)
                hits_rows += [[r, names[j], fmt_t(tt), round(tt, 1), round(s, 3)] for tt, s in ts]
                fwh = " ".join(str(int(x)) for x in d["frame_wh"])
                for s0, s1, pk, c in segs:   # remember the clearest face of each appearance (for Review)
                    pt = max((tt for tt in by_t if s0 <= tt <= s1), key=lambda tt: by_t[tt][0])
                    seg_rows.append([r, names[j], fmt_t(s0), fmt_t(s1), round(s1 - s0 + interval),
                                     round(pk, 3), c, round(pt, 1),
                                     " ".join(str(int(v)) for v in by_t[pt][1]), fwh])
                    seg_emb.append((j, emb_t[pt]))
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
                                 round(bs, 3), fmt_t(bt), thumb, *dates.get(r, ("", ""))])
        matrix.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(scanned)}")
    o = cfg.out
    write_csv(o / "hits.csv", ["file", "person", "time", "seconds", "score"], hits_rows)
    # look-alike groups for Review, worked out now so opening Review is just a lookup
    groups = review_clusters(seg_emb)
    for row, g in zip(seg_rows, groups):
        row.append(g)
    write_csv(o / "segments.csv", ["file", "person", "start", "end", "length_s",
                                   "peak_score", "frames", "peak_at", "box", "frame_wh", "rgroup"], seg_rows)
    write_csv(o / "summary.csv", ["file", "person", "duration", "seconds_on_screen",
                                  "appearances", "first_seen", "best_score", "best_at",
                                  "thumbnail", "date", "date_from"], sum_rows)
    write_csv(o / "scores.csv", ["file", "person", "best_score", "best_at", "frames_matched"],
              near_rows)
    write_csv(o / "matrix.csv", ["file", "duration"] + [f"{n} (s)" for n in names], matrix)
    print("\nPer person:")
    for j, n in enumerate(names):
        vc = sum(1 for m in matrix if m[2 + j])
        secs = sum(m[2 + j] for m in matrix)
        print(f"  {n:20s} {vc:5d} videos  {fmt_t(secs)} on screen")
    print(f"\nWrote summary.csv, segments.csv, matrix.csv, hits.csv, dates.csv to {o}")
    prune_others(cfg, R, owner, thr)
    cmd_index(cfg, a)   # keep Search in step with who was found (it takes a second)
    if getattr(a, "then_others", False):   # after your answers: faces now nobody's go to "Faces to name"
        a.top, a.min_videos, a.scanned = getattr(a, "top", 40), None, True
        try:
            cmd_others(cfg, a)
        except SystemExit:
            pass
    if seg_rows and not getattr(a, "no_thumbs", False):   # Review's pictures, ready before you look
        start_background(cfg, "thumbs", ["thumbs", str(cfg.path)])
    if any((cfg.out / "reels").glob("*.mp4")) if (cfg.out / "reels").exists() else False:
        start_background(cfg, "reels", ["reels", str(cfg.path)])   # rebuilds only reels whose clips changed

# ======================================================================= others (who else is in here?)


def grab_face(cfg, video, t, box, frame_wh, dest, mark=False):
    """Save a crop around one face (with margin, so it still works as a reference photo).
    mark=True draws a box around that face, for showing a person which face is meant (never
    for crops that become reference photos)."""
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        f = os.path.join(td, "f.jpg")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", *seek_args(t)[0],
                        str(video), *seek_args(t)[1], "-frames:v", "1", "-vf", video_filter(cfg, fps=False),
                        "-q:v", "2", f], capture_output=True, timeout=300)
        img = cv2.imread(f)
    if img is None:
        return False
    sx, sy = img.shape[1] / max(frame_wh[0], 1), img.shape[0] / max(frame_wh[1], 1)
    x, y, w, h = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    m = 0.8 * max(w, h)
    x0, y0 = int(max(0, x - m)), int(max(0, y - m))
    x1, y1 = int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
    crop = img[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return False
    k = 240 / max(crop.shape[:2]) if max(crop.shape[:2]) < 240 else 1.0
    if k > 1:   # small faces: enlarge so the detector finds them again
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    if mark:   # which face we mean, when others are in the picture too
        p0 = (int((x - x0) * k), int((y - y0) * k))
        p1 = (int((x + w - x0) * k), int((y + h - y0) * k))
        lw = max(2, crop.shape[1] // 90)
        cv2.rectangle(crop, p0, p1, (0, 0, 0), lw + 2)
        cv2.rectangle(crop, p0, p1, (60, 230, 255), lw)   # yellow, with a dark edge: visible on anything
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop)
    return True


def faces_in_frame(cfg, src, t):
    """Look hard for faces in the exact frame at t (lower bar than the scan, enlarged for
    small faces). Saves each as a crop + fingerprint in out/crops/live/. -> list of ids."""
    import hashlib
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        f = os.path.join(td, "f.png")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", *seek_args(t)[0], str(src),
                        *seek_args(t)[1], "-frames:v", "1", "-vf", "scale='trunc(iw*sar/2)*2':ih,setsar=1", f],
                       capture_output=True, timeout=120)
        img = cv2.imread(f)
    if img is None:
        return []
    k = max(1.0, 1280 / max(img.shape[:2]))   # small old video: enlarge so small faces are findable
    big = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else img
    det, rec = load_models(cfg.models, 0.45)
    faces = sorted(detect(det, big), key=lambda x: x[0])   # left to right, as on screen
    out_dir = cfg.out / "crops" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(f"{src}|{t:.2f}".encode()).hexdigest()[:12]
    ids = []
    for i, x in enumerate(faces):
        if min(x[2], x[3]) < 20:
            continue
        e, _ = embed(rec, big, x)
        m = 0.6 * max(x[2], x[3])
        x0, y0 = int(max(0, x[0] - m)), int(max(0, x[1] - m))
        x1, y1 = int(min(big.shape[1], x[0] + x[2] + m)), int(min(big.shape[0], x[1] + x[3] + m))
        fid = f"{tag}_{i}"
        cv2.imwrite(str(out_dir / f"{fid}.jpg"), big[y0:y1, x0:x1])
        np.save(out_dir / f"{fid}.npy", e.astype(np.float32))
        ids.append(fid)
    return ids


def cmd_others(cfg, a):
    """Group the faces that don't match anyone, and show the ones that turn up most."""
    if cfg.only and not getattr(a, "scanned", False):   # scan first if that hasn't happened
        a.limit, a.retry_errors, a.quiet_notify = 0, False, True
        cmd_scan(cfg, a)
    refs = load_refs(cfg, quiet=True) if cfg.people else {}
    corr = read_corrections(cfg)
    junk, no = None, {}
    if corr and refs:
        yes, no = correction_faces(cfg, refs, corr)
        junk = getattr(correction_faces, "junk", None)
        for k, e in yes.items():
            refs[k] = np.concatenate([refs[k], e]) if k in refs else e
    if refs:
        no = removed_as_not(cfg, dict(no))
        drop_rejected(cfg, refs, no)
        drop_outliers(cfg, refs)
    NO = np.concatenate(list(no.values())) if no else None   # faces you said aren't who we guessed
    R = np.concatenate(list(refs.values())) if refs else np.zeros((0, 128), np.float32)
    rkeys = list(refs)
    owner = np.concatenate([[i] * len(refs[k]) for i, k in enumerate(rkeys)]) if refs else np.zeros(0, int)
    rthr = np.array([cfg.people[k]["threshold"] for k in rkeys], np.float32)

    def known(E):
        """Faces match would give to someone (same rules: ✗ answers, best person only)."""
        if not len(R):
            return np.zeros(len(E), bool)
        sim = E @ R.T
        per = np.stack([person_score(sim[:, owner == j]) for j in range(len(rkeys))], 1)
        for j, k in enumerate(rkeys):
            if k in no:
                per[(E @ no[k].T).max(1) >= per[:, j], j] = -1
        best = per.argmax(1)
        return per[np.arange(len(E)), best] >= rthr[best] - 0.03   # a little margin: borderline counts as known
    # a big library: a sample per video is plenty. Picked or few videos: use every face.
    db = FaceDB.sync(cfg, quiet=True)
    n_scanned = len(db.names())
    few = bool(cfg.only) or n_scanned < 20
    per_video, min_px = (2000 if few else max(30, 20000 // max(n_scanned, 1))), max(cfg.min_face, 48)
    min_faces = 2 if cfg.only else 3 if few else 4
    F, META = [], []
    skip = excluded(cfg) | set(dupes(cfg))
    scanned = [r for r in sorted(db.names()) if wanted(cfg, r) and r not in skip]
    print(f"\nCollecting unmatched faces from {len(scanned)} video{'s' if len(scanned) != 1 else ''}...")
    min_v = a.min_videos if a.min_videos is not None else (1 if few else 3)
    for r in scanned:
        d = db.get(r)
        if not len(d["t"]):
            continue
        ok = facelike(cfg, d, min_px, max(cfg.min_score, 0.85))
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        E = d["emb"][idx].astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        if len(R):
            keep = ~known(E)                       # not anyone we know (a ✗'d face counts as unknown)
            idx, E = idx[keep], E[keep]
        if junk is not None and len(E):            # not things you marked "not a face"
            keep = (E @ junk.T).max(1) < 0.5
            idx, E = idx[keep], E[keep]
        if not len(idx):
            continue
        if len(idx) > per_video:                    # spread across the video
            pick = np.linspace(0, len(idx) - 1, per_video).astype(int)
            idx, E = idx[pick], E[pick]
        F.append(E)
        META += [(r, float(d["t"][i]), d["box"][i].tolist(), d["frame_wh"].tolist()) for i in idx]
    if not F:
        write_csv(cfg.out / "others.csv", ["group", "videos", "faces", "images", "examples"], [])
        print("No unmatched faces: everyone found so far is someone you've named.")
        return
    F = np.concatenate(F)
    print(f"  {len(F)} faces. Grouping...")
    same = 0.42   # SFace: same person is usually above ~0.36
    C = np.zeros((0, 128), np.float32)
    for _ in range(2):                               # leader clustering, then refine once
        lab = np.full(len(F), -1)
        Cm = np.zeros((len(F) + len(C), 128), np.float32)
        Cm[:len(C)] = C
        k = len(C)
        for i in range(len(F)):
            if k:
                sims = Cm[:k] @ F[i]
                j = int(np.argmax(sims))
                if sims[j] >= same:
                    lab[i] = j
                    continue
            Cm[k] = F[i]
            lab[i] = k
            k += 1
        C = np.stack([F[lab == j].mean(0) for j in range(k) if (lab == j).any()])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    lab = np.argmax(F @ C.T, 1)
    ignored = later_faces(cfg)
    groups = []
    for j in range(len(C)):
        mem = np.flatnonzero(lab == j)
        vids_ = {META[i][0] for i in mem}
        rejected = NO is not None and (F[mem] @ NO.T).max() >= 0.9   # you said ✗: always ask who it is
        if not rejected and (len(vids_) < min_v or len(mem) < min_faces):
            continue
        if len(ignored) and (ignored @ C[j]).max() >= same:
            continue
        groups.append((len(vids_), len(mem), j, mem))
    groups.sort(reverse=True)
    if not cfg.only:
        groups = groups[:a.top]          # whole library: the most frequent; picked videos: everyone
    if not groups:
        print(f"  Nobody turned up often enough to group ({len(F)} clear faces, {len(C)} different-looking).\n"
              f"  Small, blurry or side-on faces are skipped. Try more videos, or name people from photos.")
    odir = cfg.out / "others"
    odir.mkdir(parents=True, exist_ok=True)
    old = read_others(cfg)
    if cfg.only:   # picked videos: replace only the groups that came from them, keep everything else
        keep = [r for r in old if not all(wanted(cfg, f) for f in r["files"].split(";") if f)]
    else:
        keep = [] if groups or not old else old
        if not groups and old:
            print("  (Keeping the faces found last time; they're still on the People tab.)")
    for r in old:
        if r not in keep:
            for im in filter(None, r["images"].split(";")):
                (odir / im).unlink(missing_ok=True)
                (odir / im).with_suffix(".npy").unlink(missing_ok=True)
            (odir / f"{r['group']}.npy").unlink(missing_ok=True)
    vids = {rel(cfg, v): v for v in list_videos(cfg)}
    stamp = time.strftime("%y%m%d%H%M%S")
    rows = []
    print(f"  {len(groups)} people turn up in {min_v}+ video{'s' if min_v > 1 else ''}. Saving examples...")
    for gi, (nv, nf, j, mem) in enumerate(groups, 1):
        gid = f"{stamp}{gi:03d}"                       # stable id: survives later runs
        order = mem[np.argsort(-(F[mem] @ C[j]))]   # most typical first
        ex, seen = [], set()
        for i in order:
            r, t, box, wh = META[i]
            k = r if nv >= 6 else (r, int(t // 5))   # few videos: several moments from each
            if k in seen or r not in vids:
                continue
            seen.add(k)
            dest = odir / f"g{gid}_{len(ex) + 1}.jpg"
            if grab_face(cfg, vids[r], t, box, wh, dest):
                np.save(dest.with_suffix(".npy"), F[i].astype(np.float32))   # the face's fingerprint
                ex.append((r, t, dest.name))
            if len(ex) == 6:
                break
        if not ex:
            continue
        np.save(odir / f"{gid}.npy", C[j])
        files = sorted({META[i][0] for i in mem})
        rows.append(dict(group=gid, videos=nv, faces=nf, images=";".join(e[2] for e in ex),
                         examples=";".join(f"{e[0]}@{e[1]:.1f}" for e in ex), files=";".join(files)))
    write_others(cfg, keep + rows)
    print("\nWrote others.csv and out/others/. Name them in the web page (People tab),\n"
          "or copy a group's images into refs/<person>/ yourself.")


def prune_others(cfg, R, owner, thr):
    """After matching: faces waiting to be named that now look like someone named are done."""
    rows, keep = read_others(cfg), []
    for r in rows:
        cf = cfg.out / "others" / f"{r['group']}.npy"
        if cf.exists():
            c = np.load(cf).reshape(128)
            sims = (R @ (c / (np.linalg.norm(c) + 1e-9)))[None]
            per = np.array([person_score(sims[:, owner == j])[0] if (owner == j).any() else -1
                            for j in range(len(thr))])
            j = int(np.argmax(per))
            if per[j] >= thr[j]:
                for im in filter(None, r["images"].split(";")):
                    (cfg.out / "others" / im).unlink(missing_ok=True)
                cf.unlink(missing_ok=True)
                continue
        keep.append(r)
    if len(keep) != len(rows):
        write_others(cfg, keep)
        print(f"  {len(rows) - len(keep)} faces waiting to be named now match someone, so they're done.")


OTHERS_COLS = ["group", "videos", "faces", "images", "examples", "files"]


def read_others(cfg):
    oc = cfg.out / "others.csv"
    if not oc.exists():
        return []
    rows = list(csv.DictReader(open(oc, encoding="utf-8")))
    for r in rows:   # files column was added later; older rows: take it from the examples
        r["files"] = r.get("files") or ";".join(sorted({e.rsplit("@", 1)[0] for e in r["examples"].split(";") if e}))
    return rows


def write_others(cfg, rows):
    write_csv(cfg.out / "others.csv", OTHERS_COLS, [[r.get(k, "") for k in OTHERS_COLS] for r in rows])


def drop_group_row(cfg, images):
    """Remove a group from others.csv once it's been named or ignored."""
    write_others(cfg, [r for r in read_others(cfg)
                       if not set(filter(None, r["images"].split(";"))) & set(images)])


def name_group(cfg, group, key, images=None):
    """Copy a group's example faces into refs/<key>/. `images` are the files the page showed,
    so this still works if the groups were found again (and renumbered) since it loaded."""
    if not images:
        rows = list(csv.DictReader(open(cfg.out / "others.csv", encoding="utf-8")))
        row = next((r for r in rows if r["group"] == str(group)), None)
        images = row["images"].split(";") if row else []
    images = [Path(i).name for i in images if i]
    srcs = [cfg.out / "others" / i for i in images if (cfg.out / "others" / i).exists()]
    if not srcs:
        raise ValueError("Those faces were updated since the page loaded. Here are the new ones; "
                         "please pick again.")
    dest = cfg.people[key]["refs"]
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S")
    fps = []
    for src in srcs:
        out = dest / f"from_video_{stamp}_{src.name}"
        shutil.copyfile(src, out)
        if src.with_suffix(".npy").exists():   # so it never has to look for the face again
            shutil.copyfile(src.with_suffix(".npy"), out.with_suffix(".npy"))
            fps.append(np.load(src.with_suffix(".npy")).astype(np.float32).reshape(128))
    forget_not(cfg, key, fps)
    drop_group_row(cfg, images)
    return len(srcs)


LATER_COLS = ["id", "set_aside", "videos", "faces", "images", "examples", "files"]


def read_later(cfg):
    f = cfg.out / "others" / "later" / "later.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def write_later(cfg, rows):
    write_csv(cfg.out / "others" / "later" / "later.csv", LATER_COLS, [[r.get(k, "") for k in LATER_COLS] for r in rows])


def later_faces(cfg):
    """What set-aside faces look like (so 'Faces to name' doesn't ask about them), plus the old ignored.npy."""
    vs = []
    old = cfg.out / "others" / "ignored.npy"
    if old.exists():
        vs.append(np.load(old).reshape(-1, 128))
    d = cfg.out / "others" / "later"
    for f in sorted(d.glob("*.npy")) if d.is_dir() else []:
        vs.append(np.load(f).reshape(-1, 128))
    return np.concatenate(vs).astype(np.float32) if vs else np.zeros((0, 128), np.float32)


def ignore_group(cfg, group, images=()):
    """Set a group aside for later: out of 'Faces to name', but kept (pictures and all) on the
    'Set aside for later' shelf, where it can be brought back any time."""
    rows = read_others(cfg)
    row = next((r for r in rows if r["group"] == str(group)), None) or \
        next((r for r in rows if set(r["images"].split(";")) & set(images)), None)
    if not row:
        return
    d = cfg.out / "others" / "later"
    d.mkdir(parents=True, exist_ok=True)
    lid = f"{time.strftime('%Y%m%d%H%M%S')}_{row['group']}"
    cf = cfg.out / "others" / f"{row['group']}.npy"
    if cf.exists():
        shutil.copy2(cf, d / f"{lid}.npy")
    for im in filter(None, row["images"].split(";")):
        src = cfg.out / "others" / im
        if src.exists():
            shutil.copy2(src, d / im)
            if src.with_suffix(".npy").exists():
                shutil.copy2(src.with_suffix(".npy"), d / src.with_suffix(".npy").name)
    write_later(cfg, read_later(cfg) + [dict(row, id=lid, set_aside=time.strftime("%Y-%m-%d"))])
    drop_group_row(cfg, row["images"].split(";"))


def bring_back(cfg, ids):
    """Take groups off the shelf; the next 'others' run finds those faces again."""
    ids = set(ids)
    rows = read_later(cfg)
    d = cfg.out / "others" / "later"
    for r in rows:
        if r["id"] in ids:
            (d / f"{r['id']}.npy").unlink(missing_ok=True)
            for im in filter(None, r["images"].split(";")):
                (d / im).unlink(missing_ok=True)
                (d / im).with_suffix(".npy").unlink(missing_ok=True)
    write_later(cfg, [r for r in rows if r["id"] not in ids])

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
    def needs(v):
        srt = cfg.subs_dir / (rel(cfg, v) + ".srt")
        if srt.exists():   # redo transcripts where whisper got stuck repeating itself (once)
            return srt_loops(srt) and not srt.with_name(srt.name + ".redone").exists()
        return a.retry_errors or cfg.only or not (cfg.subs_dir / (rel(cfg, v) + ".err")).exists()
    todo = [v for v in vids if needs(v)]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{time.ctime()}  transcribe on {HOST}: {len(vids)} videos, {len(todo)} to transcribe.\n")
    t_start, media, done, busy, nerr, streak = time.time(), 0.0, 0, 0, 0, 0
    for n, v in enumerate(todo, 1):
        r = rel(cfg, v)
        dest = cfg.subs_dir / (r + ".srt")
        err = dest.with_name(dest.name[:-4] + ".err")
        if dest.exists() and srt_loops(dest):
            dest.with_name(dest.name + ".redone").write_text("re-transcribed after a loop\n")
            dest.unlink()
            print(f"   redoing {r}: its transcript was stuck repeating one line")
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
            log_error(cfg, "transcribe", r)
            dur = f"{type(e).__name__}: {e}"
        release(dest)
        if isinstance(dur, str):
            err.write_text(dur + f"\n-- file: {probe(v)}")
            print(f"[{n}/{len(todo)}] skipped {r}: {dur.strip().splitlines()[-1][:150] if dur.strip() else '?'}")
            nerr += 1
            streak = 0 if dur.startswith("no audio") else streak + 1
            if streak == 5:
                notify(cfg, "transcribe: 5 videos failed in a row", "Check whisper.cpp and the share.")
            continue
        streak = 0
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
    if done + nerr and not getattr(a, "quiet_notify", False):
        notify(cfg, "transcribe finished", f"{done} videos transcribed, {nerr} skipped "
                    f"(most of those just have no sound). Took {fmt_t(time.time() - t_start)}.")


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
        # -mc 0: don't feed whisper its own previous text, which is what makes it loop
        # ("Don't make this happen." x 25 over a noisy party); -bs 5: search harder
        # first try: fast (one reading at a time). Only if it loops: the careful, ~3x slower settings.
        tries = [["-mc", "0", "-bs", "1"], ["-mc", "0", "-bs", "5", "-et", "2.8", "-tp", "0.4"]]
        nice = ["nice", "-n", "10"] if shutil.which("nice") else []   # leave the machine responsive
        for n, flags in enumerate(tries):
            try:
                p = subprocess.run(nice + [exe, "-m", cfg.tr["model"], "-f", wav, "-l", lang, "-t", threads,
                                    "-osrt", "-of", base, "-np"] + flags + extra,
                                   capture_output=True, text=True, timeout=cfg.timeout)
            except subprocess.TimeoutExpired:
                return f"whisper took over {cfg.timeout / 3600:.0f}h"
            if not os.path.exists(base + ".srt"):
                return "whisper failed: " + p.stderr[-2000:]
            if not srt_loops(base + ".srt"):
                break
            if n + 1 < len(tries):
                print("   (whisper got stuck repeating itself; trying again more carefully)")
            else:
                print("   (whisper still repeats itself on this one; the repeats are hidden in search)")
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(base + ".srt", part)
        os.replace(part, dest)    # only complete transcripts count as done
    return dur

# ======================================================================= index


def srt_loops(path):
    """True if whisper got stuck: one line makes up a big share of a transcript."""
    lines = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8", errors="replace").strip()):
        b = block.strip().splitlines()
        if len(b) >= 3:
            lines.append(" ".join(b[2:]).strip().lower())
    if len(lines) < 6:
        return False
    top = max(lines.count(x) for x in set(lines))
    return top >= 5 and top / len(lines) >= 0.35


def parse_srt(path):
    """Subtitle lines as (start, end, text), tidied for display and search:
    - whisper often stretches a line across a long silence (or to the end of the video),
      so a line is never shown longer than reading it takes (2 s + 1/3 s a word, 12 s at most);
    - on long quiet stretches it can repeat one line over and over: keep the first."""
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    ts = r"(\d+):(\d+):(\d+)[,.](\d+)"
    seen = {}   # text -> recent start times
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
                    key = text.lower()
                    recent = [x for x in seen.get(key, []) if s - x < 60]
                    seen[key] = recent + [s]
                    if len(recent) < 2:   # a third time within a minute is whisper looping
                        yield s, min(e, s + min(12.0, 2.0 + len(text.split()) / 3)), text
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


def download(url, dest):
    """Python first; if that fails (often missing CA certificates on FreeBSD), try fetch/curl."""
    import urllib.request
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        os.replace(part, dest)
        return ""
    except Exception as e:
        first = str(e)
    for tool in (["fetch", "-q", "-o", str(part), url], ["curl", "-fsSL", "-o", str(part), url],
                 ["wget", "-q", "-O", str(part), url]):
        if shutil.which(tool[0]):
            r = subprocess.run(tool, capture_output=True, text=True)
            if r.returncode == 0 and part.exists():
                os.replace(part, dest)
                return ""
    part.unlink(missing_ok=True)
    return first


def get_models(cfg, whisper=False):
    cfg.models.mkdir(parents=True, exist_ok=True)
    want = dict(MODEL_URLS)
    if whisper:
        size = whisper if isinstance(whisper, str) else "small.en"
        url = WHISPER_URL.replace("small.en", size)
        want[Path(url).name] = url
    ok = True
    for name, url in want.items():
        f = cfg.models / name
        if f.exists() and f.stat().st_size >= MODEL_MIN_BYTES.get(name, 1_000_000):
            print(f"  ok   {name} (already have it)")
            continue
        print(f"  get  {name} ...", end="", flush=True)
        err = download(url, f)
        if not err and f.stat().st_size >= MODEL_MIN_BYTES.get(name, 1_000_000):
            print(f" {f.stat().st_size / 1e6:.1f} MB")
        else:
            ok = False
            f.unlink(missing_ok=True)
            print(f" failed ({err or 'file too small'}).\n       Download it by hand from {url}\n"
                  f"       into {cfg.models}")
    return ok


def ensure_models(cfg):
    """Called before any face work: fetch the face models if they're missing, instead of failing."""
    if not missing_models(cfg.models):
        return
    print("The face models aren't downloaded yet. Getting them now (one time, about 40 MB)...")
    if not get_models(cfg):
        sys.exit("Couldn't download the face models (see above). Nothing was scanned, and no video "
                 "was marked as failed.")
    print()


def cmd_models(cfg, a):
    get_models(cfg, a.whisper)
    if not a.whisper:
        print("\n(For transcripts, add --whisper to also fetch the 470 MB whisper model.)")


def cmd_doctor(cfg, a):
    """Check everything a run needs, and say how to fix what's missing."""
    problems = 0

    def say(ok, what, fix="", optional=False):
        nonlocal problems
        problems += not ok and not optional
        mark = "ok " if ok else " - " if optional else "NO "
        print(f"  {mark} {what}" + ("" if ok or not fix else f"\n        -> {fix}"))

    print(f"Checking {cfg.path}\n")
    say(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "needs Python 3.11 or newer")
    say(hasattr(cv2, "FaceDetectorYN"), f"OpenCV {cv2.__version__} with face detection",
        "OpenCV is too old; it needs 4.8+")
    say(bool(shutil.which("ffmpeg")), "ffmpeg", "install ffmpeg and make sure it's on PATH")
    bad = missing_models(cfg.models)
    say(not bad, f"face models in {cfg.models}", "python3 facefind.py models")
    if not bad:
        e = models_load_error(cfg)
        say(not e, "OpenCV can load the face models",
            OPENCV_NO_PROTOBUF.replace("\n", "\n           ") if "Protobuf" in e else e[-300:])
    for label, root in cfg.roots[1:]:
        say(root.is_dir(), f"more videos: {root} (shown as '{label}/')",
            "check the folder in Settings, and that the share is mounted")
    vok = cfg.videos.is_dir()
    say(vok, f"videos folder {cfg.videos}",
        "check `videos` in the config, and that the share is mounted")
    if vok:
        n = len(list_videos(cfg))
        say(n > 0, f"{n} videos found", "no video files in there (looked recursively)")
        k, bad, hint = unreadable_videos(cfg)
        who = __import__("pwd").getpwuid(os.geteuid()).pw_name if hasattr(os, "geteuid") else "this user"
        say(not bad, f"{who} can read the videos ({k} checked)", f"{len(bad)} can't be opened, e.g. {bad[:1]}. {hint}")
    try:
        cfg.out.mkdir(parents=True, exist_ok=True)
        (cfg.out / ".write_test").write_text("x")
        (cfg.out / ".write_test").unlink()
        say(True, f"can write results to {cfg.out}")
    except OSError as e:
        say(False, f"can write results to {cfg.out}", str(e))
    print("\n  (the rest is optional)")
    for p in cfg.people.values():
        n = sum(1 for f in p["refs"].glob("*") if f.suffix.lower() in IMAGE_EXTS) \
            if p["refs"].is_dir() else 0
        say(n >= 3, f"{p['name']}: {n} reference photos",
            f"optional: name their face from a video (People tab), or add photos to {p['refs']}",
            optional=True)
    exe = cfg.tr.get("whisper", "whisper-cli")
    w = bool(shutil.which(exe) or Path(exe).exists())
    if not w:   # packaged under other names on some systems
        alt = next((x for x in ("whisper-cli", "whisper-cpp", "whisper", "whisper.cpp", "main")
                    if shutil.which(x) and x != "main"), None)
        say(False, f"whisper.cpp ({exe})", f"found it as '{alt}': set it in Settings → Transcripts"
            if alt else "install whisper.cpp (FreeBSD: pkg install whisper.cpp), or set its full path "
                        "in Settings → Transcripts", optional=True)
    else:
        say(True, f"whisper.cpp ({exe})")
    mp = Path(cfg.tr["model"]) if cfg.tr.get("model") else None
    m = bool(mp) and mp.exists() and mp.stat().st_size > 30_000_000   # smallest real model is ~75 MB
    say(m, "whisper model" + (f" ({mp.stat().st_size / 1e6:.0f} MB)" if m else ""),
        "the file is too small: the download was cut short. Delete it and download again"
        if mp and mp.exists() else "Settings → Download transcript model", optional=True)
    if w and m:   # the real test: transcribe 5 seconds
        err = whisper_selftest(cfg, exe)
        say(not err, "transcripts actually work (test run)", err, optional=True)
    print("\nAll good! Try:  python3 facefind.py scan --limit 5" if not problems
          else f"\n{problems} thing(s) to fix above.")


def whisper_selftest(cfg, exe):
    """Run whisper.cpp on 5 seconds of sound. '' if it worked, else what went wrong."""
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        wav, base = os.path.join(td, "t.wav"), os.path.join(td, "t")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=frequency=220:duration=5", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav],
                       capture_output=True)
        t0 = time.time()
        try:
            p = subprocess.run([exe, "-m", cfg.tr["model"], "-f", wav, "-l", cfg.tr.get("language", "en"),
                                "-osrt", "-of", base, "-np", "-mc", "0", "-bs", "5", "-et", "2.8", "-tp", "0.4"],
                               capture_output=True, text=True, timeout=300)   # same options real runs use
        except subprocess.TimeoutExpired:
            return "whisper.cpp took over 5 minutes for 5 seconds of sound"
        except OSError as e:
            return f"couldn't run whisper.cpp: {e}"
        if p.returncode != 0 or not os.path.exists(base + ".srt"):
            return "whisper.cpp failed: " + (p.stderr.strip().splitlines() or ["no output"])[-1][-250:]
        print(f"        (5 s of sound took {time.time() - t0:.1f} s, including loading the model)")
        return ""


def cmd_status(cfg, a):
    """Where am I? How far along is each step?"""
    vids = list_videos(cfg) if videos_ok(cfg) else []
    if not vids:
        print(f"No videos found in {', '.join(str(r) for _, r in cfg.roots)}. Is the share mounted?")
    rs = [rel(cfg, v) for v in vids]
    sc = sum((cfg.faces_dir / (r + ".npz")).exists() for r in rs)
    se = sum((cfg.faces_dir / (r + ".npz.err")).exists() for r in rs)
    tc = sum((cfg.subs_dir / (r + ".srt")).exists() for r in rs)
    te = sum((cfg.subs_dir / (r + ".err")).exists() for r in rs)

    def bar(done, total):
        k = int(20 * done / total) if total else 0
        return f"[{'#' * k}{'.' * (20 - k)}] {done}/{total}"
    print(f"Videos:      {len(vids)} in {' + '.join(str(r) for _, r in cfg.roots)}")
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
           else "transcribe" if tc + te < len(vids) and cfg.tr.get("model") and cfg.tr.get("enabled", True) else "index")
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


def path_date(r):
    m = re.search(r"((?:19|20)\d\d)[-_. ]?(\d\d)?[-_. ]?(\d\d)?", r)
    if m:
        y, mo, d = m.groups()
        if mo and d and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{mo}-{d}"
        if mo and 1 <= int(mo) <= 12:
            return f"{y}-{mo}"
        return y
    return ""


def video_date(cfg, r, _cache={}):
    """When a video was shot, from dates.csv (see update_dates)."""
    f = cfg.out / "dates.csv"
    if "d" not in _cache and f.exists():
        with open(f, encoding="utf-8") as fh:
            _cache["d"] = {x["file"]: x["date"] for x in csv.DictReader(fh)}
    return _cache.get("d", {}).get(r) or path_date(r) or "?"


def hms(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def reel_clips(cfg, name, pad=2, min_length=2, max_clip=60):
    """The clips a reel of `name` is made of: [(date, file, start, length)], oldest first."""
    segf = cfg.out / "segments.csv"
    with open(segf, encoding="utf-8") as fh:
        segs = [r for r in csv.DictReader(fh) if r["person"] == name]
    segs = [r for r in segs if int(r["length_s"]) >= min_length]
    clips = []
    for r in segs:
        s0 = max(0, hms(r["start"]) - pad)
        s1 = hms(r["end"]) + cfg.interval + pad
        clips.append((video_date(cfg, r["file"]), r["file"], s0, min(s1 - s0, max_clip)))
    clips.sort()
    merged = []   # clips from the same video that overlap once padded become one
    for c in clips:
        if merged and merged[-1][1] == c[1] and c[2] <= merged[-1][2] + merged[-1][3]:
            d, f, st, ln = merged[-1]
            merged[-1] = (d, f, st, max(ln, c[2] + c[3] - st))
        else:
            merged.append(c)
    return merged


def clips_sig(merged):
    import hashlib
    return hashlib.sha1(repr([(f, round(st, 1), round(ln, 1)) for _, f, st, ln in merged]).encode()).hexdigest()[:16]


def cmd_reel(cfg, a):
    """Cut every appearance of one person into one date-ordered video."""
    who = a.person.lower()
    match = [p for k, p in cfg.people.items() if who in (k.lower(), p["name"].lower())]
    if not match:
        sys.exit(f"Don't know '{a.person}'. People in the config: "
                 + ", ".join(f"{k} ({p['name']})" for k, p in cfg.people.items()))
    name = match[0]["name"]
    if not (cfg.out / "segments.csv").exists():
        sys.exit("No segments.csv yet. Run `python3 facefind.py match` first.")
    merged = reel_clips(cfg, name, a.pad, a.min_length, a.max_clip)
    if not merged:
        sys.exit(f"No appearances of {name} at least {a.min_length}s long.")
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
        parts, used = [], []
        for i, (d, f, s, ln) in enumerate(merged, 1):
            src = vpath(cfg, f)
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
            used.append((d, f, s, ln))
            print(f"  [{i}/{len(merged)}] {d}  {f} @ {fmt_t(s)} ({ln:.0f}s)")
        if not parts:
            sys.exit("No clips could be cut.")
        lst = os.path.join(td, "list.txt")
        Path(lst).write_text("".join(f"file '{p}'\n" for p in parts))
        tmp_out = out.with_name(out.stem + ".part.mp4")   # someone may be watching the old one
        p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat",
                            "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart",
                            str(tmp_out)], capture_output=True, text=True)
        if p.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            sys.exit(f"Joining the clips failed: {p.stderr.strip()[-300:]}")
        os.replace(tmp_out, out)
    # the clip list of what's really in it (a clip that couldn't be cut isn't), and what it was made from
    write_csv(rdir / f"{key}.csv", ["#", "date", "file", "from", "length_s", "reel_at", "reel_s"],
              [[i + 1, d, f, fmt_t(s), round(ln), fmt_t(sum(c[3] for c in used[:i])),
                round(sum(c[3] for c in used[:i]), 2)] for i, (d, f, s, ln) in enumerate(used)])
    (rdir / f"{key}.sig").write_text(clips_sig(merged))
    print(f"\nDone: {out}  (clip list with timestamps: {key}.csv)")

def cmd_reels(cfg, a):
    """Rebuild highlight reels whose clips have changed (after your ✓/✗ answers). Runs after match."""
    rdir = cfg.out / "reels"
    for mp4 in sorted(rdir.glob("*.mp4")) if rdir.exists() else []:
        if mp4.name.endswith(".part.mp4") or mp4.stem not in cfg.people:
            continue
        p = cfg.people[mp4.stem]
        merged = reel_clips(cfg, p["name"])
        sigf = rdir / f"{mp4.stem}.sig"
        if sigf.exists() and sigf.read_text().strip() == clips_sig(merged):
            continue
        if not merged:
            print(f"{p['name']}: no appearances left; the old reel is kept as it was.")
            continue
        print(f"\n{p['name']}'s reel is out of date: rebuilding")
        ra = argparse.Namespace(person=mp4.stem, pad=2, min_length=2, max_clip=60, captions=True, dry_run=False)
        try:
            cmd_reel(cfg, ra)
        except SystemExit as e:
            print(e)


# ======================================================================= run (all of it, for days)


def cmd_run(cfg, a):
    """Every step that still has work, in order. With --watch it never stops:
    a crash in one step is logged, and the loop carries on after a pause."""
    a.redo_thumbs = a.dry_run = a.force = False
    a.quiet_notify, a.top, a.min_videos = True, 40, None
    while True:
        t0, problems = time.time(), []
        steps = [("scan", cmd_scan), ("match", cmd_match)]
        if cfg.tr.get("model") and cfg.tr.get("enabled", True):
            steps.append(("transcribe", cmd_transcribe))
        steps.append(("index", cmd_index))
        steps.append(("others", cmd_others))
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
                log_error(cfg, f"run/{name}")
                print(f"{name} hit an error ({e}); carrying on with the next step.")
                problems.append(f"{name}: {type(e).__name__}")
        if time.time() - t0 > 600 or problems:   # don't ping for a quick no-op check
            notify(cfg, "run finished" + (" with problems" if problems else ""),
                   "; ".join(problems) or f"All steps done in {fmt_t(time.time() - t0)}. "
                   "Open the web page to see results.")
        if not a.watch:
            print(f"\n{time.ctime()}  all done.")
            return
        print(f"\n{time.ctime()}  sleeping {a.watch:g}h, then checking for new videos...")
        try:
            time.sleep(a.watch * 3600)
        except KeyboardInterrupt:
            return

def start_background(cfg, name, args):
    """Start a facefind job that outlives this one, logged where the web page shows jobs.
    If that job is already running, leave it (it will pick these videos up too)."""
    logs = cfg.out / "ui_logs"
    logs.mkdir(parents=True, exist_ok=True)
    pidf = logs / f"{name}.pid"
    try:
        os.kill(int(pidf.read_text()), 0)
        print(f"   ({name} is already running; it will get to these too)")
        return
    except (OSError, ValueError):
        pass
    log = logs / f"{name}.log"
    if log.exists():
        hist = logs / "history"
        hist.mkdir(exist_ok=True)
        os.replace(log, hist / f"{name}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(log.stat().st_mtime))}.log")
    fh = open(log, "w", encoding="utf-8")
    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} started: facefind {' '.join(args)}\n")
    fh.flush()
    p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())] + args, stdout=fh,
                         stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "OPENCV_LOG_LEVEL": "ERROR"})
    pidf.write_text(str(p.pid))


def cmd_process(cfg, a):
    """Everything for the videos you picked: faces, who's who, new faces to name, transcript."""
    a.limit, a.retry_errors, a.quiet_notify, a.redo_thumbs = 0, True, True, False
    a.top, a.min_videos, a.dry_run = 40, None, False
    if not cfg.only:
        sys.exit("process needs --only <video or folder>. For the whole library use `run`.")
    print("== 1/4  Finding every face in the video(s)")
    cmd_scan(cfg, a)
    if any(p["refs"].is_dir() and any(p["refs"].iterdir()) for p in cfg.people.values()):
        print("\n== 2/4  Looking for the people you've already named")
        try:
            cmd_match(cfg, a)
        except SystemExit as e:
            print(e)
    else:
        print("\n== 2/4  (nobody named yet, skipping)")
    print("\n== 3/4  Grouping faces that aren't anyone yet")
    a.scanned = True
    cmd_others(cfg, a)
    exe = cfg.tr.get("whisper", "whisper-cli")
    if not cfg.tr.get("enabled", True):
        print("\n== 4/4  Transcripts: turned off in Settings")
        cmd_index(cfg, a)
    elif cfg.tr.get("model") and Path(cfg.tr["model"]).exists() and (shutil.which(exe) or Path(exe).exists()):
        print("\n== 4/4  Transcripts: started as their own job (see 'Transcribe' on Home)")
        cmd_index(cfg, a)
        start_background(cfg, "transcribe", ["transcribe", str(cfg.path)] +
                         [x for o in cfg.only for x in ("--only", o)])
    else:
        print("\n== 4/4  (transcripts aren't set up yet, skipping; see Settings → Transcripts)")
        if (cfg.out / "segments.csv").exists():
            cmd_index(cfg, a)
    print("\nDone. Faces that aren't anyone yet are on the People tab, under “Who else is in here?”.")

# ======================================================================= ui

def make_playable(cfg, src, dest, status):
    """Convert a video the browser can't play (old camera MPEG-4, DV, mu-law audio...) into a
    plain H.264/AAC mp4, once. `status` is a dict the page polls for progress."""
    import threading
    dur = 0.0
    try:
        dur = float(json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(src)],
            capture_output=True, text=True, timeout=60).stdout)["format"]["duration"])
    except Exception:
        pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part.mp4")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
           "-vf", "yadif=deint=interlaced,scale='trunc(iw*sar/2)*2':ih,setsar=1,"
                  "scale='min(1280,iw)':-2,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac", "-ac", "2",
           "-b:a", "128k", "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(part)]

    def work():
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for line in p.stdout:
                if line.startswith("out_time_us=") and dur:
                    try:
                        status["pct"] = min(99, int(int(line.split("=")[1]) / 1e6 / dur * 100))
                    except ValueError:
                        pass
            err = p.stderr.read()
            if p.wait() == 0 and part.exists():
                os.replace(part, dest)
                status["state"] = "ready"
            else:
                status.update(state="failed", msg=err.strip()[-300:])
                with open(cfg.out / "errors.log", "a", encoding="utf-8") as fh:
                    fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} convert for browser {src}\n"
                             f"{err[-2000:]}\n-- file: {probe(src)}\n")
        except Exception as e:
            status.update(state="failed", msg=str(e))
            log_error(cfg, "convert for browser", str(src))
        finally:
            part.unlink(missing_ok=True)
        trim_play_cache(cfg)
    threading.Thread(target=work, daemon=True).start()


def browser_can_play(src):
    """True if every common browser plays this file as it is: H.264 (or VP8/VP9/AV1 in WebM)
    with AAC/MP3/Opus/Vorbis sound. Everything else (DV, MPEG-2, old camera MPEG-4,
    mu-law/PCM sound, AVI...) gets converted."""
    try:
        j = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=format_name:stream=codec_type,codec_name",
             "-of", "json", str(src)], capture_output=True, text=True, timeout=60).stdout or "{}")
    except Exception:
        return False
    fmt = j.get("format", {}).get("format_name", "")
    v = {x.get("codec_name") for x in j.get("streams", []) if x.get("codec_type") == "video"}
    a = {x.get("codec_name") for x in j.get("streams", []) if x.get("codec_type") == "audio"}
    if "mp4" in fmt or "mov" in fmt:
        return v <= {"h264"} and bool(v) and a <= {"aac", "mp3"}
    if "webm" in fmt or "matroska" in fmt and Path(src).suffix.lower() == ".webm":
        return v <= {"vp8", "vp9", "av1"} and bool(v) and a <= {"opus", "vorbis"}
    return False


def trim_play_cache(cfg):
    """Keep out/playable under [ui] play_cache_gb, dropping the least recently played."""
    d = cfg.out / "playable"
    files = sorted((f for f in d.rglob("*.mp4") if not f.name.endswith(".part.mp4")),
                   key=lambda f: f.stat().st_mtime) if d.exists() else []
    total = sum(f.stat().st_size for f in files)
    while files and total > cfg.play_cache_gb * 1e9:
        f = files.pop(0)
        total -= f.stat().st_size
        f.unlink(missing_ok=True)


UI_RUNNABLE = ["scan", "match", "transcribe", "index", "plex", "run", "others", "process", "thumbs"]
UI_CSVS = ["summary", "segments", "matrix", "index", "refs_report", "scores", "others",
           "corrections", "dates", "catalog"]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "person"


def config_add_person(path, name):
    """Append a [people.x] block to the config; returns the key. Comments are kept."""
    c = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    key, n = slug(name), 2
    while key in c.get("people", {}):
        key, n = f"{slug(name)}{n}", n + 1
    txt = Path(path).read_text(encoding="utf-8").rstrip("\n")
    Path(path).write_text(txt + f'\n\n[people.{key}]\nname = {json.dumps(name)}\n', encoding="utf-8")
    tomllib.loads(Path(path).read_text(encoding="utf-8"))   # still valid?
    return key


def config_set_person(path, key, field, value):
    """Set one field in a [people.key] block, editing the text so comments survive."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    head = next(i for i, l in enumerate(lines) if re.match(rf"\s*\[people\.{re.escape(key)}\]\s*(#.*)?$", l))
    end = next((i for i in range(head + 1, len(lines)) if re.match(r"\s*\[", lines[i])), len(lines))
    new = f"{field} = {value}"
    for i in range(head + 1, end):
        if re.match(rf"\s*{field}\s*=", lines[i]):
            lines[i] = new
            break
    else:
        lines.insert(head + 1, new)
    txt = "\n".join(lines)
    tomllib.loads(txt)   # never write a broken config
    Path(path).write_text(txt, encoding="utf-8")


def config_set(path, section, key, value):
    """Set `key = value` (value is a Python value) in [section] (None = top level), editing the
    text in place so comments survive. Adds the section if needed. Never writes a broken file."""
    lit = json.dumps(value) if isinstance(value, (str, list)) else str(value).lower() \
        if isinstance(value, bool) else str(value)
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    hdr = [i for i, l in enumerate(lines) if re.match(r"\s*\[[^\]]+\]\s*(#.*)?$", l)]
    if section is None:
        lo, hi = 0, (hdr[0] if hdr else len(lines))
    else:
        h = next((i for i in hdr if re.match(rf"\s*\[{re.escape(section)}\]\s*(#.*)?$", lines[i])), None)
        if h is None:
            lines += ["", f"[{section}]"]
            h = len(lines) - 1
        lo, hi = h + 1, next((i for i in hdr if i > h), len(lines))
    new = f"{key} = {lit}"
    for i in range(lo, hi):
        if re.match(rf"\s*{re.escape(key)}\s*=", lines[i]):
            lines[i] = new
            break
    else:
        at = lo if section else hi
        while section is None and at > 0 and not lines[at - 1].strip():
            at -= 1
        lines.insert(at, new)
    txt = "\n".join(lines)
    tomllib.loads(txt)
    Path(path).write_text(txt, encoding="utf-8")


def config_remove_person(path, key):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    h = next(i for i, l in enumerate(lines) if re.match(rf"\s*\[people\.{re.escape(key)}\]", l))
    e = next((i for i in range(h + 1, len(lines)) if re.match(r"\s*\[", lines[i])), len(lines))
    while e > h + 1 and not lines[e - 1].strip():
        e -= 1
    txt = "\n".join(lines[:h] + lines[e:])
    tomllib.loads(txt)
    Path(path).write_text(txt, encoding="utf-8")


_load_ok = {}


def models_load_error(cfg):
    """'' if OpenCV can actually load the face models, else why not (cached per model files)."""
    if missing_models(cfg.models):
        return "missing"
    key = tuple((cfg.models / n).stat().st_mtime for n in MODEL_MIN_BYTES)
    if key not in _load_ok:
        try:
            load_models(cfg.models, 0.7)
            _load_ok[key] = ""
        except cv2.error as e:
            _load_ok[key] = str(e)
    return _load_ok[key]


OPENCV_NO_PROTOBUF = (
    "This OpenCV was built without Protobuf, so it can't read the face models (.onnx).\n"
    "On FreeBSD the py312-opencv-python-headless package is built that way. Fix: use the main\n"
    "opencv package's Python bindings, or build graphics/opencv from ports with Python enabled.\n"
    "See the README, 'FreeBSD: OpenCV that can read the models'.")


def setup_problems(cfg):
    """What stands between this config and a first run, in plain words (for the web page)."""
    out = []
    if not cfg.videos.is_dir():
        out.append(("videos", f"Can't see the videos folder ({cfg.videos}). Set it in Settings."))
    for label, root in cfg.roots[1:]:
        if not root.is_dir():
            out.append(("videos", f"Can't see the extra videos folder {root}. Is the share mounted?"))
    if missing_models(cfg.models):
        out.append(("models", "The face models aren't downloaded yet."))
    else:
        e = models_load_error(cfg)
        if e:
            out.append(("opencv", OPENCV_NO_PROTOBUF if "Protobuf" in e else
                        f"OpenCV can't load the face models: {e[-300:]}"))
    if not shutil.which("ffmpeg"):
        out.append(("ffmpeg", "ffmpeg isn't installed (or isn't on PATH)."))
    return out


def srt_to_vtt(path):
    out = ["WEBVTT", ""]
    for s0, e0, text in parse_srt(path):
        f = lambda t: f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"
        out += [f"{f(s0)} --> {f(e0)}", text, ""]
    return "\n".join(out)


def cmd_ui(cfg, a):
    import http.server
    import signal
    import urllib.parse
    jobs = {}   # name -> Popen
    fails = {}  # ip -> times of wrong passwords
    converting = {}   # video -> progress of making a browser-playable copy
    direct = {}       # video -> can the browser play the original?
    logs = cfg.out / "ui_logs"
    logs.mkdir(exist_ok=True)
    me = Path(__file__).resolve()

    def inside(base, sub):
        f = (base / sub).resolve()
        f.relative_to(base.resolve())   # raises if someone tries ../../
        return f

    cfg_mtime = [cfg.path.stat().st_mtime]

    def job_names():
        return sorted(f.stem for f in logs.glob("*.log"))

    def job_pid(name):
        try:
            return int((logs / f"{name}.pid").read_text())
        except (OSError, ValueError):
            return None

    def alive(name):
        if name in jobs:
            rc = jobs[name].poll()
            if rc not in (None, 0, -15) and not getattr(jobs[name], "_told", False):
                jobs[name]._told = True   # a job that failed: say so where you'll see it
                console(f"job '{name}' stopped with an error (exit {rc}); its log is on Home")
            return rc is None
        pid = job_pid(name)
        if not pid:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def start(name, args):
        if alive(name):
            raise ValueError(f"{name} is already running")
        old = logs / f"{name}.log"
        if old.exists():   # keep the last 10 runs of each job
            hist = logs / "history"
            hist.mkdir(exist_ok=True)
            os.replace(old, hist / f"{name}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(old.stat().st_mtime))}.log")
            for f in sorted(hist.glob(f"{name}-*.log"))[:-10]:
                f.unlink()
        fh = open(logs / f"{name}.log", "w", encoding="utf-8")
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} started: facefind {' '.join(args)}\n")
        fh.flush()
        # its own session: closing the page (or restarting `ui`) doesn't kill a days-long scan
        jobs[name] = subprocess.Popen([sys.executable, "-u", str(me)] + args, stdout=fh,
                                      stderr=subprocess.STDOUT, start_new_session=True,
                                      env={**os.environ, "PYTHONIOENCODING": "utf-8", "OPENCV_LOG_LEVEL": "ERROR"})
        (logs / f"{name}.pid").write_text(str(jobs[name].pid))

    def stop(name):
        pid = jobs[name].pid if name in jobs else job_pid(name)
        if pid and alive(name):
            try:
                os.killpg(pid, signal.SIGTERM)   # the job and its worker processes; tidy, like Ctrl-C
            except (OSError, AttributeError):
                os.kill(pid, signal.SIGTERM)

    # Walking every videos folder (an iPhone dump is tens of thousands of files) is slow, so the list
    # is remembered and refreshed in the background; results are found with one walk of out/.
    import threading
    vcache = {"names": None, "t": 0.0, "busy": False}
    rg_cache = {}
    searcher = SearchIndex()
    csv_cache = {}

    def refresh_videos():
        try:
            vcache["names"] = [rel(cfg, v) for v in list_videos(cfg, everything=True)] if videos_ok(cfg) else []
            vcache["t"] = time.time()
        except Exception:
            log_error(cfg, "listing videos")
        finally:
            vcache["busy"] = False

    def video_names():
        stale = time.time() - vcache["t"] > 120
        if vcache["names"] is None:          # first time: we have to wait for it
            refresh_videos()
        elif stale and not vcache["busy"]:
            vcache["busy"] = True
            threading.Thread(target=refresh_videos, daemon=True).start()
        return vcache["names"] or []

    def results(base, *suffixes):
        """{video name: (suffix, mtime)} for result files under base, in one walk."""
        out = {}
        if base.exists():
            for root, _, fs in os.walk(base):
                for f in fs:
                    for suf in suffixes:
                        if f.endswith(suf):
                            full = os.path.join(root, f)
                            name = os.path.relpath(full, base).replace(os.sep, "/")[:-len(suf)]
                            out.setdefault(name, {})[suf] = full
        return out

    def library():
        st, skipped, dup = {}, excluded(cfg), dupes(cfg)
        fr = results(cfg.faces_dir, ".npz", ".npz.err", ".npz.lock")
        tr = results(cfg.subs_dir, ".srt", ".err", ".srt.lock")
        for r in video_names():
            f, t = fr.get(r, {}), tr.get(r, {})
            se, te = f.get(".npz.err"), t.get(".err")
            st[r] = dict(
                s=1 if ".npz" in f else -1 if se else 2 if ".npz.lock" in f else 0,
                m=int(os.path.getmtime(f[".npz"])) if ".npz" in f else 0,   # when it was processed
                x=1 if r in skipped else 0,
                d=dup.get(r, ""),   # a duplicate: the copy that's used instead
                t=1 if ".srt" in t else -1 if te else 2 if ".srt.lock" in t else 0,
                se=Path(se).read_text(errors="replace")[-200:] if se and ".npz" not in f else "",
                te=Path(te).read_text(errors="replace")[-200:] if te and ".srt" not in t else "")
        return st

    def reload():   # the page can edit the config; pick up changes (ours or by hand)
        nonlocal cfg
        m = cfg.path.stat().st_mtime
        if m != cfg_mtime[0]:
            cfg, cfg_mtime[0] = Cfg(cfg.path), m
            vcache["names"] = None

    def job_info(n):
        """running?, last log write, when it started and its latest line (for 'applying… 3 min · step')"""
        f = logs / f"{n}.log"
        st = f.stat()
        info = {"running": alive(n), "t": st.st_mtime}
        if info["running"]:
            try:
                with open(f, "rb") as fh:
                    head = fh.readline().decode("utf-8", "replace")
                    fh.seek(max(0, st.st_size - 4000))
                    tail = fh.read().decode("utf-8", "replace").replace("\r", "\n")
                m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", head)
                info["started"] = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) if m else st.st_ctime
                lines = [re.sub(r"^\d{4}-\d\d-\d\d [\d:]+ (\[\w+\] )?", "", x).strip() for x in tail.split("\n")]
                info["last"] = next((x for x in reversed(lines) if x), "")[:120]
            except OSError:
                pass
        return info

    def pending_answers():
        """How many answers (✓ ✗ ✕, named faces, added photos) came in after the last match."""
        sf = cfg.out / "segments.csv"
        last = sf.stat().st_mtime if sf.exists() else 0
        n = 0
        cf = cfg.out / "corrections.csv"
        if cf.exists() and cf.stat().st_mtime > last:
            n += sum(1 for r in csv.DictReader(open(cf, encoding="utf-8"))
                     if added_time(r.get("added")) + 60 > last)
        for p in cfg.people.values():   # photos/faces added or removed since
            for d in (p["refs"], p["refs"] / "removed"):
                if d.is_dir() and d.stat().st_mtime > last:
                    n += sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS and f.stat().st_mtime > last)
        return n

    def status():
        reload()
        rs = video_names()
        vids = rs
        fr = results(cfg.faces_dir, ".npz", ".npz.err")
        tr = results(cfg.subs_dir, ".srt", ".err")
        people = []
        about = read_about(cfg)
        for k, p in cfg.people.items():
            chk = cfg.out / "refs_check" / k
            photos = []
            for f in sorted(p["refs"].glob("*")) if p["refs"].is_dir() else []:
                if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("._"):
                    used = (chk / f"{f.stem}.jpg").exists()
                    crop = f"{f.stem}.jpg" if used else f"NOT_USED_{f.stem}.jpg" \
                        if (chk / f"NOT_USED_{f.stem}.jpg").exists() else ""
                    photos.append(dict(photo=f.name, crop=crop, used=used))
            people.append(dict(key=k, name=p["name"], refs_dir=str(p["refs"]), photos=photos, born=p["born"],
                               threshold=p["threshold"], picture=p["picture"],
                               about=about.get(k, {}),
                               faces=sorted(f.name for f in chk.glob("*.jpg")) if chk.is_dir() else []))
        return dict(
            videos=len(vids), videos_dir=" + ".join(str(r) for _, r in cfg.roots), host=HOST,
            scanned=sum(".npz" in fr.get(r, {}) for r in rs),
            scan_err=sum(".npz.err" in fr.get(r, {}) and ".npz" not in fr.get(r, {}) for r in rs),
            transcribed=sum(".srt" in tr.get(r, {}) for r in rs),
            tr_err=sum(".err" in tr.get(r, {}) and ".srt" not in tr.get(r, {}) for r in rs),
            interval=cfg.interval, people=people, others=(cfg.out / "others.csv").exists(),
            pending=pending_answers(),
            setup=setup_problems(cfg), config=str(cfg.path),
            roots=[{"label": l, "name": l or cfg.videos.name or "videos"} for l, _ in cfg.roots], plex=bool(cfg.plex.get("token")),
            reels=sorted(f.name for f in (cfg.out / "reels").glob("*.mp4") if not f.name.endswith(".part.mp4")),
            reelv={f.name: int(f.stat().st_mtime) for f in (cfg.out / "reels").glob("*.mp4")},
            jobs={n: job_info(n) for n in job_names()}, login=bool(read_auth(cfg)), public_url=cfg.public_url)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def end_headers(self):   # on every answer: no framing, no type sniffing, no leaking URLs elsewhere
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Cache-Control", self.cache or "no-store")
            super().end_headers()

        cache = None

        def client_ip(self):
            ip = self.client_address[0]
            if ip in ("127.0.0.1", "::1") and self.headers.get("X-Forwarded-For"):   # nginx on Tigger: trust it
                return self.headers["X-Forwarded-For"].split(",")[-1].strip()
            return ip

        def https(self):
            return self.headers.get("X-Forwarded-Proto") == "https"

        def gate(self, path, post=False):
            """With a password set: only a logged-in browser gets in. True = go ahead."""
            auth = read_auth(cfg)
            if not auth:
                return True
            if path in ("/login", "/api/login"):
                return True
            if not post and re.fullmatch(r"/s/[A-Za-z0-9_-]{20,40}(/v)?", path):   # a share link: just that video
                return True
            if post:   # a form on some other website can't make your browser change things here
                origin = self.headers.get("Origin") or self.headers.get("Referer") or ""
                host = urllib.parse.urlparse(origin).netloc
                if host and host != self.headers.get("Host"):
                    self.send({"ok": False, "error": "refused: request from another website"}, code=403)
                    return False
            cookies = dict(c.strip().split("=", 1) for c in (self.headers.get("Cookie") or "").split(";") if "=" in c)
            if session_ok(auth, cookies.get("ff_session")):
                return True
            if path.startswith("/api/") or post:
                self.send({"ok": False, "error": "please log in", "login": True}, code=401)
            else:
                self.send_response(302)
                self.send_header("Location", "/login")
                self.send_header("Content-Length", "0")
                self.end_headers()
            return False

        def login(self):
            ip, now = self.client_ip(), time.time()
            tries = [t for t in fails.get(ip, []) if now - t < 900]
            if len(tries) >= 8:   # guessing: slow right down
                console(f"login: too many wrong passwords from {ip}")
                return self.send({"ok": False, "error": "Too many tries. Wait 15 minutes."}, code=429)
            auth = read_auth(cfg)
            pw = str(json.loads(self.body() or b"{}").get("password", ""))
            if not auth or not check_password(auth, pw):
                fails[ip] = tries + [now]
                time.sleep(1)
                console(f"login: wrong password from {ip}")
                return self.send({"ok": False, "error": "Wrong password"}, code=401)
            fails.pop(ip, None)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Set-Cookie", f"ff_session={make_session(auth)}; Path=/; Max-Age={30 * 86400}; HttpOnly; "
                             f"SameSite=Lax" + ("; Secure" if self.https() else ""))
            body = b'{"ok":true}'
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send(self, body, ctype="application/json", code=200, gz=None):
            if not isinstance(body, bytes):
                body = (json.dumps(body, separators=(",", ":")) if ctype == "application/json" else body).encode()
            zipped = "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 16000
            if zipped:   # big answers (thousands of rows) are ~10x smaller compressed
                import gzip
                body = gz if gz is not None else gzip.compress(body, 5)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if zipped:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, f, download=False):
            # pictures/videos: this browser may keep them a while (private: never a shared cache)
            self.cache = "private, max-age=3600" if f.suffix.lower() in (".jpg", ".png") else "private, no-transform"
            ctype = {".jpg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4",
                     ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
                     ".csv": "text/csv", ".txt": "text/plain; charset=utf-8"}.get(f.suffix.lower(), "application/octet-stream")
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
            if download:   # save it, don't play it (works the same through nginx and on phones)
                ascii_name = re.sub(r'[^A-Za-z0-9._ -]', "_", f.name)
                self.send_header("Content-Disposition", f"attachment; filename=\"{ascii_name}\"; "
                                 f"filename*=UTF-8''{urllib.parse.quote(f.name)}")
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
            qs = dict(urllib.parse.parse_qsl(u.query))
            self.cache = None
            if not self.gate(path):
                return
            try:
                if path == "/login":
                    return self.send(LOGIN_HTML, "text/html; charset=utf-8")
                m = re.fullmatch(r"/s/([A-Za-z0-9_-]{20,40})(/v)?", path)
                if m:   # someone opened a share link
                    import html
                    sh = share_lookup(cfg, m.group(1), None if m.group(2) else "views")
                    if not sh:
                        return self.send("This link has been turned off, or isn't right.", "text/plain; charset=utf-8", 404)
                    src = inside_video(cfg, sh["file"])
                    if m.group(2):
                        if qs.get("dl") == "1":
                            share_lookup(cfg, m.group(1), "downloads")
                        return self.send_file(src, download=qs.get("dl") == "1")
                    meta = read_catalog(cfg).get(sh["file"], {})
                    d = read_dates_row(cfg, sh["file"])
                    return self.send(SHARE_HTML.format(
                        title=html.escape(meta.get("title") or Path(sh["file"]).stem), token=m.group(1),
                        sub=html.escape(" · ".join(x for x in (d, meta.get("place", "")) if x)),
                        mb=round(src.stat().st_size / 1e6)), "text/html; charset=utf-8")
                if path == "/api/shares":   # every link you've given out
                    return self.send(read_shares(cfg)[::-1])
                if path == "/":
                    return self.send(UI_HTML, "text/html; charset=utf-8")
                if path == "/api/status":
                    return self.send(status())
                if path == "/api/library":
                    return self.send(library())
                if path == "/api/config":
                    return self.send(tomllib.loads(cfg.path.read_text(encoding="utf-8")))
                if path.startswith("/api/csv/"):
                    name = path[9:]
                    f = cfg.out / f"{name}.csv"
                    if name not in UI_CSVS or not f.exists():
                        return self.send([])
                    key = (name, f.stat().st_mtime)
                    if csv_cache.get(name, (None,))[0] != key:   # read and pack each file once per change
                        import gzip
                        with open(f, encoding="utf-8") as fh:
                            raw = json.dumps(list(csv.DictReader(fh)), separators=(",", ":")).encode()
                        csv_cache[name] = (key, raw, gzip.compress(raw, 5) if len(raw) > 16000 else None)
                    _, raw, gz = csv_cache[name]
                    return self.send(raw, gz=gz)
                if path.startswith("/api/log/"):
                    f = logs / (path[9:] + ".log")
                    txt = f.read_text(errors="replace")[-20000:] if f.exists() else ""
                    return self.send(txt, "text/plain; charset=utf-8")
                if path.startswith("/out/"):
                    return self.send_file(inside(cfg.out, path[5:]))
                if path.startswith("/video/"):
                    return self.send_file(inside_video(cfg, path[7:]), download=qs.get("dl") == "1")
                if path.startswith("/api/playable/"):
                    r = path[14:]
                    src = inside_video(cfg, r)
                    dest = inside(cfg.out / "playable", r + ".mp4")
                    if dest.exists():
                        os.utime(dest)   # recently played: keep it in the cache
                        return self.send({"state": "ready", "url": "/out/" + urllib.parse.quote(
                            dest.relative_to(cfg.out).as_posix())})
                    if r not in direct:
                        direct[r] = browser_can_play(src)
                    if direct[r] and not qs.get("force"):
                        return self.send({"state": "direct", "url": "/video/" + urllib.parse.quote(r)})
                    st = converting.get(r)
                    if not st or st["state"] == "failed" and qs.get("retry"):
                        st = converting[r] = {"state": "converting", "pct": 0}
                        make_playable(cfg, src, dest, st)
                    return self.send(st)
                if path == "/api/search":
                    people = [x for x in qs.get("p", "").split("|") if x]
                    dates = {}
                    df = cfg.out / "dates.csv"
                    if df.exists():
                        dates = {r["file"]: (r["date"], r["source"]) for r in csv.DictReader(open(df, encoding="utf-8"))}
                    proc = {r: v["mtime"] for r, v in FaceDB(cfg).meta["videos"].items()}
                    res = searcher.search(cfg, qs.get("q", ""), people, qs.get("mode", "together"),
                                          qs.get("sort", "name"), dates, proc)
                    page, per = max(1, int(qs.get("page", 1))), 100
                    return self.send({"total": len(res), "videos": len({m["file"] for m in res}),
                                      "indexed": bool(searcher.key), "rows": res[(page - 1) * per:page * per]})
                if path.startswith("/api/reel/"):   # a reel's clips, and whether your answers changed them
                    key = path[10:]
                    p = cfg.people.get(key)
                    f = cfg.out / "reels" / f"{key}.csv"
                    if not p or not f.exists():
                        return self.send({"clips": [], "stale": False})
                    sigf = cfg.out / "reels" / f"{key}.sig"
                    stale = not sigf.exists() or ((cfg.out / "segments.csv").exists() and
                                                  sigf.read_text().strip() != clips_sig(reel_clips(cfg, p["name"])))
                    return self.send({"clips": list(csv.DictReader(open(f, encoding="utf-8"))), "stale": stale,
                                      "name": p["name"]})
                if path == "/api/later":   # the 'set aside for later' shelf
                    return self.send(read_later(cfg)[::-1])
                if path == "/api/video":   # everything about one video, for its page
                    r = qs["file"]
                    src = inside_video(cfg, r)
                    st = src.stat()
                    meta = read_catalog(cfg).get(r, {})
                    dates = {}
                    df = cfg.out / "dates.csv"
                    if df.exists():
                        dates = {x["file"]: x for x in csv.DictReader(open(df, encoding="utf-8"))}
                    v = FaceDB(cfg).meta["videos"].get(r)
                    srt = cfg.subs_dir / (r + ".srt")
                    lines = [dict(t=a, said=t) for a, b, t in parse_srt(srt)][:400] if srt.exists() else []
                    paths = {"Tigger": str(src)}
                    main = cfg.videos.resolve()
                    try:   # the same file as the other computers see the share (Settings → Your videos)
                        sub = src.relative_to(main)
                        for who, key, sep in (("Windows", "windows_path", "\\"), ("Mac", "mac_path", "/")):
                            base = str(cfg.ui.get(key, "") or "").rstrip("\\/")
                            if base:
                                paths[who] = base + sep + sep.join(sub.parts)
                    except ValueError:
                        pass
                    return self.send(dict(file=r, size=st.st_size, meta=meta, date=dates.get(r, {}), paths=paths,
                                          duration=v["duration"] if v else None, faces=v["n"] if v else 0,
                                          dup=dupes(cfg).get(r, ""), excluded=r in excluded(cfg), transcript=lines))
                if path.startswith("/api/teach/"):   # what you've told facefind about one person
                    key = path[11:]
                    p = cfg.people.get(key)
                    if not p:
                        return self.send([])
                    segs = {}
                    sf = cfg.out / "segments.csv"
                    if sf.exists():
                        for g in csv.DictReader(open(sf, encoding="utf-8")):
                            if g["person"] == p["name"] and g.get("box"):
                                segs.setdefault(g["file"], []).append(g)
                    db = FaceDB(cfg)
                    out = []
                    uf = cfg.out / "unused_refs.csv"
                    unused = {(u["file"], u["seconds"]) for u in csv.DictReader(open(uf, encoding="utf-8"))
                              if u["person"] == key} if uf.exists() else set()
                    for c in read_corrections(cfg):
                        if c["person"] not in (key, p["name"]):
                            continue
                        t0, item = float(c["seconds"]), None
                        if c.get("box"):
                            v = db.meta["videos"].get(c["file"])
                            item = dict(t=c["seconds"], box=c["box"], wh=" ".join(map(str, v["wh"])) if v else "")
                        else:   # the appearance it was given on
                            for g in segs.get(c["file"], []):
                                if hms_to_s(g["start"]) - 1 <= t0 <= hms_to_s(g["end"]) + cfg.interval + 1:
                                    item = dict(t=g["peak_at"], box=g["box"], wh=g["frame_wh"])
                                    break
                        if item is None:   # no longer matched there: the biggest face at that moment
                            d = db.get(c["file"])
                            if d is not None and len(d["t"]):
                                near = np.flatnonzero(np.abs(d["t"] - t0) == np.abs(d["t"] - t0).min())
                                i = near[int(np.argmax(d["box"][near, 2] * d["box"][near, 3]))]
                                item = dict(t=f"{float(d['t'][i]):.1f}", box=" ".join(str(int(v)) for v in d["box"][i]),
                                            wh=" ".join(str(int(v)) for v in d["frame_wh"]))
                        out.append(dict(file=c["file"], seconds=c["seconds"], person=c["person"],
                                        verdict=c["verdict"], added=c.get("added", ""), time=c.get("time", ""),
                                        unused=(c["file"], c["seconds"]) in unused, **(item or {})))
                    return self.send(out)
                if path == "/api/review_groups":   # slow on a big library: keep it until something changes
                    def mt(f):
                        return f.stat().st_mtime if f.exists() else 0
                    key = (qs.get("file", ""), qs.get("later", ""), mt(cfg.out / "segments.csv"),
                           mt(cfg.out / "corrections.csv"), mt(cfg.out / "review_later.csv"))
                    if rg_cache.get("key") != key:
                        rg_cache.update(key=key, val=review_groups(cfg, qs.get("file") or None, bool(qs.get("later"))))
                    return self.send(rg_cache["val"])
                if path == "/api/others_similar":   # which waiting faces look like the same person
                    rows = read_others(cfg)
                    ids, C = [], []
                    for r in rows:
                        f = cfg.out / "others" / f"{r['group']}.npy"
                        if f.exists():
                            c = np.load(f).astype(np.float32).reshape(128)
                            ids.append(r["group"])
                            C.append(c / (np.linalg.norm(c) + 1e-9))
                    if not ids:
                        return self.send({"sim": {}, "fam": {}})
                    M = np.stack(C) @ np.stack(C).T
                    near = M >= 0.42
                    fam, n = {}, 0
                    for i in range(len(ids)):   # families: groups connected by looking alike
                        if ids[i] in fam:
                            continue
                        stack = [i]
                        while stack:
                            k = stack.pop()
                            if ids[k] in fam:
                                continue
                            fam[ids[k]] = n
                            stack += [int(x) for x in np.flatnonzero(near[k]) if ids[x] not in fam]
                        n += 1
                    sim = {ids[i]: [ids[k] for k in np.argsort(-M[i]) if k != i and near[i, k]]
                           for i in range(len(ids))}
                    return self.send({"sim": sim, "fam": fam})
                if path == "/api/faces_at":   # every face the scan saw nearest this moment
                    inside_video(cfg, qs["file"])
                    d = FaceDB(cfg).get(qs["file"])
                    if d is None:
                        return self.send([])
                    if not len(d["t"]):
                        return self.send([])
                    t0 = float(qs["t"])
                    tt = d["t"][int(np.argmin(np.abs(d["t"] - t0)))]
                    idx = np.flatnonzero((d["t"] == tt) & (np.minimum(d["box"][:, 2], d["box"][:, 3]) >= 24))
                    idx = idx[np.argsort(d["box"][idx, 0])]   # left to right, as on screen
                    wh = " ".join(str(int(x)) for x in d["frame_wh"])
                    return self.send([{"t": float(tt), "box": " ".join(str(int(v)) for v in d["box"][i]),
                                       "wh": wh} for i in idx])
                if path == "/api/crop":   # one face, cut from a video frame, cached
                    src = inside_video(cfg, qs["file"])
                    dest = crop_path(cfg, qs["file"], qs["t"], qs["box"])
                    if not dest.exists():
                        box = [float(x) for x in qs["box"].split()]
                        wh = [int(x) for x in qs["wh"].split()]
                        bad = dest.with_suffix(".failed")
                        if bad.exists():
                            return self.send(bad.read_text(), "text/plain", 404)
                        try:
                            ok = grab_face(cfg, src, float(qs["t"]), box, wh, dest, mark=True)
                            why = "" if ok else f"ffmpeg couldn't get a frame at {qs['t']}s: {probe(src)}"
                        except Exception as e:
                            ok, why = False, f"{type(e).__name__}: {e}"
                        if not ok:
                            log_error(cfg, "face picture", f"{qs['file']} @ {qs['t']}: {why}")
                            bad.parent.mkdir(parents=True, exist_ok=True)
                            bad.write_text(why)
                            return self.send(why, "text/plain", 404)
                    return self.send_file(dest)
                if path.startswith("/api/probe/"):
                    return self.send({"info": probe(inside_video(cfg, path[11:]))})
                if path.startswith("/api/vtt/"):
                    f = inside(cfg.subs_dir, path[9:] + ".srt")
                    return self.send(srt_to_vtt(f) if f.exists() else "WEBVTT\n", "text/vtt; charset=utf-8")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return   # the page went away before we answered
            except (ValueError, OSError) as e:
                log_error(cfg, "ui GET", path)
                if path.startswith("/api/"):   # say what went wrong; a bare 404 hides it
                    return self.send(f"{type(e).__name__}: {e}"[:300], "text/plain", 500)
            except Exception as e:
                log_error(cfg, "ui GET", path)
                return self.send(f"error: {type(e).__name__}: {e}"[:300] + " (details in errors.log)", "text/plain", 500)
            self.send("not found", "text/plain", 404)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 60_000_000:
                raise ValueError("too big")
            return self.rfile.read(n)

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if not self.gate(path, post=True):
                return
            try:
                if path == "/api/login":
                    return self.login()
                if path == "/api/logout":
                    self.send_response(200)
                    self.send_header("Set-Cookie", "ff_session=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    return self.wfile.write(b"{}")
                if path == "/api/password":   # change it from Settings (needs the current one)
                    j = json.loads(self.body() or b"{}")
                    auth = read_auth(cfg)
                    if auth and not check_password(auth, str(j.get("current", ""))):
                        return self.send({"ok": False, "error": "The current password is wrong"}, code=403)
                    set_password(cfg, str(j.get("new", "")))
                    return self.send({"ok": True})
                return self.post()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return   # the page went away (reloaded, closed) before we answered: nothing to report
            except Exception as e:   # tell the page what went wrong, in words
                log_error(cfg, "ui POST", self.path)
                return self.send({"ok": False, "msg": f"{type(e).__name__}: {e}"}, code=400)

        def post(self):
            reload()
            u = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(u.path)
            qs = dict(urllib.parse.parse_qsl(u.query))
            if path == "/api/report":
                f = make_report(cfg)
                return self.send({"ok": True, "file": f.relative_to(cfg.out).as_posix()})
            if path == "/api/clientlog":   # errors in the browser, so they're in the report too
                j = json.loads(self.body()[:20000] or b"{}")
                with open(cfg.out / "errors.log", "a", encoding="utf-8") as fh:
                    fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} browser "
                             f"{self.headers.get('User-Agent', '')[:120]}\n{json.dumps(j)[:4000]}\n")
                console("in the web page: " + str(j.get("msg") or j.get("video_error") or j.get("error") or j)[:200])
                return self.send({"ok": True})
            if path == "/api/detect_at":   # faces in the exact paused frame
                j = json.loads(self.body())
                ids = faces_in_frame(cfg, inside_video(cfg, j["file"]), float(j["t"]))
                return self.send({"ok": True, "faces": [{"id": i, "url": f"/out/crops/live/{i}.jpg"} for i in ids]})
            if path == "/api/name_face":   # a face from the player becomes a reference (with fingerprint)
                j = json.loads(self.body())
                fid = re.sub(r"[^0-9a-f_]", "", j["id"])
                src = cfg.out / "crops" / "live" / f"{fid}.jpg"
                if not src.exists():
                    raise ValueError("that face has expired; click 'Name the faces here' again")
                nm = j["name"].strip()[:60]
                key = next((k for k, p in cfg.people.items() if p["name"].lower() == nm.lower()), None) \
                    or config_add_person(cfg.path, nm)
                reload()
                d = cfg.people[key]["refs"]
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, d / f"from_player_{fid}.jpg")
                shutil.copyfile(src.with_suffix(".npy"), d / f"from_player_{fid}.npy")
                forget_not(cfg, key, [np.load(src.with_suffix(".npy")).astype(np.float32).reshape(128)])
                return self.send({"ok": True, "key": key, "name": cfg.people[key]["name"]})
            if path == "/api/correct_many":   # answer a whole group at once
                j = json.loads(self.body())
                for it in j["items"]:
                    if it["person"] in cfg.people and it["verdict"] in ("yes", "no", "noface"):
                        add_correction(cfg, it["file"], float(it["t"]), it["person"], it["verdict"], it.get("box", ""))
                return self.send({"ok": True, "n": len(j["items"])})
            if path == "/api/share":   # a permanent link to one video, for family
                j = json.loads(self.body())
                inside_video(cfg, j["file"])
                tok = share_link(cfg, j["file"], str(j.get("note", ""))[:200])
                return self.send({"ok": True, "token": tok, "path": f"/s/{tok}"})
            if path == "/api/unshare":   # turn a link off (it stays listed, marked off)
                j = json.loads(self.body())
                with SHARE_LOCK:
                    rows = read_shares(cfg)
                    for x in rows:
                        if x["token"] == j["token"]:
                            x["off"] = "1"
                    write_shares(cfg, rows)
                return self.send({"ok": True})
            if path == "/api/video":   # save what you know about a video
                j = json.loads(self.body())
                src = inside_video(cfg, j["file"])
                cat = read_catalog(cfg)
                row = cat.get(j["file"], {"file": j["file"]})
                if not row.get("fp"):
                    row["fp"] = file_fingerprint(src, src.stat().st_size)
                for k in ("title", "place", "tags", "notes", "favorite"):
                    if k in j:
                        row[k] = str(j[k]).strip()[:4000]
                row["updated"] = time.strftime("%Y-%m-%d %H:%M")
                cat[j["file"]] = row
                write_catalog(cfg, list(cat.values()))
                return self.send({"ok": True})
            if path == "/api/dupe":   # use this copy instead / these aren't duplicates
                j = json.loads(self.body())
                for x in (j["a"], j.get("b") or j["a"]):
                    inside_video(cfg, x)
                f = cfg.out / "dup_choices.csv"
                rows = list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []
                rows = [r for r in rows if not ({r["a"], r["b"]} == {j["a"], j.get("b", "")})
                        and not (j["choice"] == "use" and r["choice"] == "use" and r["a"] in (j["a"], j.get("b")))]
                rows.append(dict(a=j["a"], b=j.get("b", ""), choice=j["choice"]))
                write_csv(f, ["a", "b", "choice"], [[r["a"], r["b"], r["choice"]] for r in rows])
                find_dupes(cfg, quiet=True)
                return self.send({"ok": True})
            if path == "/api/exclude":   # "nobody we know is in here"
                j = json.loads(self.body())
                for f in j["files"]:
                    inside_video(cfg, f)
                set_excluded(cfg, j["files"], bool(j.get("on", True)))
                if j.get("on", True):   # their faces stop waiting to be named too
                    gone = set(j["files"])
                    write_others(cfg, [r for r in read_others(cfg)
                                       if not set(filter(None, r["files"].split(";"))) <= gone])
                return self.send({"ok": True})
            if path.startswith("/api/picture/"):   # the face shown for a person
                key, u = path[13:], qs.get("u", "")
                if key not in cfg.people or not (u == "" or u.startswith("/out/refs_check/") or u.startswith("/api/crop?")):
                    raise ValueError("not a picture facefind made")
                config_set_person(cfg.path, key, "picture", json.dumps(u))
                return self.send({"ok": True})
            if path.startswith("/api/born/"):
                key = path[10:]
                y = qs.get("y", "").strip()
                if key not in cfg.people or (y and not (y.isdigit() and 1900 <= int(y) <= 2100)):
                    raise ValueError("a year like 1999, or empty")
                config_set_person(cfg.path, key, "born", int(y) if y else 0)
                return self.send({"ok": True})
            if path == "/api/correct":
                j = json.loads(self.body())
                if j["person"] not in cfg.people or j["verdict"] not in ("yes", "no", "noface"):
                    raise ValueError("unknown person")
                inside_video(cfg, j["file"])
                add_correction(cfg, j["file"], float(j["t"]), j["person"], j["verdict"], j.get("box", ""))
                return self.send({"ok": True})
            if path == "/api/person":
                name = json.loads(self.body())["name"].strip()[:60]
                if not name:
                    raise ValueError("needs a name")
                key = config_add_person(cfg.path, name)
                reload()
                cfg.people[key]["refs"].mkdir(parents=True, exist_ok=True)
                return self.send({"ok": True, "key": key})
            if path.startswith("/api/upload/"):
                key = path[12:]
                name = Path(qs.get("name", "photo.jpg")).name
                if key not in cfg.people or Path(name).suffix.lower() not in IMAGE_EXTS:
                    raise ValueError("photos only (jpg, png, ...)")
                d = cfg.people[key]["refs"]
                d.mkdir(parents=True, exist_ok=True)
                dest = d / name
                if dest.exists():
                    dest = d / f"{dest.stem}_{int(time.time())}{dest.suffix}"
                dest.write_bytes(self.body())
                return self.send({"ok": True})
            if path.startswith("/api/setaside/"):
                key = path[14:]
                src = inside(cfg.people[key]["refs"], Path(qs["photo"]).name)
                (src.parent / "removed").mkdir(exist_ok=True)
                os.replace(src, src.parent / "removed" / src.name)
                if src.with_suffix(".npy").exists():
                    os.replace(src.with_suffix(".npy"), src.parent / "removed" / src.with_suffix(".npy").name)
                return self.send({"ok": True})
            if path.startswith("/api/threshold/"):
                key, v = path[15:], round(float(qs["v"]), 3)
                if key not in cfg.people or not 0.1 <= v <= 0.9:
                    raise ValueError("bad threshold")
                config_set_person(cfg.path, key, "threshold", v)
                return self.send({"ok": True})
            if path == "/api/review_later":   # Review: not now / bring back
                j = json.loads(self.body())
                rows = read_review_later(cfg)
                its = [(i["file"], i["person"], f"{float(i['t']):.1f}") for i in j.get("items", [])]
                if j.get("on", True):
                    rows += [dict(file=f, person=pn, seconds=t, added=time.strftime("%Y-%m-%d")) for f, pn, t in its]
                else:
                    fp = {(f, pn) for f, pn, _ in its}
                    rows = [x for x in rows if (x["file"], x["person"]) not in fp] if j.get("all_of_them") else \
                        [x for x in rows if (x["file"], x["person"], x["seconds"]) not in set(its)]
                write_csv(cfg.out / "review_later.csv", ["file", "person", "seconds", "added"],
                          [[x["file"], x["person"], x["seconds"], x.get("added", "")] for x in rows])
                return self.send({"ok": True})
            if path == "/api/later_back":   # off the shelf, back into 'Faces to name'
                bring_back(cfg, json.loads(self.body()).get("ids") or [])
                return self.send({"ok": True})
            m = re.match(r"/api/others/(\w+)/(name|ignore)$", path)
            if m:
                g = m.group(1)
                j = json.loads(self.body() or b"{}")
                if m.group(2) == "ignore":
                    ignore_group(cfg, g, j.get("images") or [])
                    return self.send({"ok": True})
                if not j.get("key") and j.get("name"):   # one box: an existing name adds to that person
                    nm = j["name"].strip().lower()
                    j["key"] = next((k for k, p in cfg.people.items() if p["name"].lower() == nm or k == nm), None)
                imgs = j.get("images") or []
                if not any((cfg.out / "others" / Path(i).name).exists() for i in imgs) and imgs:
                    raise ValueError("Those faces were updated since the page loaded. Here are the new "
                                     "ones; please pick again.")
                key = j.get("key") or config_add_person(cfg.path, j["name"].strip()[:60])
                reload()
                n = name_group(cfg, g, key, imgs)
                pname = cfg.people[key]["name"]
                return self.send({"ok": True, "key": key, "name": pname, "copied": n})
            if path.startswith("/api/run/"):
                name = path[9:]
                if name not in UI_RUNNABLE + ["doctor", "models", "notify", "reel"]:
                    raise ValueError("unknown job")
                j = json.loads(self.body() or b"{}")
                args = [name] + ([j["person"]] if name == "reel" else []) + [str(cfg.path)]
                if name == "reel":
                    if j["person"] not in cfg.people:
                        raise ValueError("unknown person")
                    args.append("--captions")
                for o in j.get("only") or []:
                    inside_video(cfg, o)                      # only paths inside the library
                    args.append(f"--only={o}")
                if j.get("retry_errors") and name in ("scan", "transcribe", "run"):
                    args.append("--retry-errors")
                if j.get("rescan") and name in ("scan", "process") and j.get("only"):
                    args.append("--rescan")
                if j.get("others") and name == "match":
                    args.append("--then-others")
                if j.get("dry_run") and name == "plex":
                    args.append("--dry-run")
                if j.get("whisper") and name == "models":
                    args += ["--whisper", j["whisper"] if j["whisper"] in WHISPER_SIZES else "small.en"]
                start(name, args)
                return self.send({"ok": True})
            if path.startswith("/api/reel/"):   # older page versions
                if path[10:] not in cfg.people:
                    raise ValueError("unknown person")
                start("reel", ["reel", path[10:], str(cfg.path), "--captions"])
                return self.send({"ok": True})
            if path.startswith("/api/stop/"):
                if path[10:] not in job_names():   # a job this page knows, nothing else
                    raise ValueError("unknown job")
                stop(path[10:])
                return self.send({"ok": True})
            if path == "/api/setting":
                j = json.loads(self.body())
                sec, key, val = j.get("section"), j["key"], j["value"]
                # folders and programs are NOT settable from the page: facefind runs them / reads them as
                # whoever it runs as, so a page that can change them could read any file or run any command
                allowed = {None: set(),
                           "scan": {"interval", "workers", "timeout_hours", "retries", "max_width", "det_score"},
                           "match": {"threshold", "min_face", "thumbnails", "ref_agree", "min_score"},
                           "transcribe": {"enabled", "language", "threads", "plex_sidecar"},
                           "plex": {"url", "token", "library", "min_seconds"},
                           "ui": {"play_cache_gb", "windows_path", "mac_path", "public_url"},
                           "notify": {"ntfy", "email_to", "email_from", "smtp_host", "smtp_port",
                                      "smtp_user", "smtp_password"}}
                if key not in allowed.get(sec, ()):
                    raise ValueError("that setting can't be changed here")
                config_set(cfg.path, sec, key, val)
                reload()
                if sec == "transcribe" and key == "enabled" and val in (False, "false", 0):
                    stop("transcribe")   # off means off: free the CPU now (finished transcripts are kept)
                return self.send({"ok": True})
            if path.startswith("/api/about/"):   # aka, relation, died, notes
                key = path[11:]
                if key not in cfg.people:
                    raise ValueError("no such person")
                save_about(cfg, key, json.loads(self.body()))
                return self.send({"ok": True})
            if path.startswith("/api/person/"):
                key, what = path[12:].split("/")
                if key not in cfg.people:
                    raise ValueError("unknown person")
                if what == "rename":
                    config_set_person(cfg.path, key, "name", json.dumps(json.loads(self.body())["name"].strip()[:60]))
                elif what == "remove":
                    config_remove_person(cfg.path, key)   # their photos stay in refs/<key>/
                reload()
                return self.send({"ok": True})
            if path == "/api/date":
                j = json.loads(self.body())
                if not re.fullmatch(r"(19|20)\d\d(-\d\d(-\d\d)?)?", j["date"]):
                    raise ValueError("dates look like 1998, 1998-07 or 1998-07-04")
                f = cfg.out / "dates.csv"
                rows = list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []
                rows = [r for r in rows if r["file"] != j["file"]] + [
                    dict(file=j["file"], date=j["date"], source="you")]
                write_csv(f, ["file", "date", "source"],
                          sorted([r["file"], r["date"], r["source"]] for r in rows))
                return self.send({"ok": True})
            if path == "/api/uncorrect_many":   # take back many answers (a hasty "Yes to all")
                j = json.loads(self.body())
                with CORR_LOCK:
                    drop = {(x["file"], str(x["seconds"]), x["person"]) for x in j["rows"]}
                    f = cfg.out / "corrections.csv"
                    rows = list(csv.DictReader(open(f, encoding="utf-8")))
                    keep = [r for r in rows if (r["file"], r["seconds"], r["person"]) not in drop]
                    if j.get("reject"):   # ✕ on a face they'd confirmed: it's NOT them, so it goes back into play
                        stamp = time.strftime("%Y-%m-%d %H:%M")
                        keep += [dict(r, verdict="no", added=stamp) for r in rows
                                 if (r["file"], r["seconds"], r["person"]) in drop and r["verdict"] == "yes"]
                    write_csv(f, CORR_HEADER, [[r.get(k, "") for k in CORR_HEADER] for r in keep])
                return self.send({"ok": True})
            if path == "/api/uncorrect":
                j = json.loads(self.body())
                with CORR_LOCK:
                    f = cfg.out / "corrections.csv"
                    rows = list(csv.DictReader(open(f, encoding="utf-8")))
                    keep = [r for r in rows if not (r["file"] == j["file"] and r["seconds"] == str(j["seconds"])
                                                     and r["person"] == j["person"])]
                    write_csv(f, CORR_HEADER, [[r.get(k, "") for k in CORR_HEADER] for r in keep])
                return self.send({"ok": True})
            self.send("not found", "text/plain", 404)

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            # the browser gave up waiting (page reloaded, moved on) before we answered: harmless
            if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                return
            log_error(cfg, "ui server", str(client_address))   # anything else: keep it for the report
    if a.host not in ("127.0.0.1", "localhost", "::1") and not read_auth(cfg):
        print("WARNING: the page is reachable from other machines and has no password.\n"
              f"         Set one:  python3 facefind.py password {cfg.path}")
    try:
        k, bad, hint = unreadable_videos(cfg, 50)
        if bad:
            console(f"can't read {len(bad)} of {k} videos checked (e.g. {bad[0]}). {hint}")
    except Exception:
        log_error(cfg, "checking the videos can be read")
    srv = Server((a.host, a.port), H)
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
header{padding:16px 20px 0}h1{margin:0;font-size:22px}h1 small{color:var(--mut);font-weight:400;font-size:14px}#apply{margin-left:8px}#apply .pill{font-size:12px}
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
.jtab tr.on td{background:#8882}.jtab td{padding:5px 6px;border-top:1px solid #8882}
.ptabs a{padding:8px 16px;border-radius:20px;text-decoration:none;color:inherit;border:1px solid #8884;font-weight:600}.ptabs a.on{background:var(--acc);color:#fff;border-color:var(--acc)}.ptabs a.on .mut{color:#fffc}
.tf .pic{position:absolute;left:2px;top:2px;cursor:pointer;color:#fff8;text-shadow:0 0 3px #000;font-size:15px;line-height:1}.tf .pic:hover,.tf .pic.on{color:#fc3}
.thumb{width:100%;border-radius:8px;cursor:pointer;display:block}
a{color:var(--acc)}.pcard{display:flex;gap:14px;align-items:center;cursor:pointer}.pcard:hover{border-color:var(--acc)}
.av{width:64px;height:64px;border-radius:50%;object-fit:cover;background:var(--line);flex:none}.big .av{width:96px;height:96px}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin:8px 0 18px}.pager button{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer}.pager button:disabled{opacity:.4;cursor:default}
.chips span{display:inline-block;border:1px solid var(--line);border-radius:12px;padding:1px 8px;margin:2px;font-size:13px;cursor:pointer}.chips span:hover{background:var(--acc);color:#fff}.chips span.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.bar2{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.rc.cur{outline:3px solid var(--acc)}
.tf{position:relative;display:inline-block}.tf button{position:absolute;top:2px;right:2px;border:0;border-radius:50%;width:22px;height:22px;background:#000a;color:#fff;cursor:pointer;line-height:22px;padding:0}
.tf button:hover{background:var(--warn)}.tf .tk{position:absolute;left:3px;bottom:3px;font-size:10px;font-style:normal;background:#000a;color:#fff;border-radius:4px;padding:0 4px}
.tf.bad img{outline:3px solid var(--warn);opacity:.6}.tf .fimg{width:72px;height:72px;object-fit:cover;border-radius:8px;margin:2px}
img.fimg:not(.ok),div.fimg{background:var(--line);color:var(--mut);font-size:11px;display:inline-flex;align-items:center;justify-content:center;min-width:72px;min-height:72px}
div.fimg.bad{color:var(--warn);border-radius:8px;width:72px;height:72px}.ocard.picked{outline:3px solid var(--acc)}.otick{float:right;font-size:13px;color:var(--mut);cursor:pointer}.rc.rv-yes{border-color:var(--acc);opacity:.75}.rc.rv-no{border-color:var(--warn);opacity:.6}
.lrow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:5px 0;border-bottom:1px solid var(--line)}.lrow .click{cursor:pointer}.small{font-size:12px;width:100%}
.pill{font-size:12px;border-radius:10px;padding:0 7px;border:1px solid var(--line)}.pill.ok{color:var(--acc);border-color:var(--acc)}.pill.bad{color:var(--warn);border-color:var(--warn)}.pill.busy{color:var(--ink)}.pill.no{color:var(--mut)}
.actions{position:sticky;bottom:8px;box-shadow:0 2px 12px #0002}
.form{display:grid;grid-template-columns:minmax(180px,1fr) 2fr;gap:10px 16px;margin-top:10px;align-items:start}.form label{display:flex;flex-direction:column}.saved{color:var(--acc);font-size:13px}
@media (max-width:640px){.form{grid-template-columns:1fr}}
pre:focus{outline:2px solid var(--acc)}pre{background:var(--bg);padding:10px;border-radius:8px;max-height:320px;overflow:auto;white-space:pre-wrap;font-size:12px}
#player{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;padding:16px;z-index:9}
#player div{max-width:960px;width:100%}#player video{width:100%;max-height:80vh;background:#000}
#player p{color:#fff;margin:6px 0}#player>div{max-height:100vh;overflow:auto;background:#181818;padding:12px 14px;border-radius:12px}#player video{max-height:65vh}
.pctl{color:#fff;margin:6px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center}.pctl button{background:#ffffff22;color:#fff;border:1px solid #fff5;border-radius:8px;padding:5px 10px;cursor:pointer}
.pctl button:hover{background:#ffffff44}
.fixp{display:flex;flex-direction:column;gap:4px;width:100%}.prow{display:grid;grid-template-columns:14px minmax(120px,180px) auto auto 1fr;gap:8px;align-items:center;padding:3px 6px;border-radius:8px;min-height:34px}
.prow .dot{width:10px;height:10px;border-radius:50%;background:#ffffff33}.prow.now{background:#ffffff1a}.prow.now .dot{background:#6cc1ae}
.prow select{max-width:180px}#pmsg{min-height:1.4em}
#player .fhere{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0;width:100%}#player .fh{display:flex;flex-direction:column;gap:4px;width:120px;max-width:120px}
.fh img{width:120px;height:120px;object-fit:cover;border-radius:8px;background:#333}.fh input{width:100%;padding:4px 6px}.fh button{background:#ffffff22;color:#fff;border:1px solid #fff5;border-radius:6px}.pctl select{padding:4px 6px}.pctl .chips span{color:#fff;border-color:#fff5}.mut2{color:#bbb}
.tl{display:flex;align-items:flex-end;gap:2px;height:110px;margin-top:10px}.tl div{flex:1;height:100%;display:flex;flex-direction:column;justify-content:flex-end;cursor:pointer;min-width:6px}
.tl i{display:block;background:var(--acc);border-radius:3px 3px 0 0}.tl div:hover i{opacity:.7}.tl span{font-size:11px;color:var(--mut);text-align:center;height:16px;overflow:visible;white-space:nowrap}
.drop{border:2px dashed var(--line);border-radius:12px;padding:18px;text-align:center;margin:10px 0;color:var(--mut)}.drop.over{border-color:var(--acc);color:var(--acc)}
.photos{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:10px}.photos>div{font-size:12px;display:flex;flex-direction:column;gap:3px;min-width:0}
.photos img,.noimg{width:100%;aspect-ratio:1;object-fit:cover;border-radius:8px;background:var(--line)}.noimg{display:flex;align-items:center;justify-content:center;color:var(--mut)}
.photos .bad img{outline:3px solid var(--warn);opacity:.6}.photos span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.photos button{font-size:12px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px;padding:2px 6px;cursor:pointer}
</style></head><body>
<header><h1>facefind <small id="sub"></small> <small id="apply"></small></h1></header>
<nav id="tabs"></nav>
<main>
<section id="home"></section>
<section id="people"></section>
<section id="videos"></section>
<section id="search"><div class="card"><input id="sq" placeholder='what was said: birthday   cake or candles   "happy birthday"   -grandma' style="width:100%">
<div class="bar2" style="margin-top:10px"><span class="mut">Who:</span><span id="spp" class="chips"></span>
<select id="sm"><option value="together">on screen together</option><option value="video">in the same video</option><option value="any">any of them</option></select>
<select id="ss"><option value="name">In file order</option><option value="recent">Recently processed first</option><option value="newest">Newest first</option><option value="oldest">Oldest first</option></select>
<span id="sn" class="mut"></span></div></div><div id="stp"></div><div class="card"><table id="st"></table></div><div id="sbp"></div></section>
<section id="reels"></section>
<section id="library"></section>
<section id="review"></section>
<section id="settings"></section>
</main>
<div id="player" onclick="if(event.target===this)closeP()"><div><video id="pv" controls crossorigin="anonymous"><track id="pk" kind="subtitles" srclang="en" label="What was said" default></video>
<p id="pt"></p><p style="margin:0"><a id="pdet" href="#" onclick="closeP()" style="color:#9cd">details, title & notes for this video ›</a></p>
<div class="pctl"><button onclick="step(-1)" title="key: p">◀ Previous</button><button onclick="step(1)" title="key: n">Next ▶</button>
<button onclick="nobodyHere(this)" title="facefind stops guessing anyone in this video">✗ Nobody we know is in this video</button><span id="papp" class="chips"></span></div>
<div class="pctl" id="pfix"></div><div class="pctl" id="pmsg"></div><div class="pctl"><button onclick="closeP()">Close (Esc)</button></div></div></div>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const secs=t=>{const p=(t||'0:0:0').split(':').map(Number);return p[0]*3600+p[1]*60+p[2]};
const enc=p=>p.split('/').map(encodeURIComponent).join('/');
const T={home:'Home',review:'Review',people:'People',library:'Library',videos:'Videos',search:'Search',reels:'Highlight reels',settings:'Settings'};
let S={},cache={};
// logged out (or the login ran out): go to the login page, then come back here
{const _f=window.fetch;window.fetch=async(...a)=>{const r=await _f(...a);if(r.status===401){const j=await r.clone().json().catch(()=>({}));
 if(j.login)location.href='/login?next='+encodeURIComponent(location.hash)}return r}}
$('#tabs').innerHTML=Object.entries(T).map(([k,v])=>`<button data-t="${k}">${v}</button>`).join('');
$('#tabs').onclick=e=>{if(e.target.dataset.t)show(e.target.dataset.t)};
function show(h,keep){const [t,arg,sub]=h.split('/');if(!T[t])return show('home');
 document.querySelectorAll('section,nav button').forEach(x=>x.classList.toggle('on',x.id===t||x.dataset.t===t));
 if(location.hash.slice(1)!==h)location.hash=h;
 if(t==='people')arg?loadPerson(decodeURIComponent(arg),sub):loadPeople();
 if(t==='videos')arg?loadVideoPage(decodeURIComponent(arg)):loadVideos();if(t==='search')loadSearch();if(t==='library')loadLibrary();if(t==='review')loadReview();if(t==='settings')loadSettings();if(!keep)window.scrollTo(0,0)}
// ---- paging: render(page) draws a page; pager() draws Prev / Page x of y / Next
function pager(el,total,per,page,go){const n=Math.ceil(total/per);if(n<=1){el.innerHTML='';return}
 el.className='pager';el.innerHTML=`<button ${page<=1?'disabled':''}>‹ Prev</button><span class="mut">Page ${page} of ${n}</span><button ${page>=n?'disabled':''}>Next ›</button>`;
 const [p,,x]=el.children;p.onclick=()=>{go(page-1);el.scrollIntoView({block:'nearest'})};x.onclick=()=>{go(page+1)}}
function guessDate(f){const m=f.match(/((?:19|20)\d\d)(?:[-_. ]?(\d\d))?(?:[-_. ]?(\d\d))?/);return m?[m[1],m[2],m[3]].filter(Boolean).join('-'):''}
const dateOf=r=>r.date||guessDate(r.file);
const thumbOf=r=>r.thumbnail?'/out/'+enc('thumbs/'+r.thumbnail.split('thumbs/').pop()):'';
const q1=s=>String(s).replace(/\\/g,'\\\\').replace(/'/g,"\\'");
const post=async(url,body)=>{const r=await fetch(url,{method:'POST',body:body instanceof Blob?body:body===undefined?null:JSON.stringify(body)});
 const j=await r.json().catch(()=>({ok:false,msg:'no answer'}));if(!j.ok&&j.msg)alert(j.msg);return j};
function vcard(r,segs){const th=thumbOf(r),d=dateOf(r);
 return `<div class="card">${th?`<img loading="lazy" class="thumb" src="${th}" onclick="play('${esc(q1(r.file))}',${secs(r.best_at)},'${esc(r.person)} @ ${r.best_at}')">`:''}
 <b>${esc(r.person)}</b> · ${r.seconds_on_screen}s on screen${d?' · '+d:''}<br><span class="mut">${esc(r.file)}</span>
 ${segs?`<div class="chips">${segs.map((g,i)=>`<span title="play from here" ${i>=12?'hidden':''} onclick="play('${esc(q1(r.file))}',${Math.max(0,secs(g.start)-1)},'${esc(r.person)} @ ${g.start}')">▶ ${g.start}</span>`).join('')}${segs.length>12?`<span onclick="this.parentElement.querySelectorAll('[hidden]').forEach(x=>x.hidden=false);this.remove()">+${segs.length-12} more</span>`:''}</div>`:`<br><span class="mut">${r.appearances} appearances · first at ${r.first_seen}</span>`}</div>`}
// people always listed by name (not the order they were added), wherever names appear
const byPerson=(a,b)=>a.name.localeCompare(b.name,undefined,{sensitivity:'base',numeric:true});
// never a blank page: say what we're waiting for, and say plainly when Tigger doesn't answer
function banner(html){let b=$('#banner');if(!b){b=document.createElement('div');b.id='banner';b.className='card';b.style.cssText='border-color:var(--warn);margin:12px 20px';document.querySelector('nav').after(b)}
 b.hidden=!html;b.innerHTML=html||''}
async function getStatus(){const ctl=new AbortController(),tm=setTimeout(()=>ctl.abort(),60000);
 const slow=setTimeout(()=>{if(!S.people)banner('Connecting to Tigger… (the first look through all your video folders can take a minute)')},1500);
 try{const r=await fetch('/api/status',{signal:ctl.signal});if(!r.ok)throw new Error('Tigger answered '+r.status+': '+(await r.text()).slice(0,200));
  const st=await r.json();st.people.sort(byPerson);banner('');return st}
 catch(e){banner(`<b>Tigger isn't answering properly.</b> ${esc(e.name==='AbortError'?'It took over a minute to reply.':e.message)}
   <br><span class="mut">Is facefind still running on Tigger (python3.12 facefind.py ui)? Its window may show an error.</span>
   <button class="go" onclick="location.reload()">Retry</button>`);clog({error:'status: '+e.message});throw e}
 finally{clearTimeout(tm);clearTimeout(slow)}}
// ---- sorting and filtering, the same everywhere; choices are remembered in this browser
const pref=(k,d)=>{try{return localStorage.getItem('ff.'+k)??d}catch(e){return d}};
const setPref=(k,v)=>{try{localStorage.setItem('ff.'+k,v)}catch(e){}};
async function libData(){return cache.lib??=await (await fetch('/api/library')).json()}
const procT=f=>(cache.lib&&cache.lib[f]&&cache.lib[f].m)||0;
const realDate=r=>r.date_from==='file time'?'':(dateOf(r)||'');
const SORTS=[['recent','Recently processed'],['unsure','Least sure first'],['newest','Newest first'],['oldest','Oldest first'],['time','Most screen time'],['name','Name A–Z']];
const sortSel=(id,key,def,skip=[])=>`<select id="${id}" title="Sort order">${SORTS.filter(([k])=>!skip.includes(k)).map(([k,v])=>`<option value="${k}" ${pref(key,def)===k?'selected':''}>${v}</option>`).join('')}</select>`;
const byName=(a,b)=>a.file.localeCompare(b.file,undefined,{numeric:true});
function sortRows(rows,how){const D=realDate;
 const k={recent:(a,b)=>procT(b.file)-procT(a.file)||byName(a,b),
  newest:(a,b)=>(!D(a))-(!D(b))||D(b).localeCompare(D(a))||byName(a,b),     // undated at the end
  oldest:(a,b)=>(!D(a))-(!D(b))||D(a).localeCompare(D(b))||byName(a,b),
  time:(a,b)=>(+b.seconds_on_screen||0)-(+a.seconds_on_screen||0)||byName(a,b),
  unsure:(a,b)=>(+a.best_score||0)-(+b.best_score||0)||byName(a,b),name:byName}[how]||byName;
 return rows.slice().sort(k)}
const WHEN=[['any','Processed any time'],['today','Processed today'],['week','Processed this week'],['month','Processed this month']];
const whenSel=(id,key)=>`<select id="${id}">${WHEN.map(([k,v])=>`<option value="${k}" ${pref(key,'any')===k?'selected':''}>${v}</option>`).join('')}</select>`;
const whenOk=(f,w)=>{if(w==='any')return true;const t=procT(f)*1000;if(!t)return false;const d=new Date();
 if(w==='today')return t>=new Date(d.getFullYear(),d.getMonth(),d.getDate()).getTime();return Date.now()-t<=(w==='week'?7:31)*864e5};
const yearSel=(id,key,rows)=>{const ys=[...new Set(rows.map(r=>realDate(r).slice(0,4)).filter(Boolean))].sort().reverse(),v=pref(key,'');
 return `<select id="${id}"><option value="">All years</option>${ys.map(y=>`<option ${v===y?'selected':''}>${y}</option>`).join('')}<option value="?" ${v==='?'?'selected':''}>No date</option></select>`};
const yearOk=(r,y)=>!y||(y==='?'?!realDate(r):realDate(r).startsWith(y));
const textOk=(r,q)=>{if(!q)return true;const hay=(r.file+' '+(r.title||'')+' '+(r.place||'')+' '+(r.tags||'')+' '+(r.notes||'')).toLowerCase();
 return q.toLowerCase().split(/\s+/).every(w=>hay.includes(w))};   // every word, in the name, folder, title, place, tags or notes   // every word, anywhere in the path
const HJ={open:'',log:''};
function ago(t){if(!t)return '';const s=(Date.now()/1000-t);return s<90?'just now':s<5400?Math.round(s/60)+' min ago':s<129600?Math.round(s/3600)+' h ago':Math.round(s/86400)+' days ago'}
// wire a filter bar: ids -> pref keys; any change redraws from page 1 and is remembered
function wire(map,draw){for(const [id,key] of Object.entries(map)){const el=$('#'+id);if(!el)continue;
 if(el.tagName==='INPUT')el.value=pref(key,'');el[el.tagName==='INPUT'?'oninput':'onchange']=()=>{setPref(key,el.value);draw(1)}}}
// a person's picture: the one you chose, else their first reference face, else their best moment in a video
function avatar(p){const f=p.faces.find(f=>!f.startsWith('NOT_USED')),
 s=!p.picture&&!f&&(cache.summary||[]).filter(r=>r.person===p.name&&r.thumbnail).sort((a,b)=>b.best_score-a.best_score)[0],
 u=p.picture||(f?`/out/refs_check/${p.key}/${encodeURIComponent(f)}`:s?thumbOf(s):'');
 if(!u&&!cache.summary)csv('summary').then(()=>document.querySelectorAll('div.av[data-k]').forEach(d=>{const q=S.people.find(x=>x.key===d.dataset.k);if(q)d.outerHTML=avatar(q)})).catch(()=>{});
 return u?`<img class="av" src="${esc(u)}" style="object-fit:cover">`:`<div class="av" data-k="${p.key}"></div>`}
async function setPic(key,u,btn){if((await post(`/api/picture/${key}?u=${encodeURIComponent(u)}`,{})).ok){S=await getStatus();
 for(const a of document.querySelectorAll('.pcard .av'))if(a.tagName==='IMG'&&a.closest('.big'))a.src=u;
 document.querySelectorAll('.tf .pic').forEach(b=>b.classList.remove('on'));btn&&btn.classList.add('on')}}
const fmt=t=>{t=Math.round(t);const h=Math.floor(t/3600),m=Math.floor(t%3600/60);return h?`${h}h ${m}m`:m?`${m}m ${t%60}s`:`${t}s`};
const rematch=msg=>`<span class="mut">${msg}</span> <button class="go" onclick="run('match');this.disabled=true;this.textContent='Re-matching… (see Home)'">Re-match now</button>`;

// ---------------------------------------------------------------- People: everyone
async function loadPeople(){cache.others=cache.summary=undefined;const [sum,oth]=await Promise.all([csv('summary'),csv('others')]);
 const st={};for(const r of sum){const x=st[r.person]??={v:0,t:0};x.v++;x.t+= +r.seconds_on_screen}
 const last=n=>{const w=n.trim().split(/\s+/);return (w.length>1?w[w.length-1]+' ':'')+n};
 const how=pref('pp.sort','first'),order={first:byPerson,last:(a,b)=>last(a.name).localeCompare(last(b.name),undefined,{sensitivity:'base'}),
  time:(a,b)=>((st[b.name]||{}).t||0)-((st[a.name]||{}).t||0)||byPerson(a,b),videos:(a,b)=>((st[b.name]||{}).v||0)-((st[a.name]||{}).v||0)||byPerson(a,b)}[how]||byPerson;
 let h=`<div class="card bar2"><b>People</b><select id="pps2">${[['first','A–Z by first name'],['last','A–Z by last name'],['time','Most screen time'],['videos','In the most videos']].map(([k,v])=>`<option value="${k}" ${how===k?'selected':''}>${v}</option>`).join('')}</select>
  <span class="mut">${S.people.length} people</span></div>`;
 h+='<div class="grid">'+S.people.slice().sort(order).map(p=>{const mine=sum.filter(r=>r.person===p.name),t=mine.reduce((a,r)=>a+ +r.seconds_on_screen,0);
  return `<div class="card pcard" onclick="show('people/${p.key}')">${avatar(p)}<div><b style="font-size:17px">${esc(p.name)}</b>${p.about&&p.about.relation?` <span class="mut">· ${esc(p.about.relation)}</span>`:''}<br>
  <span class="mut">${mine.length} videos · ${fmt(t)} on screen</span></div></div>`}).join('')+
  `<div class="card"><b>Add a person</b><div class="bar2" style="margin-top:8px"><input id="np" placeholder="Name, e.g. Tom" onkeydown="if(event.key==='Enter')addPerson()"><button class="go" onclick="addPerson()">Add</button></div></div></div>`;
 h+=`<h2 style="margin:22px 0 6px">Faces to name</h2><p class="mut" style="margin-top:0">Faces that don't match anyone yet, newest videos first (pick one video
  from the menu if you like). Look-alikes sit next to each other. Type a name on a card, or tick several (or “select similar”) and name them all at once.
  An existing name adds the faces to that person; a new one creates them.
  (Adding a face to someone you already have is how you find Dad in footage older than his photos.)</p><div id="otherz"></div>`;
 $('#people').innerHTML=h;$('#pps2').onchange=e=>{setPref('pp.sort',e.target.value);loadPeople()};drawOthers(oth)}
async function drawOthers(oth){const lib=await libData(),box=$('#otherz');
 if(!oth.length){box.innerHTML=`<div class="card">No unnamed faces right now. Process a video in <a href="#library">Library</a> and its faces show up here.
  <button class="go" style="background:var(--mut)" onclick="run('others')">Look across all processed videos</button></div>
  <details class="card" id="olater" ontoggle="loadLater()" style="margin-top:14px"><summary class="mut">Set aside for later</summary><div id="lbar" style="margin:8px 0"></div><div class="grid lgrid"></div></details>`;loadLater();return}
 const SIM=await (await fetch('/api/others_similar')).json();OTH.sim=SIM.sim;OTH.sel=new Set();
 const per={};for(const g of oth)for(const f of g.files.split(';').filter(Boolean))(per[f]??=[]).push(g);
 const vids=Object.keys(per).sort((a,b)=>procT(b)-procT(a)||a.localeCompare(b));
 const latest=g=>Math.max(0,...g.files.split(';').filter(Boolean).map(procT));
 let cur=pref('o.video','*');if(cur!=='*'&&!per[cur])cur='*';
 box.innerHTML=`<div class="card bar2"><select id="ov"><option value="*" ${cur==='*'?'selected':''}>All videos (${oth.length} faces, newest first)</option>
  ${vids.map(f=>`<option value="${esc(f)}" ${f===cur?'selected':''}>${esc(f)} — ${per[f].length} to name · processed ${ago(procT(f))}</option>`).join('')}</select>
  <span class="mut">Look-alikes sit together. Tick several (or “select similar”) to name them all at once.</span></div>
  <datalist id="pnames">${S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}</datalist><div class="grid" id="ogrid"></div>
  <details class="card" id="olater" ontoggle="loadLater()" style="margin-top:14px"><summary class="mut">Set aside for later</summary><div id="lbar" style="margin:8px 0"></div><div class="grid lgrid"></div></details>
  <div class="card actions" id="obar" hidden></div>`;
 const draw=()=>{const v=$('#ov').value,base=v==='*'?oth:per[v];
  // families of look-alikes stay together; the family with the newest video first
  const famT={};for(const g of base){const k=SIM.fam[g.group]??g.group;famT[k]=Math.max(famT[k]||0,latest(g))}
  const list=base.slice().sort((a,b)=>{const fa=SIM.fam[a.group]??a.group,fb=SIM.fam[b.group]??b.group;
   return famT[fb]-famT[fa]||String(fa).localeCompare(String(fb))||b.faces-a.faces});
  const shown=new Set(list.map(g=>g.group));
  $('#ogrid').innerHTML=list.map(g=>{const ims=g.images.split(';').filter(Boolean),ex=g.examples.split(';'),sims=(SIM.sim[g.group]||[]).filter(x=>shown.has(x));
   return `<div class="card ocard" id="og${g.group}" data-g="${g.group}"><label class="otick"><input type="checkbox" onchange="oTick('${g.group}',this.checked)"> pick</label>
    <div class="faces">${ims.map((im,i)=>{const [f,t]=(ex[i]||'').split(/@(?=[\d.]+$)/);
    return `<img loading="lazy" src="/out/others/${encodeURIComponent(im)}" title="play this moment" style="cursor:pointer" onclick="play('${esc(q1(f))}',${(+t||0)},'${esc(f)}')">`}).join('')}</div>
    <span class="mut">seen ${g.faces} times${+g.videos>1?` in ${g.videos} videos`:''}</span>
    ${sims.length?` · <a href="javascript:void 0" onclick="oSimilar('${g.group}')">select ${sims.length} similar</a>`:''}
    <div class="bar2" style="margin-top:8px"><input list="pnames" placeholder="Who is this?" style="flex:1;min-width:140px" onkeydown="if(event.key==='Enter')nameGroup('${g.group}')">
    <button class="go" onclick="nameGroup('${g.group}')">Save</button><button class="go" style="background:var(--mut)" title="Not now: off this list, nothing deleted. Find it under 'Set aside for later'." onclick="ignoreGroup('${g.group}')">Later</button></div></div>`}).join('');
  OTH.sel.clear();oBar()};
 $('#ov').onchange=()=>{setPref('o.video',$('#ov').value);draw()};draw();loadLater()}
let OTH={sel:new Set(),sim:{}};
function oTick(g,on){on?OTH.sel.add(g):OTH.sel.delete(g);const c=$('#og'+g);if(c)c.classList.toggle('picked',on);oBar()}
function oSimilar(g){for(const x of [g,...(OTH.sim[g]||[])]){const c=$('#og'+x);if(!c)continue;const cb=c.querySelector('.otick input');if(cb&&!cb.checked){cb.checked=true;oTick(x,true)}}}
function oBar(){const n=OTH.sel.size,bar=$('#obar');if(!bar)return;bar.hidden=!n;if(!n)return;
 if(!bar.querySelector('input'))bar.innerHTML=`<div class="bar2"><b id="obn"></b><input id="obname" list="pnames" placeholder="Who are they all?" style="flex:1;min-width:160px" onkeydown="if(event.key==='Enter')oNameAll()">
  <button class="go" onclick="oNameAll()">Save to all</button><button class="go" style="background:var(--mut)" onclick="oIgnoreAll()">Later for all</button>
  <button class="go" style="background:var(--mut)" onclick="for(const g of [...OTH.sel]){const c=$('#og'+g);if(c)c.querySelector('.otick input').checked=false;oTick(g,false)}">Clear</button></div>`;
 $('#obn').textContent=`${n} picked`}
async function oNameAll(){const name=$('#obname').value.trim();if(!name)return $('#obname').focus();
 for(const g of [...OTH.sel]){const c=$('#og'+g);if(!c)continue;c.querySelector('.bar2 input').value=name;await nameGroup(g);OTH.sel.delete(g)}
 $('#obname').value='';oBar()}
async function oIgnoreAll(){for(const g of [...OTH.sel]){await ignoreGroup(g);OTH.sel.delete(g)}oBar()}
async function addPerson(){const n=$('#np').value.trim();if(!n)return;const j=await post('/api/person',{name:n});if(j.ok){cache={};await refresh();show('people/'+j.key)}}
async function nameGroup(g){const c=$('#og'+g),inp=c.querySelector('.bar2 input'),name=inp?inp.value.trim():'';
 if(!name)return inp&&inp.focus();OTH.sel.delete(g);
 const images=[...c.querySelectorAll('.faces img')].map(i=>decodeURIComponent(i.src.split('/').pop()));
 const j=await post(`/api/others/${g}/name`,{name,images});
 if(!j.ok){cache={};return loadPeople()}
 // keep the card where it is (nothing reshuffles); just mark it done
 c.innerHTML=`<div class="faces">${c.querySelector('.faces').innerHTML}</div><b>✓ Added to ${esc(j.name||name)}</b> <span class="mut">(${j.copied} faces)</span>`;c.style.opacity=.7;
 S=await getStatus();$('#pnames').innerHTML=S.people.map(p=>`<option value="${esc(p.name)}">`).join('');
 rematchSoon()}
async function ignoreGroup(g){const c=$('#og'+g),images=[...c.querySelectorAll('.faces img')].map(i=>decodeURIComponent(i.src.split('/').pop()));
 if((await post(`/api/others/${g}/ignore`,{images})).ok){c.innerHTML='<span class="mut">Set aside for later. (Bring it back from “Set aside for later” at the bottom.)</span>';c.style.opacity=.5;loadLater()}}
// the shelf: faces you don't want to deal with now; nothing is lost, bring any back later
async function loadLater(){const el=$('#olater');if(!el)return;const rows=await (await fetch('/api/later')).json();LATER.rows=rows;
 el.querySelector('summary').innerHTML=`<b>Set aside for later</b> <span class="mut">(${rows.length}) — faces you didn't want to deal with yet. Nothing is deleted; bring any back to name them.</span>`;
 if(!el.open)return;
 el.querySelector('.lgrid').innerHTML=rows.length?rows.map(r=>`<div class="card ocard" data-l="${esc(r.id)}"><label class="otick"><input type="checkbox" onchange="this.closest('.card').classList.toggle('picked',this.checked);lBar()"> pick</label>
  <div class="faces">${r.images.split(';').filter(Boolean).slice(0,6).map(im=>`<img loading="lazy" src="/out/others/later/${encodeURIComponent(im)}">`).join('')}</div>
  <span class="mut">seen ${r.faces} times${+r.videos>1?` in ${r.videos} videos`:''} · set aside ${esc(r.set_aside)}</span>
  <div class="bar2" style="margin-top:6px"><button class="go" onclick="laterBack(['${esc(r.id)}'])">Bring back</button></div></div>`).join(''):'<p class="mut">Nothing set aside.</p>'}
function lBar(){const n=document.querySelectorAll('#olater .picked').length;$('#lbar').innerHTML=n?`<button class="go" onclick="laterBack([...document.querySelectorAll('#olater .picked')].map(c=>c.dataset.l))">Bring back ${n} picked</button>`:''}
async function laterBack(ids){if(!(await post('/api/later_back',{ids})).ok)return;
 for(const id of ids){const c=document.querySelector(`#olater [data-l="${id}"]`);if(c){c.innerHTML='<span class="mut">Coming back to “Faces to name” in a minute…</span>';c.style.opacity=.5}}
 run('others');lBar()}
const LATER={rows:[]};

// ---------------------------------------------------------------- People: one person
async function loadPerson(key,sub){const p=S.people.find(x=>x.key===key);if(!p)return show('people');await libData();PC.length=0;
 const [sum,seg,sc,cor]=await Promise.all([csv('summary'),csv('segments'),csv('scores'),csv('corrections')]);
 const mine=sum.filter(r=>r.person===p.name),t=mine.reduce((a,r)=>a+ +r.seconds_on_screen,0);
 const used=p.photos.filter(x=>x.used).length,aside=p.photos.filter(x=>!x.used&&x.crop).length;
 const myc=cor.filter(c=>c.person===p.key||c.person===p.name);
 const years={};let undated=0;for(const r of mine){const y=r.date_from==='file time'?'':(dateOf(r)||'').slice(0,4);if(y)years[y]=(years[y]||0)+ +r.seconds_on_screen;else undated++}
 const ys=Object.keys(years).map(Number),y0=Math.min(...ys),y1=Math.max(...ys),ymax=Math.max(1,...Object.values(years));
 let yr='';
 $('#people').innerHTML=`<p><a href="#people">‹ Everyone</a></p>
 <div class="card pcard big" style="cursor:default">${avatar(p)}<div><b style="font-size:22px">${esc(p.name)}</b><br>
 <span class="mut">${mine.length} videos · ${fmt(t)} on screen · ${seg.filter(g=>g.person===p.name).length} appearances${ys.length?` · ${y0}–${y1}`:''}</span><br>
 <button class="go" onclick="run('reel',{person:'${p.key}'}).then(()=>alert('Making the reel — it will appear under Highlight reels.'))">Make highlight reel</button>
 <label class="mut" title="facefind won't guess them in videos filmed before this year">Born <input id="pborn" value="${p.born||''}" placeholder="year" style="width:70px;padding:4px 6px"></label>
 <button class="go" style="background:var(--mut)" onclick="renameP('${p.key}')">Rename</button>
 <button class="go" style="background:var(--mut)" onclick="removeP('${p.key}')">Remove</button></div></div>

 <div class="bar2 ptabs" style="margin:4px 0 12px"><a href="#people/${p.key}" class="${sub==='check'?'':'on'}">${esc(p.name)}</a>
  <a href="#people/${p.key}/check" class="${sub==='check'?'on':''}">Is this ${esc(p.name)}? <span class="mut">${mine.length} video${mine.length==1?'':'s'} guessed</span></a></div>
 <div id="pv-me" ${sub==='check'?'hidden':''}> <div class="card" id="about"><div class="bar2" style="justify-content:space-between"><b style="font-size:17px">About ${esc(p.name)}</b><span class="mut" id="absaved"></span></div>
  <div class="grid" style="grid-template-columns:repeat(auto-fill,minmax(180px,1fr));margin:8px 0">
   <label class="mut">Also called<input data-a="aka" value="${esc(p.about.aka||'')}" placeholder="Grandpa Joe, J.R."></label>
   <label class="mut">Who they are<input data-a="relation" value="${esc(p.about.relation||'')}" placeholder="Rory's father"></label>
   <label class="mut">Died<input data-a="died" value="${esc(p.about.died||'')}" placeholder="year"></label></div>
  <label class="mut">Notes<textarea data-a="notes" rows="3" style="width:100%" placeholder="Anything worth remembering">${esc(p.about.notes||'')}</textarea></label></div>
 <div class="card" id="pvids"></div>
 <div class="card" id="refc"><div class="bar2" style="justify-content:space-between"><b style="font-size:17px">How facefind recognizes ${esc(p.name)}</b>
   <label class="go" style="cursor:pointer;display:inline-block">+ Add photos<input type="file" multiple accept="image/*" hidden id="upf"></label></div>
  <p class="mut" id="refsum" style="margin:4px 0 8px"></p>
  <div class="drop" id="drop" style="padding:10px">Or drop photos of ${esc(p.name)} here. Best: clear faces from different ages and angles. Group photos are fine; it picks out ${esc(p.name)}.</div><div id="upm"></div>
  <div id="teach"><p class="mut">Loading…</p></div>
  <p class="mut" style="margin-top:10px">Everything here teaches facefind what ${esc(p.name)} looks like, and grows as you name and confirm faces.
   If one isn't ${esc(p.name)}, click its ✕: it stops counting, and faces from your videos go back to be named.</p></div>
 </div>
 <div id="pv-check" ${sub==='check'?'':'hidden'}>
 <p class="mut" style="margin:0 0 10px">Guesses only. Nothing here counts as ${esc(p.name)} until you say ✓; what you've confirmed is on the <a href="#people/${p.key}">${esc(p.name)}</a> page.</p>
 ${ys.length>1?`<div class="card"><b>By year</b> <span class="mut">(screen time; click a year to see just those videos)</span><div class="tl">${Array.from({length:y1-y0+1},(_,i)=>y0+i).map(y=>
   `<div data-y="${y}" title="${y}: ${fmt(years[y]||0)}"><i style="height:${years[y]?Math.max(4,100*years[y]/ymax):0}%"></i><span>${(y1-y0>12&&y%5)?'':y}</span></div>`).join('')}</div>
   ${undated?`<p class="mut">${undated} more video${undated>1?'s have':' has'} no date in the file name or the video itself, so ${undated>1?'they\'re':'it\'s'} not shown here. Add dates in dates.csv (set source to “you”).</p>`:''}</div>`:''}
 <details class="card"><summary><b>How strict?</b> <span class="mut">(match threshold ${p.threshold})</span></summary>
  <p class="mut">Slide left to find more of ${esc(p.name)} (and more mistakes); right for fewer mistakes (and more misses). Check the videos it lists, then save.</p>
  <div class="bar2"><input type="range" id="th" min="0.2" max="0.7" step="0.01" value="${p.threshold}" style="flex:1"><b id="thv"></b><button class="go" id="ths">Save &amp; re-match</button></div><div id="thx"></div></details>
 <div class="card"><b>Videos facefind thinks ${esc(p.name)} is in</b>
  <p class="mut" style="margin:4px 0 10px">These are guesses, made by comparing every face in your videos with ${esc(p.name)}'s reference photos and
   confirmed faces (above). Each card shows the face it picked. <b>✓</b> if it's right (that also teaches it), <b>✗</b> if not — it then looks for
   whoever that really is. With few references, expect mistakes in crowds; “Least sure first” puts the doubtful ones on top.</p>
  <div class="bar2">${sortSel('pps','p.sort','recent')}<input id="ppq" placeholder="search names and folders"><span id="ppy"></span><span id="ppn" class="mut"></span></div></div>
 <div id="ppt"></div><div class="grid" id="ppg"></div><div id="ppb"></div></div>`;
 loadTeach(p);pVideos(p,mine,myc);
 for(const el of document.querySelectorAll('#about [data-a]'))el.onchange=async()=>{const k=el.dataset.a;
  if((await post('/api/about/'+p.key,{[k]:el.value})).ok){p.about[k]=el.value;$('#absaved').textContent='Saved ✓'}else $('#absaved').textContent='Not saved — try again'};
 $('#pborn').onchange=async e=>{const y=e.target.value.trim();if((await post(`/api/born/${p.key}?y=${encodeURIComponent(y)}`)).ok){e.target.style.outline='2px solid var(--acc)';rematchSoon()}};
 const segsBy={};for(const g of seg)if(g.person===p.name)(segsBy[g.file]??=[]).push(g);
 const draw=page=>{const q=$('#ppq').value.toLowerCase(),per=24,
   f=sortRows(mine.filter(r=>textOk(r,q)&&(!yr||realDate(r).startsWith(yr))),$('#pps').value);
  $('#ppn').textContent=`${f.length} videos`+(mine.length?'':' — run Match faces first');
  $('#ppy').innerHTML=yr?`<span class="chips"><span class="on" onclick="this.dispatchEvent(new CustomEvent('clr',{bubbles:true}))">${yr} ✕</span></span>`:'';
  $('#ppg').innerHTML=f.slice((page-1)*per,page*per).map(r=>personCard(r,segsBy[r.file]||[],p)).join('');faceProgress('#ppg');
  for(const el of [$('#ppt'),$('#ppb')])pager(el,f.length,per,page,draw)};
 await libData();wire({pps:'p.sort',ppq:'p.q'},draw);draw(1);
 $('#ppy').addEventListener('clr',()=>{yr='';draw(1)});
 document.querySelectorAll('.tl div').forEach(d=>d.onclick=()=>{yr=d.dataset.y;draw(1);$('#ppn').scrollIntoView({block:'center'})});
 // upload
 const up=async files=>{let n=0;$('#upm').textContent='Adding…';for(const f of files){if((await post(`/api/upload/${p.key}?name=${encodeURIComponent(f.name)}`,f)).ok)n++}
  $('#upm').innerHTML=`<p class="mut">Added ${n} photo${n==1?'':'s'}. ${n==1?'It shows':'They show'} up above in a few seconds, once facefind has looked at ${n==1?'it':'them'}.</p>`;rematchSoon()};
 $('#upf').onchange=e=>up([...e.target.files]);
 const dz=$('#drop');dz.ondragover=e=>{e.preventDefault();dz.classList.add('over')};dz.ondragleave=()=>dz.classList.remove('over');
 dz.ondrop=e=>{e.preventDefault();dz.classList.remove('over');up([...e.dataTransfer.files].filter(f=>f.type.startsWith('image/')))};
 // threshold preview from scores.csv (each video's best score for this person, even below the line)
 const mys=sc.filter(r=>r.person===p.name),now=p.threshold;
 const th=()=>{const v=+$('#th').value;$('#thv').textContent=v.toFixed(2);
  const n=mys.filter(r=>+r.best_score>=v).length,nn=mys.filter(r=>+r.best_score>=now).length;
  const ch=mys.filter(r=>v<now?(+r.best_score>=v&&+r.best_score<now):(+r.best_score>=now&&+r.best_score<v)).sort((a,b)=>b.best_score-a.best_score);
  $('#thx').innerHTML=`<p><b>${n} videos</b> at ${v.toFixed(2)} <span class="mut">(${nn} now)</span>${ch.length?(v<now?' — these would be <b>added</b>; are they really '+esc(p.name)+'?':' — these would be <b>dropped</b>:'):''}</p>
   <table>${ch.slice(0,15).map(r=>`<tr class="click" onclick="play('${esc(q1(r.file))}',${secs(r.best_at)},'${esc(p.name)}? @ ${r.best_at}','${p.key}')"><td>▶ ${esc(r.file)}</td><td>${r.best_at}</td><td class="mut">score ${r.best_score}</td></tr>`).join('')}</table>
   ${ch.length>15?`<p class="mut">…and ${ch.length-15} more</p>`:''}${mys.length?'':'<p class="mut">Run Match faces once to see this.</p>'}`};
 $('#th').oninput=th;th();
 $('#ths').onclick=async()=>{if((await post(`/api/threshold/${p.key}?v=${$('#th').value}`)).ok){run('match');$('#ths').disabled=true;$('#ths').textContent='Saved. Re-matching… (see Home)'}};
}
function picBtn(p,u){return `<b class="pic ${p.picture===u?'on':''}" title="use as ${esc(p.name)}'s picture" onclick="event.stopPropagation();setPic('${p.key}','${esc(u)}',this)">★</b>`}
// every video they're in, as a simple list: date, name, time on screen; ✓ where you've confirmed them
function pVideos(p,mine,myc,all){const yes=new Set(myc.filter(c=>c.verdict==='yes').map(c=>c.file)),
  rows=mine.slice().sort((a,b)=>(realDate(b)||'0').localeCompare(realDate(a)||'0')||a.file.localeCompare(b.file)),
  shown=all?rows:rows.slice(0,40);
 $('#pvids').innerHTML=`<div class="bar2" style="justify-content:space-between"><b style="font-size:17px">Videos with ${esc(p.name)} <span class="mut">(${rows.length})</span></b>
   <span class="mut">✓ = you've confirmed ${esc(p.name)} in it; the rest are facefind's guesses (check them under “Is this ${esc(p.name)}?”)</span></div>
  ${rows.length?`<table style="width:100%;margin-top:6px" class="jtab">${shown.map(r=>{const d=realDate(r);return `<tr>
   <td class="mut" style="white-space:nowrap">${esc(d||'no date')}</td>
   <td><a href="#videos/${encodeURIComponent(r.file)}">${esc(r.file)}</a></td>
   <td class="mut" style="white-space:nowrap">${fmt(+r.seconds_on_screen)}</td>
   <td>${yes.has(r.file)?'<b title="confirmed">✓</b>':'<span class="mut" title="a guess">?</span>'}</td>
   <td style="text-align:right"><button class="go" style="padding:2px 10px" onclick="play('${esc(q1(r.file))}',${secs(r.best_at||'0:00:00')},'${esc(q1(r.file))}')">▶</button></td></tr>`}).join('')}</table>
   ${rows.length>shown.length?`<button class="go" style="background:var(--mut);margin-top:6px" onclick="pVideos(PV.p,PV.mine,PV.myc,true)">Show all ${rows.length}</button>`:''}`
  :'<p class="mut">None yet. Add photos of them below, or name them in “Faces to name”.</p>'}`;PV={p,mine,myc}}
let PV={};
async function loadTeach(p){const box=$('#teach');box.dataset.done=1;
 const items=await (await fetch('/api/teach/'+p.key)).json();
 const yes=items.filter(x=>x.verdict==='yes'),not=items.filter(x=>x.verdict!=='yes');
 const kind=x=>/^from_video_/.test(x.photo)?'named from a video':/^from_player_/.test(x.photo)?'named in the player':'photo';
 const photos=p.photos,unused=photos.filter(x=>x.crop&&!x.used).length+yes.filter(x=>x.unused).length;
 $('#refsum').innerHTML=`${photos.length+yes.length} faces of ${esc(p.name)}`+
  (unused?` · <span class="warn">${unused} not used because they don't look like the rest (outlined) — usually someone else; remove them</span>`:'')+
  (photos.length+yes.length<10?` · <b>more would help</b>`:'');
 TEACH={p,items};
 // confirmed faces: one row per video, in time order; the same face confirmed twice shows once
 const batches={},seen=new Set();for(const x of yes){const k=x.file+'|'+Math.round(+x.t||0)+'|'+(x.box||'');if(seen.has(k))continue;seen.add(k);(batches[x.file]??=[]).push(x)}
 for(const xs of Object.values(batches))xs.sort((a,b)=>(+a.t||0)-(+b.t||0));
 box.innerHTML=`<div class="faces">${photos.map((x,i)=>`<span class="tf ${x.used||!x.crop?'':'bad'}" id="tp${i}" title="${esc(kind(x))}: ${esc(x.photo)}${x.crop&&!x.used?' — not used: doesn\'t look like the rest':''}">
   ${x.crop?`<img class="fimg ok" src="/out/refs_check/${p.key}/${encodeURIComponent(x.crop)}">`:'<div class="fimg">not checked yet</div>'}
   ${x.crop&&x.used?picBtn(p,`/out/refs_check/${p.key}/${encodeURIComponent(x.crop)}`):''}<button title="not ${esc(p.name)}" onclick="setAside('${p.key}','${esc(q1(x.photo))}',this.parentElement)">✕</button></span>`).join('')}</div>`+
  `<div class="faces" style="margin-top:0">${Object.keys(batches).sort((a,b)=>a.localeCompare(b,undefined,{numeric:true})).flatMap(f=>batches[f]).map(x=>{const i=items.indexOf(x);
   return `<span class="tf ${x.unused?'bad':''}" id="tf${i}" title="${esc(x.file)} @ ${x.time} — click to watch${x.unused?' — not used: doesn\'t look like the rest, probably tagged by mistake':''}">
   <span class="click" onclick="play('${esc(q1(x.file))}',${+x.t||+x.seconds||0},'${esc(q1(x.file))} @ ${x.time}')">${x.box?faceImg({file:x.file,start:x.time,peak_at:x.t,box:x.box,frame_wh:x.wh},p.name):`<div class="fimg bad">no picture</div>`}</span>
   ${x.box?picBtn(p,`/api/crop?file=${encodeURIComponent(x.file)}&t=${x.t}&box=${encodeURIComponent(x.box)}&wh=${encodeURIComponent(x.wh)}`):''}<button title="not ${esc(p.name)}" onclick="unteach([${i}])">✕</button></span>`}).join('')}</div>`+
  (not.length?`<details style="margin-top:12px"><summary class="mut">${not.length} time${not.length>1?'s':''} you said a face was not ${esc(p.name)} (or not a face)</summary>
   <table>${not.map(x=>{const i=items.indexOf(x);return `<tr id="tn${i}"><td>${x.verdict==='noface'?'not a face':'✗'}</td><td class="click" onclick="play('${esc(q1(x.file))}',${x.seconds},'${esc(x.file)} @ ${x.time}')">▶ ${esc(x.file)} @ ${x.time}</td><td class="mut">${esc(x.added)}</td>
   <td><button class="go" style="background:var(--mut)" onclick="unteach([${i}])">Undo</button></td></tr>`}).join('')}</table></details>`:'');
 faceProgress('#teach')}
let TEACH={};
// ✕ on a face they confirmed = "not them": it stops counting and goes back to be named / re-guessed.
// (Undo on a "not them" answer just takes that answer back.)
async function unteach(idx,block){const its=idx.map(i=>TEACH.items[i]),rows=its.map(x=>({file:x.file,seconds:x.seconds,person:x.person}));
 const reject=its.every(x=>x.verdict==='yes');
 if(idx.length>1&&!confirm(`None of these ${idx.length} are ${TEACH.p.name}? They go back to be named.`))return;
 const r=await post('/api/uncorrect_many',{rows,reject});if(!r.ok)return;
 for(const i of idx){const e=$('#tf'+i)||$('#tn'+i);if(e)e.remove()}
 if(block&&!block.querySelector('.tf'))block.remove();
 cache.corrections=undefined;rematchSoon()}
// a video on someone's page: the face it picked, how sure, and ✓ / ✗ for the whole video
function personCard(r,segs,p){const best=segs.slice().sort((a,b)=>b.peak_score-a.peak_score)[0],sc=+r.best_score||0,f=esc(q1(r.file)),parts=r.file.split('/'),nm=parts.pop(),d=realDate(r);
 const sure=sc>=.5?'sure':sc>=.42?'fairly sure':'not sure';
 return `<div class="card" id="pc_${btoa(unescape(encodeURIComponent(r.file))).replace(/[^a-z0-9]/gi,'')}">
  ${best&&best.box?`<div style="display:flex;gap:8px">${faceImg({file:r.file,start:best.start,peak_at:best.peak_at,box:best.box,frame_wh:best.frame_wh},p.name).replace('class="fimg"','class="fimg" style="width:96px;height:96px;object-fit:cover;border-radius:8px"')}
   <div style="min-width:0"><b>${esc(p.name)}?</b> <span class="${sc<.42?'warn':'mut'}">${sure} (${sc.toFixed(2)})</span><br><span class="mut">${r.seconds_on_screen}s on screen${d?' · '+d:''}</span></div></div>`:
   `<img loading="lazy" class="thumb" src="${thumbOf(r)}" onclick="play('${f}',${secs(r.best_at)},'${esc(p.name)} @ ${r.best_at}')">`}
  <div style="margin:6px 0" title="${esc(r.file)}"><b>${esc(nm)}</b><br><span class="mut">${esc(parts.join('/'))||'&nbsp;'}</span></div>
  <div class="chips">${segs.map((g,i)=>`<span title="play from here" ${i>=8?'hidden':''} onclick="play('${f}',${Math.max(0,secs(g.start)-1)},'${esc(p.name)} @ ${g.start}')">▶ ${g.start}</span>`).join('')}${segs.length>8?`<span onclick="this.parentElement.querySelectorAll('[hidden]').forEach(x=>x.hidden=false);this.remove()">+${segs.length-8} more</span>`:''}</div>
  <div class="bar2 pcb" style="margin-top:8px"><button class="go" onclick="pvAnswer(this,${pcKeep(r,segs)},'${p.key}','yes')">✓ Yes, ${esc(p.name)}</button>
   <button class="go" style="background:var(--warn)" onclick="pvAnswer(this,${pcKeep(r,segs)},'${p.key}','no')">✗ Not ${esc(p.name)}</button></div></div>`}
// each card keeps the appearances it was drawn with, so its buttons work even after a re-match
// has changed the results underneath it
const PC=[];const pcKeep=(r,segs)=>{const k=PC.findIndex(x=>x.r===r);if(k>=0)return k;PC.push({r,segs});return PC.length-1};
async function pvAnswer(btn,idx,key,v){const {r,segs}=PC[idx],p=S.people.find(x=>x.key===key),bar=btn.closest('.pcb');
 let items=segs.map(g=>({file:r.file,t:+g.peak_at||secs(g.start),person:key,verdict:v,box:g.box||''}));
 if(!items.length)items=[{file:r.file,t:secs(r.best_at),person:key,verdict:v,box:''}];   // at least its best moment
 const was=bar.innerHTML;bar.innerHTML='<span class="mut">saving…</span>';
 const res=await post('/api/correct_many',{items}).catch(e=>({ok:false,msg:String(e)}));
 if(!res.ok){bar.innerHTML=was+`<span class="warn small">Couldn't save that (${esc(res.msg||'no answer from Tigger')}). Try again.</span>`;return}
 const c=btn.closest('.card')||bar.closest('.card');c.querySelector('.pcb').innerHTML=v==='yes'?`<b>✓ Confirmed (${items.length} appearance${items.length>1?'s':''})</b>`:`<b>✗ Not ${esc(p.name)} — it'll look for who it really is</b>`;
 c.style.opacity=v==='yes'?.75:.5;cache.corrections=undefined;rematchSoon()}
// reels: which source video is playing, open it, or say it isn't them
async function wireReels(){const seg=await csv('segments').catch(()=>[]);
 for(const card of document.querySelectorAll('#reels .reel')){const key=card.dataset.key,p=S.people.find(x=>x.key===key);
 const r=await (await fetch('/api/reel/'+key)).json();if(!p)continue;
 card.querySelector('.rstale').textContent=r.stale?'· out of date: it will be rebuilt after the next update':'';
 const mine=seg.filter(g=>g.person===p.name);
 const clips=r.clips.map(c=>{const x={...c,at:+c.reel_s||secs(c.reel_at),len:+c.length_s,from:secs(c.from)};
  // the face facefind thinks is them in this clip
  x.segs=mine.filter(g=>g.file===x.file&&secs(g.end)+(S.interval||2)>=x.from&&secs(g.start)<=x.from+x.len);
  const g=x.segs.find(g=>g.box);x.face=g?`/api/crop?file=${encodeURIComponent(g.file)}&t=${g.peak_at}&box=${encodeURIComponent(g.box)}&wh=${encodeURIComponent(g.frame_wh)}`:'';return x});
 card._clips=clips;card._mine=mine;
 const face=(c,i)=>`<span class="tf" title="clip ${i+1}: ${esc(c.file)} @ ${hms(c.from)} — click to jump there in the reel">${c.face?`<img class="fimg ok" loading="lazy" src="${c.face}" onclick="this.closest('.reel').querySelector('video').currentTime=${c.at}">`:`<div class="fimg" onclick="this.closest('.reel').querySelector('video').currentTime=${c.at}">${hms(c.at)}</div>`}
  <button title="not ${esc(p.name)}" onclick="reelNot(this,'${key}',[${i}])">✕</button></span>`;
 const byFile={};clips.forEach((c,i)=>(byFile[c.file]??=[]).push(i));
 card.querySelector('.rclips').outerHTML=`<div class="rclips">${Object.entries(byFile).map(([f,is])=>`<div class="rfile" style="margin:10px 0;border-top:1px solid #8883;padding-top:8px">
   <div class="bar2"><b>${esc(clips[is[0]].date)}</b> <span>${esc(f)}</span> <span class="mut">· ${is.length} clip${is.length>1?'s':''}</span>
   <button class="go" style="padding:3px 10px" onclick="play('${esc(q1(f))}',${clips[is[0]].from},'${esc(q1(f))}')">▶ Source video</button>
   <a href="#videos/${encodeURIComponent(f)}" class="small" style="width:auto">details</a>
   <button class="go" style="background:var(--warn);padding:3px 10px" onclick="reelNot(this,'${key}',${JSON.stringify(is)},true)">✗ ${esc(p.name)} isn't in this video</button></div>
   <div class="faces">${is.map(i=>face(clips[i],i)).join('')}</div></div>`).join('')}</div>`;
 const v=card.querySelector('video'),now=card.querySelector('.rnow');let cur=-1;
 v.ontimeupdate=()=>{const t=v.currentTime,i=clips.findIndex(c=>t>=c.at&&t<c.at+c.len);if(i===cur)return;cur=i;const c=clips[i];
  now.innerHTML=i<0?'':`${c.face?`<img src="${c.face}" style="height:56px;border-radius:6px">`:''}<b>Clip ${i+1} of ${clips.length}</b> <span class="mut">${esc(c.date)} · ${esc(c.file)} @ ${hms(c.from)}</span>
   <button class="go" style="padding:3px 10px" onclick="play('${esc(q1(c.file))}',${c.from},'${esc(q1(c.file))}')">▶ Source video</button>
   <button class="go" style="background:var(--warn);padding:3px 10px" onclick="reelNot(this,'${key}',[${i}])">✗ Not ${esc(p.name)}</button>
   <button class="go" style="background:var(--warn);padding:3px 10px" onclick="reelNot(this,'${key}',${JSON.stringify(byFile[c.file])},true)">✗ Not in this whole video</button>`}}}
// say they're not in some clips (or anywhere in a video): every appearance of theirs there gets a ✗
async function reelNot(btn,key,is,whole){const card=btn.closest('.reel'),p=S.people.find(x=>x.key===key),cl=is.map(i=>card._clips[i]);
 const segs=whole?card._mine.filter(g=>g.file===cl[0].file):cl.flatMap(c=>c.segs);
 const items=segs.map(g=>({file:g.file,t:g.peak_at!==''&&g.peak_at!=null?+g.peak_at:secs(g.start),person:key,verdict:'no',box:g.box||''}));
 for(const c of cl)if(!c.segs.length)items.push({file:c.file,t:c.from+Math.min(3,c.len/2),person:key,verdict:'no',box:''});
 if(!(await post('/api/correct_many',{items})).ok)return;
 for(const i of is){const sp=card.querySelectorAll('.rclips .tf')[i];if(sp){sp.style.opacity=.3;sp.querySelector('button').remove()}}
 if(whole){const box=btn.closest('.rfile');if(box)box.querySelector('.faces').insertAdjacentHTML('beforebegin',`<b class="warn">✗ marked: ${esc(p.name)} isn't in this video</b>`)}
 btn.outerHTML=`<b class="warn">✗ marked</b>`;
 card.querySelector('.rstale').textContent='· out of date: it will be rebuilt after the next update';cache.corrections=undefined;rematchSoon()}
async function renameP(key){const p=S.people.find(x=>x.key===key),n=prompt('New name for '+p.name+':',p.name);
 if(n&&n.trim()&&(await post(`/api/person/${key}/rename`,{name:n.trim()})).ok){S=await getStatus();cache={};loadPerson(key);run('match')}}
async function removeP(key){const p=S.people.find(x=>x.key===key);
 if(confirm(`Remove ${p.name}? Their photos stay in ${p.refs_dir}, so you can add them back later.`)&&(await post(`/api/person/${key}/remove`)).ok){S=await getStatus();cache={};run('match');show('people')}}
async function undoC(file,seconds,person,btn){if((await post('/api/uncorrect',{file,seconds,person})).ok){btn.closest('tr').remove();cache.corrections=undefined}}
// ✕ on a photo / named face: not them. A face named from a video goes back to be named.
async function setAside(key,photo,el){
 if((await post(`/api/setaside/${key}?photo=${encodeURIComponent(photo)}`)).ok){el.remove();rematchSoon()}}

async function csv(n){return cache[n]??=await (await fetch('/api/csv/'+n)).json()}

// ---------------------------------------------------------------- Review: check what was matched automatically
let RV={};
async function loadReview(){const [seg,cor,lib]=await Promise.all([csv('segments'),csv('corrections'),libData()]);
 // matches made before faces were recorded: bring them up to date once, by itself
 if(seg.length&&seg.some(g=>!g.box)){RV.waiting=true;
  if(!(S.jobs.match&&S.jobs.match.running))await post('/api/run/match',{});
  $('#review').innerHTML=`<div class="card"><b>Getting the faces ready…</b><p class="mut">This is a one-time update (it re-runs the matching so each appearance has its face).
   It takes a few seconds to a minute; this page fills in by itself when it's done.</p></div>`;
  const wait=async()=>{const st=await getStatus();if(location.hash!=='#review')return;
   if(st.jobs.match&&st.jobs.match.running)return setTimeout(wait,2000);
   cache.segments=cache.corrections=cache.lib=undefined;const seg2=await csv('segments');
   if(seg2.some(g=>!g.box)){$('#review').innerHTML='<div class="card warn">The update finished but faces are still missing. Please make a problem report (Home → Start something).</div>';return}
   loadReview()};
  setTimeout(wait,2000);return}
 RV.waiting=false;
 const I=S.interval||2,key=n=>(S.people.find(p=>p.name===n)||{}).key;
 // an appearance counts as checked once there's a ✓/✗ for that person inside it
 const verdict=g=>{const k=key(g.person),a=secs(g.start)-1,b=secs(g.end)+I+1;
  const c=cor.filter(c=>c.file===g.file&&(c.person===k||c.person===g.person)&&+c.seconds>=a&&+c.seconds<=b);return c.length?c[c.length-1].verdict:''};
 const per={};for(const g of seg)(per[g.file]??=[]).push({...g,v:verdict(g)});
 const vids=Object.keys(per).sort((a,b)=>procT(b)-procT(a)||a.localeCompare(b));
 if(!vids.length){$('#review').innerHTML='<div class="card">Nothing to check yet. Process a video in <a href="#library">Library</a> and name a few faces on <a href="#people">People</a>; the matches it then makes show up here.</div>';return}
 per['*']=Object.values(per).flat();
 let cur=pref('r.video','*');if(!per[cur])cur='*';
 const todo=f=>per[f].filter(g=>!g.v).length;
 if(pref('r.mode','groups')==='groups')return loadReviewGroups(vids,cur,todo);
 $('#review').innerHTML=`<div class="card"><p style="margin-top:0">Every appearance facefind found by itself (the face it means is boxed in yellow). Is it really them? <b>Y</b> = yes, <b>N</b> = no, <b>X</b> = not a face at all, <b>Space</b> = play that moment.
   Answers are saved as corrections, so it learns from each one.</p>
  <div class="bar2">${rvHead(vids,cur,todo)}
  <select id="ro"><option value="time">In video order</option><option value="unsure">Least sure first</option></select>
  <label class="mut"><input type="checkbox" id="rh" ${pref('r.hide','1')==='1'?'checked':''}> hide checked</label><span id="rn" class="mut"></span></div></div><div class="grid" id="rg"></div>
  <datalist id="rnames">${S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}</datalist>`;
 $('#ro').value=pref('r.order','time');
 const draw=()=>{const f=$('#rv').value,list=per[f].slice().sort($('#ro').value==='unsure'?(a,b)=>a.peak_score-b.peak_score:(a,b)=>secs(a.start)-secs(b.start));
  const shown=$('#rh').checked?list.filter(g=>!g.v):list,done=list.length-list.filter(g=>!g.v).length;
  $('#rn').textContent=`${done} of ${list.length} checked`;
  RV={file:f,list:shown,i:0};
  const pg=Math.min(RV.p1||1,Math.max(1,Math.ceil(shown.length/40)));RV.p1=pg;
  $('#rg').innerHTML=shown.map((g,i)=>{if(i<(pg-1)*40||i>=pg*40)return '';const t=g.peak_at||secs(g.start),img=g.box?`/api/crop?file=${encodeURIComponent(g.file)}&t=${t}&box=${encodeURIComponent(g.box)}&wh=${encodeURIComponent(g.frame_wh)}`:'';
   return `<div class="card rc ${g.v?'rv-'+g.v:''}" data-i="${i}" tabindex="0">${img?`<img class="thumb fimg" alt="loading…" src="${img}" style="aspect-ratio:1;object-fit:contain" onload="this.classList.add('ok');faceTick()" onerror="faceFail(this)" onclick="rvPlay(${i})">`:`<div class="thumb noimg" style="aspect-ratio:1" onclick="rvPlay(${i})">▶ play</div>`}
    <div style="margin:6px 0"><b style="font-size:17px">${esc(g.person)}?</b> <span class="mut">${g.start} · ${g.length_s}s · ${(+g.peak_score>=.5?'sure':+g.peak_score>=.42?'fairly sure':'not sure')}</span></div>
    <div class="bar2 rbtn">${g.v?rvDone(i,g):rvBtns(i)}</div></div>`}).join('')||
   '<p class="mut">Everything in this video has been checked. ✓ Pick another video above.</p>';
  if(!$('#rpg1')){$('#rg').insertAdjacentHTML('beforebegin','<div id="rpg1"></div><div id="rprog" class="mut"></div>')}
  pager($('#rpg1'),shown.length,40,pg,p=>{RV.p1=p;draw();scrollTo(0,0)});faceProgress('#rg');
  const first=$('#rg .rc:not(.rv-yes):not(.rv-no)');if(first){first.classList.add('cur');RV.i=+first.dataset.i}};
 for(const [id,k] of [['rv','r.video'],['ro','r.order']])$('#'+id).onchange=e=>{setPref(k,e.target.value);if(id==='rv')return loadReview();draw()};
 rvWire();
 $('#rh').onchange=e=>{setPref('r.hide',e.target.checked?'1':'0');draw()};
 draw()}
function rvHead(vids,cur,todo){
 return `<select id="rmode" title="How to show them"><option value="groups">Grouped (look-alikes together)</option><option value="one">One by one</option></select>
  <select id="rv"><option value="*" ${cur==='*'?'selected':''}>All videos — ${todo('*')} to check</option>${vids.map(f=>`<option value="${esc(f)}" ${f===cur?'selected':''}>${esc(f)} — ${todo(f)?todo(f)+' to check':'all checked ✓'} · processed ${ago(procT(f))}</option>`).join('')}</select>
  ${cur!=='*'?`<button class="go" style="background:var(--mut)" title="A yearbook, a school play… stop guessing in this video" onclick="rvExclude('${esc(q1(cur))}')">Nobody we know is in this video</button>`:''}`}
function rvWire(){$('#rmode').value=pref('r.mode','groups');$('#rmode').onchange=e=>{setPref('r.mode',e.target.value);loadReview()}}
async function rvExclude(f){if(!confirm(`Stop looking for people in ${f}? Its guesses and its faces-to-name go away. (Undo it in Library.)`))return;
 if((await post('/api/exclude',{files:[f],on:true})).ok){setPref('r.video','*');rematchSoon();
  $('#review').innerHTML='<div class="card">Done. Updating the matches… this page refreshes by itself.</div>';
  const wait=async()=>{const st=await getStatus();if(st.jobs.match&&st.jobs.match.running||rematchWanted)return setTimeout(wait,2000);cache={};loadReview()};setTimeout(wait,6000)}}
async function loadReviewGroups(vids,cur,todo){
 let gs;
 if(RV.keep&&RV.gkey===cur+(RV.later?'|later':'')&&RV.groups){gs=RV.groups}   // back from "Show them": same groups, instantly
 else{$('#review').innerHTML='<div class="card">Loading groups… <span class="mut">(sorting thousands of faces into look-alike groups can take a little while)</span></div>';
  gs=await (await fetch('/api/review_groups?later='+(RV.later?1:'')+(cur!=='*'?'&file='+encodeURIComponent(cur):''))).json();RV.gkey=cur+(RV.later?'|later':'');RV.page=1}
 const startPage=RV.keep?(RV.page||1):1,startY=RV.keep?(RV.y||0):0;RV.keep=false;
 $('#review').innerHTML=`<div class="card"><p style="margin-top:0">Faces facefind matched by itself, grouped so look-alikes are answered together. The face it means is boxed in yellow.
   <b>Yes to all</b> / <b>No to all</b>, or <b>Show them</b> to go one by one. <b>Not faces</b> for shadows and patterns it mistook for a face. Each answer teaches it.</p>
  <div class="bar2">${rvHead(vids,cur,todo)}<span class="mut">${gs.length} groups · ${gs.reduce((a,g)=>a+g.items.length,0)} faces${RV.later?' set aside for later':''}</span>
  <a href="javascript:void 0" onclick="RV.later=!RV.later;RV.gkey=null;loadReview()">${RV.later?'‹ back to the faces to check':'Set aside for later ›'}</a></div></div>
  <datalist id="rnames">${S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}</datalist><div class="grid" id="rgg"></div>`;
 rvWire();$('#rv').onchange=e=>{setPref('r.video',e.target.value);loadReview()};
 RV.groups=gs;
 const per=20,drawPage=page=>{RV.page=page;const slice=gs.slice((page-1)*per,page*per);
  $('#rgg').innerHTML=slice.map((g,k)=>{const i=(page-1)*per+k;return `<div class="card" id="rgc${i}"><div class="faces">${g.items.slice(0,6).map(x=>faceImg(x,g.person)).join('')}${g.items.length>6?`<span class="mut" style="align-self:center">+${g.items.length-6}</span>`:''}</div>
   <div style="margin:6px 0"><b style="font-size:17px">${esc(g.person)}?</b> <span class="mut">${g.items.length} face${g.items.length>1?'s':''}${g.videos>1?` in ${g.videos} videos`:''} · ${g.score>=.5?'sure':g.score>=.42?'fairly sure':'not sure'}</span></div>
   <div class="bar2 rgb"><button class="go" onclick="rgAll(${i},'yes')">✓ Yes to all</button><button class="go" style="background:var(--warn)" onclick="rgAll(${i},'no')">✗ No to all</button><button class="go" style="background:var(--mut)" onclick="rgAll(${i},'noface')">Not faces</button>
   ${g.items.length>1?`<button class="go" style="background:var(--mut)" onclick="rgShow(${i})">Show them</button>`:''}
   ${RV.later?`<button class="go" onclick="rgLater(${i},false)">Bring back</button>`:`<button class="go" style="background:var(--mut)" title="Not now: no answer, just out of the way. Bring back any time." onclick="rgLater(${i},true)">Later</button>`}</div></div>`}).join('')||`<p class="mut">${RV.later?'Nothing set aside.':'Nothing left to check here. ✓'}</p>`;
  for(const el of [$('#rgt'),$('#rgb2')])pager(el,gs.length,per,page,p=>{drawPage(p);scrollTo(0,0)});faceProgress('#rgg');
  slice.forEach((g,k)=>{if(g.done){const i=(page-1)*per+k,c=$('#rgc'+i),left=g.items.length-g.done;if(!c)return;
   if(!left){c.querySelector('.rgb').innerHTML=`<b>✓ All ${g.items.length} checked one by one</b>`;c.style.opacity=.6;return}
   c.querySelector('.rgb').innerHTML=`<span class="mut" style="width:100%">${g.done} checked one by one; ${left} left:</span>
    <button class="go" onclick="rgAll(${i},'yes')">✓ Yes to the other ${left}</button><button class="go" style="background:var(--warn)" onclick="rgAll(${i},'no')">✗ No to the other ${left}</button>
    <button class="go" style="background:var(--mut)" onclick="rgAll(${i},'noface')">Not faces</button><button class="go" style="background:var(--mut)" onclick="rgShow(${i})">Show them</button>`}})};
 $('#rgg').insertAdjacentHTML('beforebegin','<div id="rgt"></div><div id="rprog" class="mut" style="margin:0 0 8px"></div>');$('#rgg').insertAdjacentHTML('afterend','<div id="rgb2"></div>');
 drawPage(startPage);if(startY)setTimeout(()=>scrollTo(0,startY),50)}
// a face picture cut from its video (slow the first time, cached after); shows loading / failure plainly
function faceImg(x,who){return `<img class="fimg" title="${esc(x.file)} @ ${x.start}" style="cursor:pointer" alt="loading…"
  src="/api/crop?file=${encodeURIComponent(x.file)}&t=${x.peak_at}&box=${encodeURIComponent(x.box)}&wh=${encodeURIComponent(x.frame_wh)}"
  onload="this.classList.add('ok');faceTick()" onerror="faceFail(this)" onclick="play('${esc(q1(x.file))}',${Math.max(0,secs(x.start)-1)},'${esc(who)}? @ ${x.start}')">`}
function faceProgress(sel){RV.fsel=sel;faceTick()}
function faceTick(){const all=document.querySelectorAll((RV.fsel||'#rgg')+' img.fimg'),done=[...all].filter(i=>i.classList.contains('ok')||i.classList.contains('bad')).length,el=$('#rprog');
 if(!el)return;el.textContent=done<all.length?`Cutting faces out of the videos: ${done} of ${all.length} done… (the first time takes a while; they're kept after that)`:'';}
async function faceFail(img){img.classList.add('bad');img.removeAttribute('onerror');const why=await fetch(img.src).then(r=>r.text()).catch(()=>'no answer from Tigger');
 const d=document.createElement('div');d.className='fimg bad';d.title=why;d.textContent='no picture';img.replaceWith(d);faceTick()}
async function rgLater(i,on){const g=RV.groups[i],c=$('#rgc'+i);
 const items=g.items.filter(x=>!x.v).map(x=>({file:x.file,person:g.person,t:+x.peak_at}));
 if(!(await post('/api/review_later',{items,on})).ok)return;g.items.forEach(x=>x.v='later');
 c.querySelector('.rgb').innerHTML=on?'<b class="mut">Set aside for later — find it under “Set aside for later”</b>':'<b>Back in the faces to check</b>';c.style.opacity=.5}
async function rgAll(i,v){const g=RV.groups[i],k=(S.people.find(p=>p.name===g.person)||{}).key,c=$('#rgc'+i);if(!k)return;
 const rest=g.items.filter(x=>!x.v);   // faces you already answered one by one keep your answer
 const items=rest.map(x=>({file:x.file,t:+x.peak_at,person:k,verdict:v,box:x.box}));if(!items.length)return;
 rest.forEach(x=>x.v=v);g.lastBatch=rest;
 if(!(await post('/api/correct_many',{items})).ok)return;cache.corrections=undefined;rematchSoon();
 if(v==='yes'){c.querySelector('.rgb').innerHTML=`<b>✓ ${items.length<g.items.length?'The other '+items.length:'All '+items.length} are ${esc(g.person)}</b>`;c.style.opacity=.7;return}
 if(v==='noface'){c.querySelector('.rgb').innerHTML=`<b>Not faces — they won't come up again</b>`;c.style.opacity=.5;return}
 c.querySelector('.rgb').innerHTML=`<span>✗ Not ${esc(g.person)}. Who are they?</span><input list="rnames" placeholder="name, or leave empty" style="flex:1;min-width:130px" onkeydown="if(event.key==='Enter')rgWho(${i},this.value)">
  <button class="go" onclick="rgWho(${i},this.previousElementSibling.value)">Save</button><button class="go" style="background:var(--mut)" onclick="rgWho(${i},'')">Strangers / don't know</button>`;
 c.querySelector('input').focus()}
async function rgWho(i,name){const g=RV.groups[i],c=$('#rgc'+i);name=(name||'').trim();
 if(name){let p=S.people.find(x=>x.name.toLowerCase()===name.toLowerCase());
  if(!p){const j=await post('/api/person',{name});if(!j.ok)return;S=await getStatus();p=S.people.find(x=>x.key===j.key);refreshNames()}
  await post('/api/correct_many',{items:(g.lastBatch||g.items).map(x=>({file:x.file,t:+x.peak_at,person:p.key,verdict:'yes',box:x.box}))});rematchSoon();
  c.querySelector('.rgb').innerHTML=`<b>✗ Not ${esc(g.person)} — they're ${esc(p.name)}</b>`}
 else c.querySelector('.rgb').innerHTML=`<b>✗ Not ${esc(g.person)}</b>`;
 c.style.opacity=.6}
function rvBack(){const g=RV.groups&&RV.groups[RV.gi];
 if(g&&RV.list){RV.list.forEach((x,k)=>{if(g.items[k])g.items[k].v=x.v});g.done=g.items.filter(x=>x.v).length}   // remember each answer
 RV.keep=true;loadReview()}
function rgShow(i){const g=RV.groups[i];RV.gi=i;RV.y=scrollY;
 // one by one, just this group
 $('#review').innerHTML=`<div class="card bar2"><button class="go" onclick="rvBack()">‹ Back to groups</button>
  <span class="mut">${g.items.length} faces guessed as ${esc(g.person)}. <b>Y</b> / <b>N</b> / <b>Space</b> work here too.</span><span id="rn" class="mut"></span></div>
  <div class="grid" id="rg"></div><datalist id="rnames">${S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}</datalist>`;
 RV.list=g.items.map(x=>({...x,v:x.v||''}));RV.i=Math.max(0,RV.list.findIndex(x=>!x.v));
 $('#rg').innerHTML=RV.list.map((x,j)=>`<div class="card rc ${j?'':'cur'}" data-i="${j}"><img class="thumb" loading="lazy" style="aspect-ratio:1;object-fit:contain;background:#000" onclick="rvPlay(${j})"
   src="/api/crop?file=${encodeURIComponent(x.file)}&t=${x.peak_at}&box=${encodeURIComponent(x.box)}&wh=${encodeURIComponent(x.frame_wh)}">
   <div style="margin:6px 0"><b style="font-size:17px">${esc(x.person)}?</b> <span class="mut">${esc(x.file.split('/').pop())} ${x.start}</span></div><div class="bar2 rbtn">${rvBtns(j)}</div></div>`).join('');
 $('#rn').textContent=`0 of ${RV.list.length} checked`}
async function rvSave(g,v){const k=(S.people.find(p=>p.name===g.person)||{}).key;if(!k)return;
 const r=await post('/api/correct',{file:g.file,t:+g.peak_at||secs(g.start),person:k,verdict:v});if(r.ok){g.v=v;cache.corrections=undefined}}
const rvBtns=i=>`<button class="go" onclick="rvSet(${i},'yes')">✓ Yes</button><button class="go" style="background:var(--warn)" onclick="rvSet(${i},'no')">✗ No</button><button class="go" style="background:var(--mut)" title="key X" onclick="rvSet(${i},'noface')">Not a face</button><button class="go" style="background:var(--mut)" onclick="rvPlay(${i})">▶</button>`;
function rvDone(i,g){return `<b>${g.v==='yes'?'✓ Yes':g.v==='noface'?'Not a face':'✗ Not '+esc(g.person)}</b>${g.who?` — it's <b>${esc(g.who)}</b>`:''} <a href="javascript:void 0" onclick="rvSet(${i},'')">change</a>`}
async function rvSet(i,v){const g=RV.list[i];if(!v){g.v='';g.who=''}else await rvSave(g,v);
 const c=$(`#rg .rc[data-i="${i}"]`);c.classList.remove('rv-yes','rv-no','rv-noface','cur');if(g.v)c.classList.add('rv-'+(g.v==='noface'?'no':g.v));
 const done=RV.list.filter(g=>g.v).length;$('#rn').textContent=`${done} of ${RV.list.length} checked`;
 if(v==='no'){   // then who is it? (the face isn't lost either way: "not them" is remembered)
  c.querySelector('.rbtn').innerHTML=`<span>✗ Not ${esc(g.person)}. Who is it, then?</span>
   <input list="rnames" placeholder="name, or leave empty" style="flex:1;min-width:130px" onkeydown="if(event.key==='Enter')rvWho(${i},this.value);if(event.key==='Escape')rvWho(${i},'')">
   <button class="go" onclick="rvWho(${i},this.previousElementSibling.value)">Save</button><button class="go" style="background:var(--mut)" onclick="rvWho(${i},'')">Don't know</button>`;
  c.querySelector('input').focus();rematchSoon();return}
 c.querySelector('.rbtn').innerHTML=g.v?rvDone(i,g):rvBtns(i);
 if(v)rvNext(i)}
async function rvWho(i,name){const g=RV.list[i],c=$(`#rg .rc[data-i="${i}"]`);name=(name||'').trim();
 if(name){let p=S.people.find(x=>x.name.toLowerCase()===name.toLowerCase());
  if(!p){const j=await post('/api/person',{name});if(!j.ok)return;S=await getStatus();p=S.people.find(x=>x.key===j.key);refreshNames()}
  const r=await post('/api/correct',{file:g.file,t:+g.peak_at||secs(g.start),person:p.key,verdict:'yes'});if(r.ok)g.who=p.name;rematchSoon()}
 c.querySelector('.rbtn').innerHTML=rvDone(i,g);rvNext(i)}
function rvNext(i){const next=[...document.querySelectorAll('#rg .rc')].find(x=>+x.dataset.i>i&&!RV.list[+x.dataset.i].v);
 document.querySelectorAll('#rg .cur').forEach(x=>x.classList.remove('cur'));
 if(next){next.classList.add('cur');RV.i=+next.dataset.i;next.scrollIntoView({block:'nearest',behavior:'smooth'})}rematchSoon()}
function refreshNames(){for(const id of ['pnames','rnames']){const dl=$('#'+id);if(dl)dl.innerHTML=S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}}
function rvPlay(i){const g=RV.list[i];play(g.file,Math.max(0,secs(g.start)-1),`${g.person}? @ ${g.start}`)}
document.addEventListener('keydown',e=>{if(location.hash!=='#review'||$('#player').style.display==='flex'||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
 const g=RV.list&&RV.list[RV.i];if(!g)return;const k=e.key.toLowerCase();
 if(k==='y'){rvSet(RV.i,'yes');e.preventDefault()}else if(k==='n'){rvSet(RV.i,'no');e.preventDefault()}else if(k==='x'){rvSet(RV.i,'noface');e.preventDefault()}else if(k===' '){rvPlay(RV.i);e.preventDefault()}});
// ---------------------------------------------------------------- Library: browse the videos folder, act on any part
let LIB={st:{},dates:{},open:new Set(['']),sel:new Set(),q:'',show:'all'};
async function loadLibrary(){
 const [st,dates]=await Promise.all([(await fetch('/api/library')).json(),csv('dates')]);
 LIB.st=st;LIB.dates=Object.fromEntries(dates.map(d=>[d.file,d]));
 $('#library').innerHTML=`<div class="card"><p style="margin-top:0">Everything under <b>${esc(S.videos_dir)}</b>. Tick videos or folders, then pick what to do.
  Nothing here changes your videos; it only reads them.</p>
  <div class="bar2"><input id="lq" placeholder="filter by name" value="${esc(LIB.q)}"><select id="ls">
  <option value="all">All videos</option><option value="todo">Not processed yet</option><option value="fail">Couldn't be read</option><option value="done">Processed</option><option value="notr">Not transcribed</option><option value="dup">Duplicates</option></select>
  ${S.roots.length>1?`<select id="lf"><option value="*">All folders</option>${S.roots.map(r=>`<option value="${esc(r.label)}">${esc(r.name)}</option>`).join('')}</select>`:''}
  <select id="lv"><option value="tree">As folders</option><option value="recent">Recently processed first</option><option value="newest">Newest first (date filmed)</option><option value="oldest">Oldest first (date filmed)</option><option value="name">All, A–Z</option></select>
  ${whenSel('lw','l.when')}
  <span id="lc" class="mut"></span></div></div>
  <div class="card" id="ltree"></div>
  <div class="card actions" id="lact"></div>`;
 $('#ls').value=LIB.show;$('#lv').value=pref('l.view','tree');
 $('#lq').oninput=e=>{LIB.q=e.target.value.toLowerCase();drawLib()};$('#ls').onchange=e=>{LIB.show=e.target.value;drawLib()};
 $('#lv').onchange=e=>{setPref('l.view',e.target.value);drawLib()};
 if($('#lf')){$('#lf').value=pref('l.folder','*');$('#lf').onchange=e=>{setPref('l.folder',e.target.value);drawLib()}}$('#lw').onchange=e=>{setPref('l.when',e.target.value);drawLib()};
 cache.lib=st;
 drawLib()}
// which videos folder a video is in ('' = the main one)
const rootOf=f=>((S.roots||[]).find(r=>r.label&&f.startsWith(r.label+'/'))||{label:''}).label;
const folderOk=(f,want)=>!want||want==='*'||rootOf(f)===want;
const libOk=(r,x)=>textOk({file:r},LIB.q)&&whenOk(r,pref('l.when','any'))&&folderOk(r,pref('l.folder','*'))&&({all:1,todo:x.s===0,fail:x.s===-1||x.t===-1,done:x.s===1,notr:x.t!==1,dup:!!x.d}[LIB.show]);
const PILL={1:['✓','ok'],0:['–','no'],'-1':['✗','bad'],2:['…','busy']};
function drawLib(){const files=Object.keys(LIB.st).filter(r=>libOk(r,LIB.st[r])).sort();
 // build a folder tree
 const tree={d:{},f:[]};for(const r of files){const parts=r.split('/');let n=tree;for(const d of parts.slice(0,-1))n=(n.d[d]??={d:{},f:[]});n.f.push(r)}
 const count=n=>{let a=n.f.length,b=n.f.filter(r=>LIB.st[r].s===1).length,c=n.f.filter(r=>LIB.st[r].s===-1).length;for(const k in n.d){const [x,y,z]=count(n.d[k]);a+=x;b+=y;c+=z}return [a,b,c]};
 const rows=[];
 const walk=(n,path,depth)=>{for(const k of Object.keys(n.d).sort()){const p=path?path+'/'+k:k,[a,b,c]=count(n.d[k]),open=LIB.open.has(p)||LIB.q;
   rows.push(`<div class="lrow" style="padding-left:${depth*18}px"><input type="checkbox" data-p="${esc(p)}/" ${LIB.sel.has(p+'/')?'checked':''}>
    <span class="click" onclick="tog('${esc(q1(p))}')">${open?'▾':'▸'} 📁 <b>${esc(k)}</b></span><span class="mut">${b} of ${a} scanned${c?` · <span class="warn">${c} failed</span>`:''}</span></div>`);
   if(open)walk(n.d[k],p,depth+1)}
  const shown=n.f.slice(0,LIB.more?.[path]||200);
  for(const r of shown)rows.push(libRow(r,depth,false));
  if(n.f.length>shown.length)rows.push(`<div class="lrow" style="padding-left:${depth*18}px"><a href="javascript:void 0" onclick="(LIB.more??={})['${esc(q1(path))}']=${shown.length+500};drawLib()">show ${Math.min(500,n.f.length-shown.length)} more…</a></div>`)};
 const view=pref('l.view','tree');
 if(view==='tree')walk(tree,'',0);
 else{const D=LIB.dates,objs=files.map(f=>({file:f,date:(D[f]||{}).date||'',date_from:(D[f]||{}).source||''}));
  const sorted=sortRows(objs,view).map(o=>o.file),per=200,pg=Math.min(LIB.page||1,Math.ceil(sorted.length/per)||1);LIB.page=pg;
  rows.push('<div id="lpt"></div>');for(const r of sorted.slice((pg-1)*per,pg*per))rows.push(libRow(r,0,true));rows.push('<div id="lpb"></div>');
  setTimeout(()=>{for(const el of [$('#lpt'),$('#lpb')])if(el)pager(el,sorted.length,per,pg,p=>{LIB.page=p;drawLib()})})}
 $('#lc').textContent=`${files.length} videos`;
 $('#ltree').innerHTML=rows.join('')||'<p class="mut">No videos here. Check the videos folder in Settings.</p>';
 $('#ltree').querySelectorAll('input[type=checkbox]').forEach(c=>c.onchange=()=>{c.checked?LIB.sel.add(c.dataset.p):LIB.sel.delete(c.dataset.p);drawAct()});
 drawAct()}
function libRow(r,depth,full){const x=LIB.st[r],d=LIB.dates[r],nm=full?r:r.split('/').pop();
 return `<div class="lrow" style="padding-left:${depth*18}px"><input type="checkbox" data-p="${esc(r)}" ${LIB.sel.has(r)?'checked':''}>
    <span class="click" title="play" onclick="play('${esc(q1(r))}',0,'${esc(q1(r))}')">▶ ${esc(nm)}</span>
    <a class="small mut" style="width:auto" href="#videos/${encodeURIComponent(r)}">details</a>
    <span class="pill ${PILL[x.s][1]}" title="faces: ${x.s===1?'scanned':x.s===-1?'couldn\'t be read':x.s===2?'being scanned':'not scanned yet'}">faces ${PILL[x.s][0]}</span>
    <span class="pill ${PILL[x.t][1]}" title="transcript">words ${PILL[x.t][0]}</span>
    <span class="click mut" title="click to fix the date" onclick="editDate('${esc(q1(r))}')">${d&&d.source!=='file time'?esc(d.date):'date?'}${d&&d.source==='you'?' ✎':''}</span>
    ${x.x?`<span class="pill no" title="marked 'nobody we know is in here'">skipped</span>`:''}
    ${x.d?`<span class="pill no" title="the other copy is used for faces">duplicate of <a href="javascript:void 0" onclick="play('${esc(q1(x.d))}',0,'${esc(q1(x.d))}')">${esc(x.d)}</a></span>
     <a href="javascript:void 0" class="small" style="width:auto" onclick="dupCall('${esc(q1(r))}','${esc(q1(x.d))}','use')">use this copy instead</a>
     <a href="javascript:void 0" class="small" style="width:auto" onclick="dupCall('${esc(q1(r))}','${esc(q1(x.d))}','notdup')">not the same video</a>`:''}
    ${x.m?`<span class="mut small" style="width:auto">processed ${ago(x.m)}</span>`:''}
    ${x.se?`<div class="warn small" style="padding-left:24px">${esc(x.se.trim().split('\n').pop())}</div>`:''}</div>`}
function tog(p){LIB.open.has(p)?LIB.open.delete(p):LIB.open.add(p);drawLib()}
function drawAct(){const n=LIB.sel.size,a=$('#lact'),all=Object.values(LIB.st),
  fails=all.filter(x=>x.s===-1).length,todo=all.filter(x=>x.s===0).length;
 if(!n){a.innerHTML=`<span class="mut">Tick videos or folders above, then Process them. Or:</span>
  ${todo?`<button class="go" onclick="libRun('run',[])">Process everything new (${todo})</button>`:'<span class="mut">Everything has been scanned. ✓</span>'}
  ${fails?`<button class="go" style="background:var(--warn)" onclick="libRun('scan',[],{retry_errors:true})">Retry the ${fails} that failed</button>`:''}`;return}
 a.innerHTML=`<b>${n} picked</b> <button class="go" style="font-size:16px;padding:10px 18px" onclick="libRun('process')">Process ${n===1?'it':'these'}</button>
  <span class="mut">Finds every face, spots people you've named, and groups new faces for you to name. Transcribes too, once that's set up.</span>
  <button class="go" style="background:var(--mut)" title="Scan again from scratch, e.g. after raising 'Face detection sensitivity' in Settings" onclick="libRun('process',undefined,{rescan:true})">Re-scan</button>
  <button class="go" style="background:var(--mut)" title="A yearbook, a school play… don't look for people in these" onclick="libExclude(true)">Nobody we know in these</button>
  ${[...LIB.sel].some(p=>Object.keys(LIB.st).some(r=>(r===p||r.startsWith(p))&&LIB.st[r].x))?`<button class="go" style="background:var(--mut)" onclick="libExclude(false)">Look in these again</button>`:''}
  <button class="go" style="background:var(--mut)" onclick="LIB.sel.clear();drawLib()">Clear</button>`}
async function dupCall(a,b,choice){if((await post('/api/dupe',{a,b,choice})).ok){cache.lib=undefined;rematchSoon();loadLibrary()}}
async function libExclude(on){const files=Object.keys(LIB.st).filter(r=>[...LIB.sel].some(p=>r===p||r.startsWith(p)));
 if(!files.length)return;if(on&&!confirm(`Stop looking for people in ${files.length} video${files.length>1?'s':''}?`))return;
 if((await post('/api/exclude',{files,on})).ok){LIB.sel.clear();rematchSoon();cache.lib=undefined;loadLibrary()}}
async function libRun(job,only,extra){only=only??[...LIB.sel].map(p=>p.replace(/\/$/,''));
 const r=await run(job,{only,...(extra||{})});if(!r.ok)return;
 $('#lact').innerHTML=`<b>Started.</b> ${job==='others'||job==='process'?'When it finishes, the faces it found are on the People tab under “Who else is in here?”.':''} <a href="#home">See progress on Home</a>`;
 LIB.sel.clear()}
async function editDate(r){const d=LIB.dates[r],v=prompt(`When was ${r} filmed?\n(1998, 1998-07 or 1998-07-04)`,d&&d.source!=='file time'?d.date:'');
 if(v===null||!v.trim())return;if((await post('/api/date',{file:r,date:v.trim()})).ok){cache.dates=undefined;
  for(const k of ['summary'])(cache[k]||[]).forEach(x=>{if(x.file===r){x.date=v.trim();x.date_from='you'}});loadLibrary()}}

// ---------------------------------------------------------------- Settings: the config file, as a form
const SET=[
 ['Your videos',[[null,'videos','Videos folder','text','Where the home videos are (read only; nothing is written there). E.g. /tank/media/home-videos or Z:/'],
   [null,'more_videos','Also look in these folders','lines','One folder per line, e.g. an iPhone dump. Only its videos are used (photos are skipped, and so are the short clips iPhones keep next to Live Photos). Shown in Library under the folder\'s name.'],
   [null,'tmp','Scratch folder','text','For temporary frames while scanning. Leave empty for the system default.'],
   ['ui','public_url','Address for share links','text','What family use to reach Tigger, e.g. https://faces.pacehouse.com. Share links start with it.'],
   ['ui','windows_path','Videos folder as Windows sees it','text','So a video\'s page can show its Windows path to copy, e.g. \\\\tigger\\Video or Z:\\'],
   ['ui','mac_path','Videos folder as the Mac sees it','text','e.g. /Volumes/Video (Finder: Go → Go to Folder… takes this)'],
   ['ui','play_cache_gb','Space for browser copies (GB)','number','Videos a browser can\'t play (DV, old camera clips) are converted once and kept in out/playable. 20 GB by default; the least recently watched go first.']]],
 ['Scanning',[['scan','interval','Seconds between frames','number','2 = default. 1 catches quick cameos (needs a re-scan); 4 is twice as fast.'],
   ['scan','workers','Videos at once','number','Default: half your CPU cores.'],
   ['scan','det_score','Face detection sensitivity','number','0.7 by default. Lower (0.5–0.6) finds small, turned or blurry faces in old video, with more false faces. Applies to videos scanned (or re-scanned in Library) after the change.'],['scan','timeout_hours','Give up on one video after (hours)','number',''],['scan','retries','Retries per failed video','number','']]],
 ['Matching',[['match','threshold','Default strictness','number','0.36. Each person can have their own (slider on their page).'],
   ['match','min_face','Smallest face (pixels)','number','Smaller faces are ignored when matching.'],['match','ref_agree','Reference photo agreement','number','Photos that agree less than this with the rest are not used. 0.30.'],['match','min_score','How sure a face must be','number','0.8 by default. Higher (0.85–0.9) shows fewer things that aren\'t faces; lower finds more blurry faces. Takes effect at the next match.'],
   ['match','thumbnails','Make thumbnails','checkbox','']]],
 ['Transcripts',[['transcribe','enabled','Make transcripts','checkbox','Off: no new transcripts are made, and a running one stops (finished ones are kept and still searchable). Transcribing is slow; turn it on again any time.'],['transcribe','whisper','whisper.cpp program','text','whisper-cli, or its full path.'],['transcribe','model','Whisper model file','text','models/ggml-small.en.bin (best) or models/ggml-base.en.bin (about 3× faster, a little less accurate). Download them above.'],
   ['transcribe','language','Language','text','en'],['transcribe','plex_sidecar','Also put subtitles next to each video for Plex','checkbox','Leave off if the videos folder is read-only.']]],
 ['Plex',[['plex','url','Plex address','text','e.g. http://tigger:32400'],['plex','token','Plex token','password','support.plex.tv/articles/204059436'],
   ['plex','library','Library name','text','e.g. Home Videos'],['plex','min_seconds','Only tag people on screen at least (s)','number','']]],
 ['Notifications',[['notify','ntfy','ntfy address','text','Install the ntfy phone app and subscribe to something unguessable, e.g. https://ntfy.sh/facefind-x7q2'],
   ['notify','email_to','Email to','text',''],['notify','smtp_host','Mail server','text','smtp.gmail.com'],['notify','smtp_port','Port','number','587'],
   ['notify','smtp_user','Mail login','text',''],['notify','smtp_password','Mail password','password','For Gmail, an app password.']]]];
async function loadSettings(){const c=await (await fetch('/api/config')).json();
 const val=(sec,k)=>sec?(c[sec]||{})[k]:c[k];
 let h=`<div class="card"><b>Setup check</b>${S.setup.length?`<ul>${S.setup.map(x=>`<li class="warn">${esc(x[1])}</li>`).join('')}</ul>`:'<p>Everything needed for scanning is in place. ✓</p>'}
  <button class="go" onclick="jobHere('models',{})">Download face models</button>
  <button class="go" onclick="jobHere('models',{whisper:'small.en'})">Download transcript model: small (466 MB, best)</button>
  <button class="go" onclick="jobHere('models',{whisper:'base.en'})">…or base (142 MB, ~3× faster)</button>
  <button class="go" onclick="jobHere('doctor',{})">Run full check</button>
  <p><button class="go" style="background:var(--mut)" onclick="makeReport(this)">Make a problem report</button></p><pre id="jobout" hidden></pre></div>
  <div class="card"><b>Share links you've given out</b> <span class="mut">(turn any off here)</span><div id="shares" style="margin-top:8px"></div></div>
  <div class="card"><b>Password</b> <span class="mut">${S.login?'The page asks for it. Changing it logs everyone out.':'<span class="warn">None set: anyone who can reach this page can use it.</span>'}</span>
   <div class="bar2" style="margin-top:8px">${S.login?'<input type="password" id="pwc" placeholder="current password" autocomplete="current-password">':''}
   <input type="password" id="pwn" placeholder="new password (8+ characters)" autocomplete="new-password"><button class="go" onclick="setPw()">${S.login?'Change':'Set password'}</button>
   ${S.login?'<button class="go" style="background:var(--mut)" onclick="post(\'/api/logout\',{}).then(()=>location.href=\'/login\')">Log out</button>':''}<span id="pwm" class="mut"></span></div></div>`;
 for(const [title,fields] of SET){h+=`<div class="card"><b>${title}</b><div class="form">`+fields.map(([sec,k,label,type,help])=>{const v=val(sec,k);
   return `<label>${label}<span class="mut small">${esc(help)}</span></label><div>${type==='lines'?`<textarea data-s="${sec||''}" data-k="${k}" data-lines="1" rows="3" style="width:100%;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)">${esc((v||[]).join('\n'))}</textarea>`:type==='checkbox'?`<input type="checkbox" data-s="${sec||''}" data-k="${k}" ${(v??['enabled','thumbnails'].includes(k))?'checked':''}>`:
    `<input type="${type}" step="any" data-s="${sec||''}" data-k="${k}" value="${esc(v??'')}" style="width:100%">`}<span class="saved"></span></div>`}).join('')+'</div>'+
   (title==='Plex'?`<p><button class="go" onclick="jobHere('plex',{dry_run:true})">Test (shows what it would change)</button><button class="go" onclick="jobHere('plex',{})">Update Plex now</button></p>`:'')+
   (title==='Notifications'?`<p><button class="go" onclick="jobHere('notify',{})">Send a test</button></p>`:'')+'</div>'}
 h+=`<p class="mut">These are saved straight into ${esc(S.config)}. You can also edit that file by hand; the page picks up changes.</p>`;
 $('#settings').innerHTML=h;
 loadShares();
 for(const i of $('#settings').querySelectorAll('[data-k]'))if(['videos','more_videos','tmp','whisper','model'].includes(i.dataset.k)){
  i.readOnly=true;i.disabled=true;i.title='Change this in facefind.toml on Tigger: for safety the page can\'t change folders or programs.';
  i.insertAdjacentHTML('afterend','<div class="mut small">set in facefind.toml (the page can\'t change folders or programs)</div>')}
 $('#settings').querySelectorAll('input[data-k]:not([disabled]),textarea[data-k]:not([disabled])').forEach(i=>i.onchange=async()=>{let v=i.dataset.lines?i.value.split('\n').map(x=>x.trim()).filter(Boolean):i.type==='checkbox'?i.checked:i.value.trim();
  if(i.type==='number'){if(v==='')return;v=+v;if(isNaN(v))return}
  const j=await post('/api/setting',{section:i.dataset.s||null,key:i.dataset.k,value:v});
  const m=i.parentElement.querySelector('.saved');m.textContent=j.ok?' saved ✓':'';
  if(j.ok){S=await getStatus();if(i.dataset.k==='videos'||i.dataset.k==='more_videos'){cache={};await loadSettings();const m2=$(`#settings [data-k=${i.dataset.k}]`).parentElement.querySelector('.saved');m2.textContent=' saved ✓ — '+(S.videos?S.videos+' videos found':'no videos found there')}}})}
async function jobHere(name,opts){const r=await run(name,opts);if(!r.ok)return;const o=$('#jobout');o.hidden=false;o.textContent='…';
 o.scrollIntoView({block:'nearest'});
 const tick=async()=>{o.textContent=await (await fetch('/api/log/'+name)).text()||'…';o.scrollTop=1e9;
  const st=await (await fetch('/api/status')).json();if(st.jobs[name]&&st.jobs[name].running)setTimeout(tick,1000);else{S=st;o.textContent+='\n(done)'}};
 setTimeout(tick,700)}

// ---------------------------------------------------------------- player
let PL={file:'',apps:[],here:''};
// the guesses for this video: one chip per person (how many times); click = their next appearance
function appChips(){const by={};for(const a of PL.apps)(by[a.who]??=[]).push(a.s);
 $('#papp').innerHTML=Object.keys(by).length?'<span class="mut" style="border:0;cursor:default">Guessed here:</span>'+Object.entries(by).sort((a,b)=>b[1].length-a[1].length).map(([w,ts])=>
  `<span title="click: ${esc(w)}'s next appearance" onclick="nextOf('${esc(q1(w))}')">${esc(w)} ×${ts.length}</span>`).join(''):''}
function nextOf(w){const v=$('#pv'),ts=PL.apps.filter(a=>a.who===w).map(a=>a.s).sort((a,b)=>a-b);seek(ts.find(t=>t>v.currentTime+1)??ts[0])}
async function nobodyHere(btn){if(!(await post('/api/exclude',{files:[PL.file],on:true})).ok)return;
 PL.apps=[];appChips();btn.outerHTML='<b class="warn">✗ Marked: nobody we know is in this video. Its guesses disappear after the update.</b>';
 cache.lib=undefined;rematchSoon()}
async function play(file,t,label){const v=$('#pv');PL={file,apps:[],here:null};$('#pdet').href='#videos/'+encodeURIComponent(file);
 $('#pk').src='/api/vtt/'+enc(file);$('#pt').textContent=label||file;$('#player').style.display='flex';
 v.removeAttribute('src');v.load();
 // Tigger checks the format first; anything a browser can't play is converted once and cached
 const go=(url)=>{if(PL.file!==file)return;$('#pt').textContent=label||file;v.src=url;
  let tries=0;const jump=()=>{if(Math.abs(v.currentTime-t)>1&&tries++<5){v.currentTime=t}};
  v.onloadedmetadata=()=>{v.currentTime=t;v.play()};v.oncanplay=jump;v.onseeked=jump};
 const poll=async(force)=>{if(PL.file!==file)return;
  const st=await (await fetch('/api/playable/'+enc(file)+(force?'?force=1':''))).json();
  if(st.state==='direct'||st.state==='ready')go(st.url);
  else if(st.state==='failed'){$('#pt').textContent=`${file} — couldn't convert it for the browser: ${st.msg||''}`;clog({convert_failed:file,msg:st.msg})}
  else{$('#pt').textContent=`Converting ${file} so the browser can play it… ${st.pct||0}% (only the first time)`;setTimeout(()=>poll(force),1000)}};
 v.onerror=async()=>{const me=v.error,code=me?['','aborted','network','decode','format not supported'][me.code]:'?';
  if(v.src.includes('/video/'))return poll(true);    // looked playable but wasn't: convert after all
  showFail(file,code,label,me)};
 poll(false);
 const I=S.interval||2,seg=await csv('segments');
 PL.apps=seg.filter(g=>g.file===file).map(g=>({who:g.person,s:secs(g.start),e:secs(g.end)+I})).sort((a,b)=>a.s-b.s);
 appChips();
 v.ontimeupdate=fixbar;buildFix();PL.faces=[]}
async function showFail(file,code,label,me){const info=(await (await fetch('/api/probe/'+enc(file))).json()).info;
 $('#pt').textContent=`${file} — this browser can't play it (${code}). The file is: ${info}. Plex or VLC can play it at ${label||'the start'}.`;
 clog({video_error:code,file,info,msg:me&&me.message})}
function seek(t){const v=$('#pv');v.currentTime=Math.max(0,t-1);v.play()}
function step(d){const c=$('#pv').currentTime,a=d>0?PL.apps.find(a=>a.s>c+1.5):[...PL.apps].reverse().find(a=>a.s<c-1.5);if(a)seek(a.s)}
// The correction panel: one row per person in this video, built once per video so nothing moves.
// A row lights up while that person is on screen; its buttons are always in the same place.
function buildFix(){const seen=[];for(const a of PL.apps)if(!seen.includes(a.who))seen.push(a.who);
 const ppl=seen.map(n=>S.people.find(p=>p.name===n)).filter(Boolean);
 $('#pfix').innerHTML=`<div class="fixp">${ppl.map(p=>`<div class="prow" data-k="${p.key}"><span class="dot"></span><b>${esc(p.name)}</b>
   <button onclick="fix('${p.key}','yes')">✓ That's ${esc(p.name)}</button><button onclick="fix('${p.key}','no')" title="this appearance (the stretch around now)">✗ Not ${esc(p.name)} here</button><button onclick="fix('${p.key}','no',true)" title="every guess of ${esc(p.name)} in this video">✗ Not anywhere in this video</button><span class="pst mut2"></span></div>`).join('')}
  <div class="prow"><span class="dot" style="visibility:hidden"></span><b>Someone missed?</b>
   <button onclick="facesHere()">Name the faces here…</button><span class="mut2">pause first; shows every face at this moment</span></div></div>
  <div id="pfaces"></div><datalist id="plnames">${S.people.map(p=>`<option value="${esc(p.name)}">`).join('')}</datalist>  <p class="mut2" style="margin:4px 0 0">Pause on the face, then click. ✓ applies to the moment shown; “✗ here” to that whole appearance.</p>`;fixbar()}
function fixbar(){const c=$('#pv').currentTime||0;
 for(const r of document.querySelectorAll('#pfix .prow[data-k]')){const p=S.people.find(x=>x.key===r.dataset.k);
  r.classList.toggle('now',!!p&&PL.apps.some(a=>a.who===p.name&&c>=a.s-1&&c<=a.e+1))}}
let rematchTimer=null,rematchWanted=false,needRedraw=false;
function rematchSoon(){clearTimeout(rematchTimer);window.lastAnswer=Date.now();
 const ap=$('#apply');if(ap)ap.innerHTML='<span class="pill busy">⟳ applying in a moment…</span>';rematchTimer=setTimeout(async()=>{rematchWanted=true;
 const st=await (await fetch('/api/status')).json();if(st.jobs.match&&st.jobs.match.running)return;   // it reruns when that one ends
 rematchWanted=false;await post('/api/run/match',{others:true});setTimeout(refresh,800)},4000)}
async function facesHere(){const v=$('#pv');v.pause();const t=v.currentTime,box=$('#pfaces');
 box.innerHTML='<p class="mut2">Looking closely at this frame…</p>';
 const r=await post('/api/detect_at',{file:PL.file,t});if(!r.ok)return;
 if(!r.faces.length){box.innerHTML='<p class="mut2">No faces found in this frame, even looking closely. Try a moment where the face is turned toward the camera.</p>';return}
 box.innerHTML=`<div class="fhere">${r.faces.map((f,i)=>`<div class="fh" data-i="${i}"><img src="${f.url}">
  <input list="plnames" placeholder="who?" onkeydown="if(event.key==='Enter')nameFace(${i})"><button onclick="nameFace(${i})">✓</button></div>`).join('')}</div>
  <p class="mut2" style="margin:2px 0">Name any of them (new names are created); leave the rest.</p>`;
 PL.faces=r.faces;box.querySelector('input').focus()}
async function nameFace(i){const f=PL.faces[i],el=$(`#pfaces .fh[data-i="${i}"]`),name=el.querySelector('input').value.trim();if(!name)return;
 const r=await post('/api/name_face',{id:f.id,name});if(!r.ok)return;
 S=await getStatus();refreshNames();const dl=$('#plnames');if(dl)dl.innerHTML=S.people.map(x=>`<option value="${esc(x.name)}">`).join('');
 el.innerHTML=`${el.querySelector('img').outerHTML}<b>✓ ${esc(r.name)}</b>`;
 const next=$('#pfaces .fh input');if(next)next.focus();rematchSoon()}
async function fix(key,verdict,whole){const v=$('#pv'),t=v.currentTime;v.pause();
 if(v.readyState<2&&!whole){$('#pmsg').textContent='One moment: the video is still loading.';return}const p=S.people.find(x=>x.key===key);
 // ✗ covers the appearance, not one frame: a few moments spread across it (or across all of them)
 const hit=a=>a.who===p.name&&(whole||(t>=a.s-1&&t<=a.e+1));
 const ts=[t];if(verdict==='no')for(const a of PL.apps.filter(hit)){const n=Math.min(5,1+Math.floor((a.e-a.s)/(S.interval||2)));
  for(let i=0;i<n;i++)ts.push(+(a.s+(a.e-a.s)*(n>1?i/(n-1):0)).toFixed(1))}
 const items=[...new Set(ts)].map(x=>({file:PL.file,t:x,person:key,verdict,box:''}));
 const j=await post('/api/correct_many',{items});if(!j.ok)return;
 if(verdict==='no'){PL.apps=PL.apps.filter(a=>!hit(a));appChips();fixbar()}
 const row=document.querySelector(`#pfix .prow[data-k="${key}"] .pst`);
 const msg=`${verdict==='yes'?'✓ saved at '+hms(t):whole?'✗ not in this video':'✗ not here (around '+hms(t)+')'} — updating everywhere in a moment`;
 if(row)row.textContent=msg;else $('#pmsg').textContent=`${msg} (${p.name})`;
 rematchSoon()}
function closeP(){const v=$('#pv');v.pause();v.removeAttribute('src');$('#player').style.display='none';$('#pmsg').innerHTML='';
 const t=location.hash.slice(1);if(needRedraw&&/^(people|videos|search)/.test(t)){const y=scrollY;show(t,true);setTimeout(()=>scrollTo(0,y),300)}
 needRedraw=false}   // show updates that arrived while watching, without losing your place
document.addEventListener('keydown',e=>{if($('#player').style.display!=='flex'||e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;
 if(e.key==='n'||e.key==='ArrowDown'){step(1);e.preventDefault()}if(e.key==='p'||e.key==='ArrowUp'){step(-1);e.preventDefault()}});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeP()});
async function run(n,opts){const r=await post('/api/run/'+n,opts||{});cache={};setTimeout(refresh,500);return r}
async function stopJob(n){if(confirm('Stop '+(JOB[n]||n)+'? Finished videos are kept; you can start it again later.')){await post('/api/stop/'+n);setTimeout(refresh,1500)}}
function bar(a,b){return `<div class="bar"><i style="width:${b?100*a/b:0}%"></i></div><span class="mut">${a} of ${b}</span>`}
const JOB={reels:'Updating highlight reels',thumbs:'Getting Review pictures ready',process:'Processing picked videos',others:'Finding faces to name',doctor:'Setup check',models:'Downloading models',notify:'Test notification',reel:'Highlight reel',scan:'Scan new videos',match:'Match faces',transcribe:'Transcribe',index:'Build index',others:'Find other faces',plex:'Update Plex',run:'Do everything'};
const NEXT={process:['Name or check the faces it found','people'],others:['Name the faces it found','people'],match:['Check what it found','review'],
 scan:['Process them to find faces','library'],run:['See who was found','people'],reel:['Watch it','reels'],doctor:['Settings','settings'],models:['Settings','settings']};
function jobSummary(name,log,running){const L=log.split('\n').filter(l=>l.trim());
 const si=L.map(l=>/^== \d\/\d/.test(l)).lastIndexOf(true),step=si>=0?L[si]:null;
 const prog=[...L.slice(si+1)].reverse().find(l=>/^\[\d+\/\d+\]/.test(l));
 if(running){let s=step?step.replace(/^== /,'Step '):'Working…';const m=prog&&prog.match(/^\[(\d+)\/(\d+)\]\s*(.*?)\s*(\||$)/);
  if(m)s+=` — video ${m[1]} of ${m[2]}: ${m[3]}`;const eta=prog&&prog.match(/ETA ([\d:]+)/),rt=prog&&prog.match(/([\d.]+)x realtime/);
  if(rt)s+=` · ${rt[1]}× real time`;if(eta&&m&&m[1]!==m[2])s+=` (about ${eta[1]} left)`;return s}
 const bad=L.find(l=>/Traceback|^\[\d+\/\d+\] ERROR|Couldn't download|couldn't load|hit an error/.test(l));const last=L[L.length-1]||'';
 return (bad&&!/Done\./.test(last)?'⚠ '+bad.slice(0,160)+' — ':'')+last.slice(0,220)}
function homeSkeleton(){if($('#hjobs'))return;
 $('#home').innerHTML=`<div id="hsetup"></div><div class="card" id="hprog"></div><div id="hjobs"></div><div id="hold"></div>
  <details class="card" id="hstart"><summary><b>Start something</b> <span class="mut">(or make a problem report)</span></summary><div id="hbtns" style="margin-top:10px"></div>
  <p class="mut">Jobs keep going even if you close this page, and are safe to stop and restart — finished videos are kept.</p>
  <p><button class="go" style="background:var(--mut)" onclick="makeReport(this)">Make a problem report</button></p></details>`}
async function setPw(){const n=$('#pwn').value;if(n.length<8){$('#pwm').textContent='at least 8 characters';return}
 const j=await post('/api/password',{current:($('#pwc')||{}).value||'',new:n});
 if(j.ok){$('#pwm').textContent='Saved. Log in with it now.';setTimeout(()=>location.href='/login',1200)}else $('#pwm').textContent=j.error||'not saved'}
async function refresh(){
 const was=S.jobs||{};S=await getStatus();
 // a job just finished: its results are new, so forget what this page had loaded
 if(Object.keys(S.jobs).some(k=>was[k]&&was[k].running&&!S.jobs[k].running)){cache={};
  if(typeof rematchWanted!=='undefined'&&rematchWanted&&!(S.jobs.match&&S.jobs.match.running)){rematchWanted=false;post('/api/run/match',{others:true})}
  const t=location.hash.slice(1);
  if(was.match&&was.match.running&&!S.jobs.match.running&&$('#player').style.display==='flex')$('#pmsg').textContent='Updated. Your corrections are in effect everywhere.';
  const typing=[...document.querySelectorAll('#people input')].some(i=>i.value||i===document.activeElement);
  if(/^(people|videos|search)/.test(t)){if($('#player').style.display==='flex'||(t.startsWith('people')&&typing))needRedraw=true;else show(t,true)}}
 $('#sub').textContent=`${S.videos} videos · ${S.host}`;
 // are your answers in yet?
 const mj=S.jobs.match,matching=mj&&mj.running,ap=$('#apply');
 ap.innerHTML=matching?`<a href="#home" onclick="HJ.open='match'" class="pill busy" style="text-decoration:none" title="${esc(mj.last||'')}">⟳ applying your answers… ${mj.started?Math.max(1,Math.round((Date.now()/1000-mj.started)/60))+' min':''}</a>
   <span class="mut" style="font-size:13px">${esc((mj.last||'').slice(0,70))}</span>${S.pending?` <span class="mut" style="font-size:13px">· ${S.pending} newer answer${S.pending>1?'s':''} go in next</span>`:''}`:
  S.pending?`<span class="pill bad">${S.pending} answer${S.pending>1?'s':''} not applied yet</span> <a href="javascript:void 0" onclick="post('/api/run/match',{others:true}).then(()=>setTimeout(refresh,800))">Apply now</a>`:
  (typeof rematchTimer!=='undefined'&&rematchTimer&&rematchWanted===false&&Date.now()-(window.lastAnswer||0)<6000)?'<span class="pill busy">⟳ applying in a moment…</span>':
  '<span class="pill ok">✓ up to date</span>';
 homeSkeleton();
 const setH=(el,h)=>{if(el.dataset.h!==h){el.dataset.h=h;el.innerHTML=h}};   // only touch what changed: no jumping
 setH($('#hsetup'),S.setup.length?`<div class="card" style="border-color:var(--warn)"><b>Finish setting up</b><ul>${S.setup.map(x=>`<li>${esc(x[1])}</li>`).join('')}</ul><button class="go" onclick="show('settings')">Open Settings</button></div>`:'');
 setH($('#hprog'),`<b>Faces scanned</b>${bar(S.scanned,S.videos)}${S.scan_err?` <span class="warn">· ${S.scan_err} couldn't be read</span> <a href="#library" onclick="LIB.show='fail'">see which</a>`:''}
  <br><br><b>Transcribed</b>${bar(S.transcribed,S.videos)}${S.tr_err?` <span class="mut">· ${S.tr_err} with no audio</span>`:''}`);
 const running=Object.keys(S.jobs).filter(k=>S.jobs[k].running);
 setH($('#hbtns'),Object.entries(JOB).filter(([k])=>!['process','doctor','models','notify','reel'].includes(k)&&(k!=='plex'||S.plex)).map(([k,v])=>
  `<button class="go" ${running.includes(k)?'disabled':''} onclick="run('${k}')">${running.includes(k)?v+' (running…)':v}</button>`).join(''));
 // jobs: one steady table, running first then newest; one log viewer of fixed size below it
 const order=Object.keys(S.jobs).sort((a,b)=>(S.jobs[b].running-S.jobs[a].running)||(S.jobs[b].t-S.jobs[a].t));
 const now=Date.now()/1000,recent=order.filter(k=>S.jobs[k].running||now-S.jobs[k].t<86400),old=order.filter(k=>!recent.includes(k));
 const sums={};await Promise.all(recent.map(async j=>{const log=await (await fetch('/api/log/'+j)).text();sums[j]=jobSummary(j,log,S.jobs[j].running);if(j===HJ.open)HJ.log=log}));
 const when=j=>{const t=S.jobs[j].t,d=new Date(t*1000);return `<span title="${d.toLocaleString()}">${S.jobs[j].running?'running · last news '+ago(t):'finished '+ago(t)}</span>`};
 setH($('#hjobs'),recent.length?`<div class="card"><b>Activity</b> <span class="mut">(last 24 hours; click a row for its log)</span><table class="jtab" style="width:100%;margin-top:6px">${recent.map(j=>{const r=S.jobs[j].running;
  return `<tr class="click ${HJ.open===j?'on':''}" onclick="HJ.open=HJ.open==='${j}'?'':'${j}';refresh()"><td style="white-space:nowrap">${r?'<b style="color:var(--acc)">●</b>':'<span class="mut">✓</span>'} <b>${esc(JOB[j]||j)}</b></td>
   <td class="mut" style="white-space:nowrap">${when(j)}</td><td style="max-width:420px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(sums[j]||'')}">${esc(sums[j]||'')}</td>
   <td style="text-align:right;white-space:nowrap" onclick="event.stopPropagation()">${r?`<button class="go" style="background:var(--warn);padding:3px 10px" onclick="stopJob('${j}')">Stop</button>`:NEXT[j]?`<button class="go" style="padding:3px 10px" onclick="show('${NEXT[j][1]}')">Next: ${NEXT[j][0]} →</button>`:''}</td></tr>`}).join('')}</table>
  ${HJ.open&&recent.includes(HJ.open)?`<div class="bar2" style="margin-top:8px"><b>${esc(JOB[HJ.open]||HJ.open)} log</b><a href="/api/log/${HJ.open}" target="_blank" class="small" style="width:auto">open in a new tab</a></div><pre id="hjlog" style="height:300px;overflow:auto;margin:4px 0 0"></pre>`:''}</div>`:'<div class="card mut">Nothing has run in the last 24 hours.</div>');
 const pre=$('#hjlog');if(pre&&pre.textContent!==HJ.log){const atEnd=!pre.textContent||pre.scrollTop+pre.clientHeight>=pre.scrollHeight-20;pre.textContent=HJ.log;if(atEnd)pre.scrollTop=1e9}
 setH($('#hold'),old.length?`<details class="card"><summary class="mut">Older jobs (${old.length})</summary>${old.map(j=>
  `<p><b>${JOB[j]||j}</b> <span class="mut">finished ${new Date(S.jobs[j].t*1000).toLocaleString()}</span> <a href="/api/log/${j}" target="_blank">log</a></p>`).join('')}</details>`:'');
 const opts='<option value="">Everyone</option>'+S.people.map(p=>`<option>${esc(p.name)}</option>`).join('');
 if(!$('#spp').children.length)$('#spp').innerHTML=S.people.map(p=>`<span data-n="${esc(p.name)}">${esc(p.name)}</span>`).join('');
 {const el=$('#reels'),h=`<div class="card"><p>A highlight reel is every clip of one person, oldest first, in one video. While one plays, the bar under it says which video
  that clip is from: open the source, or say it isn't them. It's rebuilt by itself after your answers change its clips.</p>`+
  S.people.map(p=>`<button class="go" onclick="run('reel',{person:'${p.key}'}).then(()=>setTimeout(refresh,800))">Make ${esc(p.name)}'s reel</button>`).join('')+`</div>`+
  S.reels.map(r=>`<div class="card reel" data-key="${esc(r.replace(/\.mp4$/,''))}"><b>${esc(r)}</b> <span class="rstale mut"></span>
   <video controls preload="metadata" style="width:100%" src="/out/reels/${encodeURIComponent(r)}?v=${S.reelv&&S.reelv[r]||''}"></video>
   <div class="rnow bar2" style="min-height:2.4em;margin-top:6px"></div><details open><summary class="mut">All clips, by video</summary><div class="rclips"></div></details></div>`).join(''); if(el.dataset.h!==h){el.dataset.h=h;el.innerHTML=h;wireReels()}}
}
async function loadVideos(){const [sum,lib,dates,cat]=await Promise.all([csv('summary'),libData(),csv('dates'),csv('catalog')]);
 const CAT=Object.fromEntries(cat.map(c=>[c.file,c]));
 const D=Object.fromEntries(dates.map(d=>[d.file,d])),by={};for(const r of sum)(by[r.file]??=[]).push(r);
 const all=Object.keys(lib).filter(f=>lib[f].s===1&&!lib[f].d).map(f=>{const ps=(by[f]||[]).sort((a,b)=>b.seconds_on_screen-a.seconds_on_screen),d=D[f]||{};
  const c=CAT[f]||{};
  return {file:f,people:ps,seconds_on_screen:ps.reduce((a,r)=>a+ +r.seconds_on_screen,0),date:d.date||'',date_from:d.source||'',thumbnail:ps[0]&&ps[0].thumbnail,best_at:ps[0]&&ps[0].best_at,
   title:c.title||'',place:c.place||'',tags:c.tags||'',notes:c.notes||'',fav:c.favorite==='1'}});
 $('#videos').innerHTML=`<div class="card bar2"><select id="vp"><option value="">Anyone</option><option value="!">Nobody named yet</option><option value="★" ${pref('v.who','')==='★'?'selected':''}>★ Favorites</option>${S.people.map(p=>`<option ${pref('v.who','')===p.name?'selected':''}>${esc(p.name)}</option>`).join('')}</select>
  ${S.roots.length>1?`<select id="vf"><option value="*">All folders</option>${S.roots.map(r=>`<option value="${esc(r.label)}" ${pref('v.folder','*')===r.label?'selected':''}>${esc(r.name)}</option>`).join('')}</select>`:''}
  ${yearSel('vy','v.year',all)}${whenSel('vw','v.when')}${sortSel('vs','v.sort','recent',['unsure'])}<input id="vq" placeholder="search names and folders">
  <span id="vn" class="mut"></span></div><div id="vt"></div><div class="grid" id="vg"></div><div id="vb"></div>`;
 $('#vp').value=pref('v.who','');
 const draw=page=>{const p=$('#vp').value,per=24;
  const f=sortRows(all.filter(r=>(!p||(p==='!'?!r.people.length:p==='★'?r.fav:r.people.some(x=>x.person===p)))&&folderOk(r.file,$('#vf')?$('#vf').value:'*')&&yearOk(r,$('#vy').value)&&whenOk(r.file,$('#vw').value)&&textOk(r,$('#vq').value)),$('#vs').value);
  $('#vn').textContent=`${f.length} of ${all.length} processed videos`;
  $('#vg').innerHTML=f.slice((page-1)*per,page*per).map(vidCard).join('')||'<p class="mut">Nothing matches. Loosen a filter, or process some videos in Library.</p>';
  for(const el of [$('#vt'),$('#vb')])pager(el,f.length,per,page,draw)};
 wire({vp:'v.who',vy:'v.year',vw:'v.when',vs:'v.sort',vq:'v.q',vf:'v.folder'},draw);draw(1)}
// ---------------------------------------------------------------- one video: what you know about it
// share links
const shareURL=t=>(S.public_url||location.origin)+'/s/'+t;
async function drawShare(file){const el=$('#vsl');if(!el)return;const all=await (await fetch('/api/shares')).json(),mine=all.filter(x=>x.file===file&&x.off!=='1');
 el.innerHTML=mine.length?mine.map(x=>`<div class="bar2"><input readonly value="${esc(shareURL(x.token))}" style="flex:1;font-family:monospace;font-size:13px" onclick="this.select()">
   <button class="go" onclick="copyText(this.previousElementSibling,this)">Copy</button>
   <button class="go" style="background:var(--warn)" onclick="unshare('${x.token}').then(()=>drawShare('${esc(q1(file))}'))">Turn off</button></div>
   <p class="mut small">Made ${esc(x.created)} · opened ${x.views||0}× · downloaded ${x.downloads||0}×${x.last_used?' · last '+esc(x.last_used):''}</p>`).join('')
  :`<button class="go" onclick="post('/api/share',{file:'${esc(q1(file))}'}).then(()=>drawShare('${esc(q1(file))}'))">🔗 Make a share link</button>`+
   (S.public_url?'':' <span class="mut small">Set “Address for share links” in Settings so links work outside home.</span>')}
async function unshare(t){if(confirm('Turn this link off? Anyone who has it won\'t be able to open it any more.'))await post('/api/unshare',{token:t})}
async function loadShares(){const el=$('#shares');if(!el)return;const all=await (await fetch('/api/shares')).json();
 el.innerHTML=all.length?`<table class="jtab" style="width:100%">${all.map(x=>`<tr style="${x.off==='1'?'opacity:.5':''}"><td><a href="#videos/${encodeURIComponent(x.file)}">${esc(x.file)}</a></td>
  <td class="mut small">made ${esc(x.created)}<br>opened ${x.views||0}× · downloaded ${x.downloads||0}×</td>
  <td style="text-align:right">${x.off==='1'?'<span class="mut">off</span>':`<button class="go" style="padding:3px 10px" onclick="navigator.clipboard&&navigator.clipboard.writeText('${shareURL(x.token)}');this.textContent='Copied ✓'">Copy</button>
   <button class="go" style="background:var(--warn);padding:3px 10px" onclick="unshare('${x.token}').then(loadShares)">Turn off</button>`}</td></tr>`).join('')}</table>`:'<p class="mut">No links yet. Make one on any video\'s page.</p>'}
async function loadVideoPage(file){const box=$('#videos');box.innerHTML='<div class="card">Loading…</div>';
 const [v,sum,seg]=await Promise.all([(await fetch('/api/video?file='+encodeURIComponent(file))).json(),csv('summary'),csv('segments')]);
 const m=v.meta||{},f=esc(q1(file)),people=sum.filter(r=>r.file===file),segs=seg.filter(g=>g.file===file);
 const dt=v.date&&v.date.source!=='file time'?v.date.date:'';
 box.innerHTML=`<p><a href="#videos">‹ All videos</a></p>
 <div class="card"><div class="bar2"><button class="go" id="vfav" title="favourite" style="font-size:18px;padding:4px 12px">${m.favorite==='1'?'★':'☆'}</button>
  <input id="vtitle" value="${esc(m.title||'')}" placeholder="${esc(file.split('/').pop())} (give it a title)" style="flex:1;font-size:18px;font-weight:600">
  <button class="go" onclick="play('${f}',0,'${f}')">▶ Play</button></div>
  <p class="mut" style="margin:6px 0 0">${esc(file)} · ${(v.size/1e6).toFixed(0)} MB${v.duration?' · '+hms(v.duration):''}${v.faces?` · ${v.faces} faces seen`:' · not processed yet'}
   ${v.dup?` · <span class="warn">a duplicate of ${esc(v.dup)} (that copy is used)</span>`:''}${v.excluded?' · <span class="warn">marked “nobody we know”</span>':''}</p></div>
 <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(320px,1fr))">
  <div class="card"><b>What you know about it</b> <span class="mut small" style="width:auto" id="vsaved"></span>
   <div class="form" style="grid-template-columns:110px 1fr">
    <label>Date</label><input id="vdate" value="${esc(dt)}" placeholder="1998, 1998-07 or 1998-07-04">
    <label>Place</label><input id="vplace" value="${esc(m.place||'')}" placeholder="e.g. Grandma's house, Lake Tahoe">
    <label>Tags</label><input id="vtags" value="${esc(m.tags||'')}" placeholder="comma separated: christmas, birthday">
    <label>Notes</label><textarea id="vnotes" rows="5" style="font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)" placeholder="Anything worth remembering: who's behind the camera, that it's really Christmas 2004, that it belongs in another folder…">${esc(m.notes||'')}</textarea>
   </div><p class="mut small">Kept by facefind (catalog.csv), not in the video file, so it works on a read-only drive. It follows the video if the file is moved or renamed.</p></div>
  <div class="card"><b>Who's in it</b>${people.length?people.map(r=>`<div style="margin:8px 0"><b>${esc(r.person)}</b> <span class="mut">${fmt(+r.seconds_on_screen)} on screen</span>
    <div class="chips">${segs.filter(g=>g.person===r.person).map(g=>`<span onclick="play('${f}',${Math.max(0,secs(g.start)-1)},'${esc(r.person)} @ ${g.start}')">▶ ${g.start}</span>`).join('')}</div></div>`).join(''):
    `<p class="mut">${v.faces?'Nobody named yet. Faces from it are under People → Faces to name.':'Not processed yet.'}</p>`}
   <div class="bar2" style="margin-top:10px"><button class="go" style="background:var(--mut)" onclick="run('process',{only:['${f}'],rescan:${v.faces?'true':'false'}})">${v.faces?'Re-scan':'Process it'}</button>
    <button class="go" style="background:var(--mut)" onclick="post('/api/exclude',{files:['${f}'],on:${v.excluded?'false':'true'}}).then(()=>{rematchSoon();loadVideoPage('${f}')})">${v.excluded?'Look for people again':'Nobody we know is in it'}</button></div></div>
 </div>
 <div class="card"><b>Where it is</b>
  ${Object.entries(v.paths).map(([who,p])=>`<div class="bar2" style="margin-top:6px"><span class="mut" style="width:70px">${esc(who)}</span>
   <input readonly value="${esc(p)}" style="flex:1;font-family:monospace;font-size:13px" onclick="this.select()"><button class="go" onclick="copyText(this.previousElementSibling,this)">Copy</button></div>`).join('')}
  ${Object.keys(v.paths).length<2?'<p class="mut small">To also see the Windows or Mac path here, set how they see the share in Settings → Your videos.</p>':''}
  <p><a class="go" style="display:inline-block;text-decoration:none" href="/video/${enc(file)}?dl=1" download="${esc(file.split('/').pop())}">⬇ Download original (${(v.size/1e6).toFixed(0)} MB)</a></p></div>
 <div class="card" id="vshare"><b>Share with family</b>
  <p class="mut" style="margin:4px 0 8px">A permanent link to just this video: whoever has it can watch and download it (no password), nothing else. You can turn it off any time.</p>
  <div id="vsl"></div></div>
 <div class="card"><b>What was said</b>${v.transcript.length?`<input id="vtq" placeholder="find in the transcript" style="margin-left:10px">
   <div id="vtr" style="max-height:420px;overflow:auto;margin-top:8px">${v.transcript.map(x=>`<div class="click lrow" data-s="${esc(x.said.toLowerCase())}" onclick="play('${f}',${Math.max(0,x.t-1)},'${f} @ ${hms(x.t)}')"><span class="mut">${hms(x.t)}</span> ${esc(x.said)}</div>`).join('')}</div>`:
   '<p class="mut">No transcript yet.</p>'}</div>`;
 drawShare(file);
 const save=async(o)=>{const r=await post('/api/video',{file,...o});$('#vsaved').textContent=r.ok?'saved ✓':'';cache.catalog=undefined;setTimeout(()=>{const e=$('#vsaved');if(e)e.textContent=''},2500)};
 $('#vtitle').onchange=e=>save({title:e.target.value});$('#vplace').onchange=e=>save({place:e.target.value});
 $('#vtags').onchange=e=>save({tags:e.target.value});$('#vnotes').onchange=e=>save({notes:e.target.value});
 $('#vfav').onclick=e=>{const on=e.target.textContent!=='★';e.target.textContent=on?'★':'☆';save({favorite:on?'1':''})};
 $('#vdate').onchange=async e=>{const d=e.target.value.trim();if(!d)return;const r=await post('/api/date',{file,date:d});if(r.ok){$('#vsaved').textContent='saved ✓';cache.dates=undefined}};
 if($('#vtq'))$('#vtq').oninput=e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#vtr .lrow').forEach(x=>x.hidden=q&&!x.dataset.s.includes(q))}}
// copy works on plain http too (the clipboard API needs https, which a home server doesn't have)
function copyText(input,btn){input.select();let ok=false;try{ok=document.execCommand('copy')}catch(e){}
 if(!ok&&navigator.clipboard)navigator.clipboard.writeText(input.value).then(()=>{},()=>{});
 btn.textContent='Copied ✓';setTimeout(()=>btn.textContent='Copy',1500)}
function vidCard(r){const th=thumbOf(r),d=realDate(r),f=esc(q1(r.file)),parts=r.file.split('/'),name=parts.pop();
 return `<div class="card">${th?`<img loading="lazy" class="thumb" src="${th}" onclick="play('${f}',${secs(r.best_at)},'${f}')">`:
  `<div class="thumb noimg" style="aspect-ratio:4/3;cursor:pointer" onclick="play('${f}',0,'${f}')">▶ play</div>`}
  <a href="#videos/${encodeURIComponent(r.file)}" style="color:inherit;text-decoration:none" title="details: ${esc(r.file)}"><b>${r.fav?'★ ':''}${esc(r.title||name)}</b></a><br>
  <span class="mut">${r.title?esc(r.file):esc(parts.join('/'))||'&nbsp;'}</span><br>
  <span class="mut">${d||'no date'}${r.place?' · '+esc(r.place):''} · processed ${ago(procT(r.file))}</span>
  ${r.tags?`<div class="mut small">${r.tags.split(',').map(t=>'#'+esc(t.trim())).join(' ')}</div>`:''}
  <div class="chips">${r.people.map(x=>`<span onclick="play('${f}',${secs(x.best_at)},'${esc(x.person)} @ ${x.best_at}')">${esc(x.person)} ${fmt(+x.seconds_on_screen)}</span>`).join('')||
   '<span class="mut" style="border:0;cursor:default">nobody named yet — <a href="#people">name faces</a></span>'}</div></div>`}
// ---- output boxes: click one, then Ctrl-A (Cmd-A) selects just its text
document.addEventListener('keydown',e=>{const pre=document.activeElement;
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='a'&&pre&&pre.tagName==='PRE'){e.preventDefault();
  const r=document.createRange();r.selectNodeContents(pre);const sel=getSelection();sel.removeAllRanges();sel.addRange(r)}});
new MutationObserver(()=>document.querySelectorAll('pre:not([tabindex])').forEach(p=>{p.tabIndex=0;p.title='Click, then Ctrl-A (Cmd-A) to select it all'}))
 .observe(document.body,{childList:true,subtree:true});
// don't redraw Home under someone who is selecting or copying from it
const busyReading=()=>{const s=getSelection();return (s&&!s.isCollapsed&&$('#home').contains(s.anchorNode))||(document.activeElement&&document.activeElement.tagName==='PRE')};
// ---- anything that goes wrong in the page is sent to errors.log, for problem reports
const clog=o=>{try{navigator.sendBeacon?navigator.sendBeacon('/api/clientlog',JSON.stringify({...o,page:location.hash})):0}catch(e){}};
window.addEventListener('error',e=>{clog({error:String(e.message),at:`${e.filename}:${e.lineno}:${e.colno}`,stack:e.error&&e.error.stack});
 banner(`<b>Something on this page went wrong:</b> ${esc(String(e.message))}. It's been logged. <button class="go" onclick="location.reload()">Reload</button>`)});
window.addEventListener('unhandledrejection',e=>clog({error:'promise: '+String(e.reason&&e.reason.message||e.reason),stack:e.reason&&e.reason.stack}));
async function makeReport(btn){btn.disabled=true;btn.textContent='Writing…';const j=await post('/api/report');btn.disabled=false;btn.textContent='Make a problem report';
 if(j.ok){const a=document.createElement('a');a.href='/out/'+enc(j.file);a.download=j.file;document.body.appendChild(a);a.click();a.remove()}
 if(j.ok)btn.insertAdjacentHTML('afterend',` <a href="/out/${enc(j.file)}" download>Download ${esc(j.file)}</a> <span class="mut">— attach it when asking for help. Tokens and passwords are removed; file names and people's names are in it.</span>`)}
// ---- search. Words: all must appear; "or" between alternatives; "quoted phrase"; -word excludes.
function parseQ(q){return q.toLowerCase().split(/\s+or\s+/).map(alt=>{const t=[],x=[];
 for(const m of alt.matchAll(/(-?)"([^"]+)"|(-?)(\S+)/g)){const neg=m[1]||m[3],w=m[2]||m[4];if(w&&w!=='-')(neg?x:t).push(w)}
 return {t,x}}).filter(a=>a.t.length||a.x.length)}
const hit=(alts,said)=>{said=said.toLowerCase();return alts.some(a=>a.t.every(w=>said.includes(w))&&!a.x.some(w=>said.includes(w)))};
// intersect sorted interval lists: [[s,e],...]
function inter(A,B){const o=[];for(const [a0,a1] of A)for(const [b0,b1] of B){const s=Math.max(a0,b0),e=Math.min(a1,b1);if(s<e)o.push([s,e])}return o.sort((x,y)=>x[0]-y[0])}
const SLACK=2;   // seconds of leeway when matching a spoken line to who was on screen
const hms=t=>{t=Math.round(t);return `${Math.floor(t/3600)}:${String(Math.floor(t%3600/60)).padStart(2,'0')}:${String(t%60).padStart(2,'0')}`};
let searchSeq=0;
async function loadSearch(page){page=page||1;const seq=++searchSeq;
 const q=$('#sq').value.trim(),P=[...$('#spp').querySelectorAll('.on')].map(x=>x.dataset.n),mode=$('#sm').value;
 $('#sm').style.display=P.length>1?'':'none';
 if(!q&&!P.length){$('#sn').textContent='type words, pick people, or both';$('#st').innerHTML='';for(const el of [$('#stp'),$('#sbp')])el.innerHTML='';return}
 $('#sn').textContent='searching…';
 const r=await (await fetch(`/api/search?q=${encodeURIComponent(q)}&p=${encodeURIComponent(P.join('|'))}&mode=${mode}&sort=${$('#ss').value}&page=${page}`)).json();
 if(seq!==searchSeq)return;   // a newer search was typed meanwhile
 $('#sn').textContent=!r.indexed?'— run Build index first':`${r.total} matches`+(r.videos>1?` in ${r.videos} videos`:'');
 const what=m=>m.kind==='speech'?'“'+esc(m.said)+'”':m.kind==='together'?`<b>${m.who.map(esc).join(' + ')}</b> together for ${m.secs}s`:
  m.kind==='video'?m.who.map((p,i)=>`<b>${esc(p)}</b> ${m.counts[i]}×`).join(' · '):`<b>${esc(m.who[0])}</b> on screen until ${hms(m.until)}`;
 $('#st').innerHTML='<tr><th>File</th><th>When</th><th>What</th></tr>'+r.rows.map(m=>
  `<tr class="click" onclick="play('${esc(q1(m.file))}',${Math.max(0,m.t-2)},'${esc(m.file)} @ ${hms(m.t)}')"><td>${esc(m.file)}</td><td>${hms(m.t)}</td><td>${what(m)}</td></tr>`).join('');
 for(const el of [$('#stp'),$('#sbp')])pager(el,r.total,100,page,p=>loadSearch(p))}
let searchTimer=null;const searchSoon=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>loadSearch(1),250)};
$('#spp').onclick=e=>{if(e.target.dataset.n){e.target.classList.toggle('on');loadSearch(1)}};
$('#sm').onchange=()=>loadSearch(1);$('#ss').value=pref('s.sort','name');$('#ss').onchange=()=>{setPref('s.sort',$('#ss').value);loadSearch(1)};
$('#sq').oninput=searchSoon;
const ready=refresh();let refreshing=false;   // one status check at a time; never pile them up on a slow Tigger
setInterval(()=>{if(refreshing||busyReading())return;refreshing=true;refresh().catch(()=>{}).finally(()=>{refreshing=false})},5000);
window.onhashchange=()=>show(location.hash.slice(1)||'home');
ready.then(()=>show(location.hash.slice(1)||'home')).catch(()=>{});
</script></body></html>"""

# ======================================================================= problem report


SECRET_KEYS = {"token", "smtp_password", "smtp_user", "ntfy", "email_to", "email_from"}


def git_version(d):
    """Which commit this is, read from .git directly (no git program needed)."""
    try:
        g = Path(d) / ".git"
        head = (g / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            f = g / ref
            if f.exists():
                return f"{ref.split('/')[-1]} {f.read_text().strip()[:9]}"
            for line in (g / "packed-refs").read_text().splitlines():
                if line.endswith(" " + ref):
                    return f"{ref.split('/')[-1]} {line[:9]}"
        return head[:9]
    except OSError:
        return "unknown version"


def make_report(cfg, path=None):
    """One text file with everything needed to diagnose a problem. Secrets are removed;
    video file names and people's names are left in, because they're needed to diagnose."""
    import contextlib
    import io
    out = []
    add = lambda title, body: out.append(f"\n===== {title} =====\n{str(body).rstrip()}\n")

    def tail(f, n):
        try:
            return "".join(Path(f).read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
        except OSError:
            return "(none)"

    def cmd_out(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:
            return f"({e})"
    me = Path(__file__).resolve()
    ver = git_version(me.parent)
    out.append(f"facefind problem report  {time.strftime('%Y-%m-%d %H:%M:%S')}  host {HOST}\n"
               f"Secrets (tokens, passwords, notification address) are removed.\n")
    bi = cv2.getBuildInformation()
    add("versions", f"facefind {ver}\npython {sys.version.split()[0]} on {" ".join(os.uname()[i] for i in (0, 2, 4)) if hasattr(os, "uname") else sys.platform}\n"
        f"opencv {cv2.__version__} numpy {np.__version__}  cpus {os.cpu_count()}\n"
        + "\n".join(l.strip() for l in bi.splitlines() if re.search(r"Parallel framework|DNN|Platform:", l)) +
        f"\nffmpeg: {cmd_out(['ffmpeg', '-version']).splitlines()[0] if shutil.which('ffmpeg') else 'NOT FOUND'}"
        f"\nwhisper: {shutil.which(cfg.tr.get('whisper', 'whisper-cli')) or cfg.tr.get('whisper', 'whisper-cli') + ' (not on PATH)'}")
    try:
        du = shutil.disk_usage(cfg.out)
        add("disk", f"out/: {du.free / 1e9:.1f} GB free of {du.total / 1e9:.0f} GB")
    except OSError:
        pass
    txt = cfg.path.read_text(encoding="utf-8")
    txt = re.sub(rf"^(\s*({'|'.join(SECRET_KEYS)})\s*=\s*).*$", r"\1(removed)", txt, flags=re.M)
    add("config", "\n".join(l for l in txt.splitlines() if l.strip() and not l.lstrip().startswith("#")))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cmd_doctor(cfg, None)
            cmd_status(cfg, None)
        except BaseException as e:
            print(f"(check stopped: {e})")
    add("setup check and status", buf.getvalue())
    for f, title in ((cfg.faces_dir, "videos that couldn't be scanned"),
                     (cfg.subs_dir, "videos that couldn't be transcribed")):
        errs = sorted(f.rglob("*.err"), key=lambda x: -x.stat().st_mtime) if f.exists() else []
        locks = list(f.rglob("*.lock")) if f.exists() else []
        body = f"{len(errs)} total (newest 25 shown); {len(locks)} lock files\n"
        for e in errs[:25]:
            body += f"\n--- {e.relative_to(f).as_posix()}\n{tail(e, 25)}"
        add(title, body)
    add("errors.log (last 300 lines)", tail(cfg.out / "errors.log", 300))
    add("facefind.log (last 300 lines)", tail(cfg.out / "facefind.log", 300))
    ui = cfg.out / "ui_logs"
    for f in sorted(ui.glob("*.log"), key=lambda x: -x.stat().st_mtime)[:6] if ui.exists() else []:
        add(f"web page job: {f.stem} (last 80 lines)", tail(f, 80))
    rep = "".join(out)
    for v in [cfg.plex.get("token"), cfg.notify.get("smtp_password"), cfg.notify.get("ntfy")]:
        if v:
            rep = rep.replace(str(v), "(removed)")   # in case a secret turned up in a log
    path = path or cfg.out / f"problem-report-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    Path(path).write_text(rep, encoding="utf-8")
    return path


# ======================================================================= share links

SHARE_COLS = ["token", "file", "created", "note", "off", "views", "downloads", "last_used"]
SHARE_LOCK = __import__("threading").Lock()


def read_dates_row(cfg, file):
    f = cfg.out / "dates.csv"
    if f.exists():
        for x in csv.DictReader(open(f, encoding="utf-8")):
            if x["file"] == file and x.get("source") != "file time":
                return x["date"]
    return ""


def read_shares(cfg):
    f = cfg.out / "shares.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def write_shares(cfg, rows):
    write_csv(cfg.out / "shares.csv", SHARE_COLS, [[r.get(k, "") for k in SHARE_COLS] for r in rows])


def share_link(cfg, file, note=""):
    """A permanent, unguessable link to one video (the same one again if it's already shared)."""
    import secrets
    with SHARE_LOCK:
        rows = read_shares(cfg)
        for r in rows:
            if r["file"] == file and r.get("off") != "1":
                return r["token"]
        tok = secrets.token_urlsafe(18)   # 144 random bits: can't be guessed
        rows.append(dict(token=tok, file=file, created=time.strftime("%Y-%m-%d %H:%M"), note=note,
                         off="", views=0, downloads=0, last_used=""))
        write_shares(cfg, rows)
        return tok


def share_lookup(cfg, token, count=None):
    """The video behind a live link (None if unknown or turned off); count = 'views' / 'downloads'."""
    import hmac
    with SHARE_LOCK:
        rows = read_shares(cfg)
        hit = next((r for r in rows if hmac.compare_digest(r["token"], token or "")), None)
        if not hit or hit.get("off") == "1":
            return None
        if count:
            hit[count] = str(int(hit.get(count) or 0) + 1)
            hit["last_used"] = time.strftime("%Y-%m-%d %H:%M")
            write_shares(cfg, rows)
        return hit


SHARE_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{title}</title><style>body{{font:16px system-ui,sans-serif;background:#f6f5f1;color:#222;
margin:0;padding:16px}}@media(prefers-color-scheme:dark){{body{{background:#1c1c1c;color:#eee}}}}main{{max-width:960px;margin:auto}}
video{{width:100%;border-radius:10px;background:#000}}a.b{{display:inline-block;background:#2e6e5e;color:#fff;padding:12px 18px;
border-radius:10px;text-decoration:none;margin-top:12px}}.m{{opacity:.7}}</style></head><body><main>
<h2 style="margin:4px 0 2px">{title}</h2><div class="m">{sub}</div>
<video controls preload="metadata" playsinline src="/s/{token}/v" onerror="document.getElementById('n').hidden=false"></video>
<p id="n" class="m" hidden>This browser can't play it here; download it and open it with your video player.</p>
<a class="b" href="/s/{token}/v?dl=1">⬇ Download ({mb} MB)</a></main></body></html>"""


# ======================================================================= login

def auth_file(cfg):
    """The password lives next to the config, never in it (the page can show the config)."""
    return cfg.path.with_name("facefind.auth")


def read_auth(cfg):
    """None = no password set. A password file that exists but can't be read locks the page (never opens it)."""
    f = auth_file(cfg)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError) as e:
        console(f"can't read {f} ({e}): the page stays locked. Fix its owner: chown <facefind user> {f}")
        return {"locked": True}


def set_password(cfg, pw):
    """Store a salted PBKDF2 hash and a fresh session secret (so every old login ends)."""
    import hashlib
    import secrets
    if len(pw) < 8:
        raise ValueError("use at least 8 characters")
    salt = secrets.token_bytes(16)
    data = {"algo": "pbkdf2_sha256", "iter": 600000, "salt": salt.hex(),
            "hash": hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 600000).hex(),
            "secret": secrets.token_hex(32)}
    f = auth_file(cfg)
    tmp = f.with_name(f.name + ".part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, f)
    try:   # set as root for a facefind that runs as someone else: give it to them
        st = cfg.path.stat()
        if os.geteuid() == 0 and st.st_uid != 0:
            os.chown(f, st.st_uid, st.st_gid)
    except (OSError, AttributeError):
        pass


def check_password(auth, pw):
    import hashlib
    import hmac
    if auth.get("locked"):
        return False
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(auth["salt"]), int(auth["iter"]))
    return hmac.compare_digest(h.hex(), auth["hash"])


def make_session(auth, days=30):
    import hashlib
    import hmac
    exp = str(int(time.time()) + days * 86400)
    return exp + "." + hmac.new(bytes.fromhex(auth["secret"]), exp.encode(), hashlib.sha256).hexdigest()


def session_ok(auth, token):
    import hashlib
    import hmac
    if auth.get("locked"):
        return False
    try:
        exp, sig = (token or "").split(".", 1)
        good = hmac.new(bytes.fromhex(auth["secret"]), exp.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and int(exp) > time.time()
    except (ValueError, KeyError):
        return False


def cmd_password(cfg, a):
    """Set (or remove) the password for the web page."""
    if a.remove:
        auth_file(cfg).unlink(missing_ok=True)
        print("Password removed: the page is open to anyone who can reach it.")
        return
    import getpass
    pw = getpass.getpass("New password for the facefind page: ")
    if pw != getpass.getpass("Again: "):
        sys.exit("They don't match; nothing changed.")
    try:
        set_password(cfg, pw)
    except ValueError as e:
        sys.exit(str(e))
    print(f"Saved (as a salted hash) in {auth_file(cfg)}. Everyone has to log in again.")


LOGIN_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>facefind: log in</title><style>body{font:16px system-ui,sans-serif;background:#f6f5f1;color:#222;display:grid;place-items:center;
min-height:90vh;margin:0}@media(prefers-color-scheme:dark){body{background:#1c1c1c;color:#eee}input{background:#2a2a2a;color:#eee}}
form{display:grid;gap:12px;width:min(320px,90vw)}input,button{font:inherit;padding:10px;border-radius:8px;border:1px solid #8886}
button{background:#2e6e5e;color:#fff;border:0;cursor:pointer}#m{color:#c0392b;min-height:1.2em}</style></head><body>
<form id="f"><h2 style="margin:0">facefind</h2><input type="password" id="p" placeholder="Password" autofocus autocomplete="current-password">
<button>Log in</button><div id="m"></div></form><script>
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const r=await fetch('/api/login',{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify({password:document.getElementById('p').value})});
const j=await r.json().catch(()=>({}));if(j.ok){location.href='/'+(new URLSearchParams(location.search).get('next')||location.hash||'')}
else{document.getElementById('m').textContent=j.error||'Wrong password';document.getElementById('p').select()}}</script></body></html>"""


def cmd_report(cfg, a):
    f = make_report(cfg)
    print(f"Wrote {f} ({f.stat().st_size // 1024} KB).\nAttach it when you ask for help. Tokens and passwords are "
          "removed; video file names and people's names are in it.")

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
        "--whisper", nargs="?", const="small.en", choices=list(WHISPER_SIZES),
        help="also get a whisper model for transcripts (small.en; base.en is ~3x faster)")
    cmd("doctor", "check that everything is set up, and say how to fix what isn't")
    cmd("status", "show how far along everything is")
    cmd("refs", "pull reference photos from a Google Takeout").add_argument(
        "--force", action="store_true", help="redo Takeout refs")
    ONLY = dict(action="append", metavar="PATH",
                help="just this video or folder (absolute, or inside `videos`); can repeat")
    p = cmd("scan", "SLOW: find every face in every video (run once, resumable)")
    p.add_argument("--only", **ONLY)
    p.add_argument("--limit", type=int, default=0, help="only do N videos (test run)")
    p.add_argument("--retry-errors", action="store_true", help="retry videos that failed")
    p.add_argument("--rescan", action="store_true", help="scan --only videos again (e.g. after making it more sensitive)")
    p = cmd("match", "FAST: who is in which video -> spreadsheets")
    p.add_argument("--redo-thumbs", action="store_true", help="regenerate thumbnails")
    p.add_argument("--then-others", action="store_true", help="then refresh 'Faces to name'")
    p = cmd("transcribe", "SLOW: whisper.cpp subtitles for every video")
    p.add_argument("--only", **ONLY)
    p.add_argument("--limit", type=int, default=0, help="only do N videos (test run)")
    p.add_argument("--retry-errors", action="store_true", help="retry videos that failed")
    cmd("index", "one master spreadsheet: who's on screen + what was said")
    p = cmd("others", "who else is in here? group the faces that don't match anyone")
    p.add_argument("--only", **ONLY)
    p.add_argument("--top", type=int, default=40, help="how many groups to show (40)")
    p.add_argument("--min-videos", type=int, default=None,
                   help="only people in at least this many videos (3; 1 with --only)")
    cmd("plex", "add a Plex collection per person (Dad, Rory...) to each video").add_argument(
        "--dry-run", action="store_true", help="show what would change, change nothing")
    p = cmd("process", "do everything for some videos: faces, who's who, new faces to name, transcript")
    p.add_argument("--only", **ONLY)
    p.add_argument("--rescan", action="store_true", help="scan them again from scratch")
    cmd("thumbs", "cut the Review face pictures ahead of time (match starts this by itself)")
    cmd("reels", "rebuild highlight reels whose clips changed (match starts this by itself)")
    cmd("report", "write a problem report (one text file to attach when asking for help)")
    p = cmd("password", "set the password for the web page (needed before it's reachable from outside)")
    p.add_argument("--remove", action="store_true", help="remove the password")
    cmd("notify", "send a test notification (see [notify] in the config)")
    p = cmd("run", "do everything that still needs doing: scan, match, transcribe, index")
    p.add_argument("--only", **ONLY)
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
    import signal

    def _stop(*_):   # `service facefind stop` / kill: stop as tidily as Ctrl-C does
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _stop)
    except (ValueError, OSError):
        pass
    if not a.command:
        ap.print_help()
        print("\nNew here? Start with:  python3 facefind.py init")
        return
    if a.command == "init":
        return cmd_init(a)
    if a.command == "ui" and not Path(a.config).exists():
        print(f"No {a.config} yet, so I'm making one. Set it up in the page's Settings tab.")
        shutil.copyfile(Path(__file__).with_name("facefind.example.toml"), a.config)
        for k in tomllib.loads(Path(a.config).read_text(encoding="utf-8")).get("people", {}):
            config_remove_person(a.config, k)   # start with nobody; add people in the page
    drop_root(a.config)
    a.config = os.path.abspath(a.config)
    cfg = Cfg(a.config)
    set_only(cfg, getattr(a, "only", None))
    cfg.out.mkdir(parents=True, exist_ok=True)
    install_wall(cfg)
    if a.command not in ("ui", "status", "doctor", "report"):
        sys.stdout = Tee(sys.stdout, cfg.out / "facefind.log", f"[{a.command}] ")
        sys.stderr = Tee(sys.stderr, cfg.out / "facefind.log", f"[{a.command}!] ")
    {"refs": cmd_refs, "scan": cmd_scan, "match": cmd_match, "transcribe": cmd_transcribe,
     "index": cmd_index, "models": cmd_models, "doctor": cmd_doctor, "status": cmd_status,
     "reel": cmd_reel, "plex": cmd_plex, "others": cmd_others, "report": cmd_report, "password": cmd_password, "thumbs": cmd_thumbs, "reels": cmd_reels, "process": cmd_process,
     "notify": lambda cfg, a: print("Sent." if notify(cfg, "test", "Notifications work.")
                                   else "Nothing sent. Set up [notify] in the config first."), "run": cmd_run, "ui": cmd_ui}[a.command](cfg, a)


if __name__ == "__main__":
    # Some OpenCV builds (FreeBSD's, with OpenCL/Vulkan) leave threads behind that keep the process
    # alive after it's done, so the page shows "running" forever. Finish, flush, and really exit.
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            code = 1
        else:
            code = e.code or 0
    except KeyboardInterrupt:
        code = 130
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
    os._exit(code)
