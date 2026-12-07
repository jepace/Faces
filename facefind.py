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
        self.workers = int(s.get("workers", min(2, os.cpu_count() or 1)))   # 2: Tigger runs Plex and more too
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
        self.backup = c.get("backup", {})
        self.notify = c.get("notify", {})
        self.tr = c.get("transcribe", {})
        if self.tr.get("model"):
            self.tr["model"] = str(P(self.tr["model"]))
        self.faces_dir = self.out / "faces"
        self.subs_dir = self.out / "transcripts"
        WRITABLE.extend(Path(x).resolve() for x in [self.out, self.models, self.tmp,
                                                    self.backup.get("dir") or path.resolve().parent / "backups",
                                                    *(p["refs"] for p in self.people.values())])
        cp = path.resolve()   # the config and the password file, and their atomic-write temp files
        WRITE_FILES.update({cp, cp.with_name(cp.name + ".part"), cp.with_name("facefind.auth"),
                            cp.with_name("facefind.auth.part")})
        READABLE.extend(Path(x).resolve() for x in [cp.parent, *(root for _, root in self.roots)])
        for x in [cp.parent, *(root for _, root in self.roots), self.out, self.models, self.tmp,
                  self.backup.get("dir") or cp.parent / "backups",
                  *(p["refs"] for p in self.people.values())]:   # facefind's own areas: no symlinks inside them
            USER_ROOTS.add((os.path.normpath(os.path.abspath(str(x))), os.path.realpath(str(x))))
        self.wall = bool(c.get("security", {}).get("wall", True))
        self.allow_hosts = [str(h).lower() for h in c.get("security", {}).get("allow_hosts", [])]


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


def check_timezone(tz):
    """'America/Los_Angeles' style names only (or empty = Tigger's own clock setting)."""
    tz = tz.strip()
    if tz and not (re.fullmatch(r"[A-Za-z_]+(/[A-Za-z0-9_+-]+){0,2}", tz)
                   and any(Path(d, tz).is_file() for d in ("/usr/share/zoneinfo", "/usr/lib/zoneinfo"))):
        raise ValueError(f"unknown time zone {tz!r}: use a name like America/Los_Angeles")
    return tz


def use_timezone(tz):
    """Every time facefind writes or shows is local time; [ui] timezone says whose (jobs inherit TZ)."""
    if tz:
        os.environ["TZ"] = tz
    if hasattr(time, "tzset"):
        time.tzset()


class Stamp:
    """Job logs: put the local time in front of every line, so you can tell when each step happened."""
    def __init__(self, stream):
        self.stream, self.bol = stream, True

    def write(self, s):
        out = []
        for part in s.splitlines(keepends=True):
            if self.bol and part.strip():
                out.append(time.strftime("%H:%M:%S  "))
            out.append(part)
            self.bol = part.endswith("\n")
        return self.stream.write("".join(out))

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False

    def __getattr__(self, k):
        return getattr(self.stream, k)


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


def console(msg, info=False):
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
        print(f"{time.strftime('%H:%M:%S')}  {'' if info else '! '}{msg}{more}"
              + ("" if info else "  — details in out/errors.log"), file=sys.stderr, flush=True)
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


def eta_str(left, now=None):
    """'9:14:24 (done ~02:30)': time left plus the local clock time it should finish
    (with the weekday when that isn't today)."""
    now = time.time() if now is None else now
    end, today = time.localtime(now + left), time.localtime(now)
    when = time.strftime("%H:%M" if end[:3] == today[:3] else "%a %H:%M", end)
    return f"{fmt_t(left)} (done ~{when})"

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
_WALL = {"on": False, "progs": set(), "hosts": set(), "ips": set()}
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
    if raw.startswith("<") and raw.endswith(">"):   # '<unknown>', '<string>': Python's names for no file at all
        return None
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


# Where facefind may connect: the hosts in your config (Plex, ntfy, SMTP, [security] allow_hosts), the model
# downloads, and this machine. Nothing else: no code path can send your faces or videos anywhere you didn't name.
MODEL_HOSTS = ("githubusercontent.com", "github.com", "huggingface.co", "hf.co")
_NET = __import__("threading").local()


def net_hosts(cfg):
    import urllib.parse
    hs = {"localhost"}
    for u in (cfg.plex.get("url", ""), cfg.notify.get("ntfy", "")):
        h = urllib.parse.urlsplit(str(u)).hostname if u else None
        if h:
            hs.add(h.lower())
    if cfg.notify.get("smtp_host"):
        hs.add(str(cfg.notify["smtp_host"]).lower())
    for v in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):   # a proxy you set up yourself
        h = urllib.parse.urlsplit(os.environ.get(v, "")).hostname
        if h:
            hs.add(h.lower())
    return hs | set(cfg.allow_hosts)


def _host_ok(h):
    h = str(h).lower().rstrip(".")
    return h in _WALL["hosts"] or any(h == d or h.endswith("." + d) for d in MODEL_HOSTS) or _local_ip(h)


def _local_ip(ip):
    import ipaddress
    try:
        return ipaddress.ip_address(str(ip).split("%")[0]).is_loopback
    except ValueError:
        return False


def _wall_net(event, args):
    if event == "socket.getaddrinfo":
        host = args[0]
        if host is None or getattr(_NET, "busy", False):
            return
        host = os.fsdecode(host) if isinstance(host, bytes) else str(host)
        if not _host_ok(host):
            _wall_say(f"connecting to {host} (not in your config; add it to [security] allow_hosts if you mean it)")
        _NET.busy = True   # learn its addresses, so the connect that follows is recognised
        try:
            import socket as _s
            for *_, sa in _s.getaddrinfo(host, args[1] if len(args) > 1 else None):
                _WALL["ips"].add(str(sa[0]))
        except OSError:
            pass
        finally:
            _NET.busy = False
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        addr = args[1] if len(args) > 1 else None
        if isinstance(addr, (tuple, list)) and addr:
            ip = str(addr[0])
            if not (_local_ip(ip) or ip in _WALL["ips"] or _host_ok(ip)):
                _wall_say(f"connecting to {ip}")
        elif addr is not None and not isinstance(addr, (tuple, list)):
            _wall_say(f"connecting to {addr!r}")   # a local (unix) socket: facefind never needs one


def _wall(event, args):
    if not _WALL["on"]:
        return
    if event.startswith("socket."):
        return _wall_net(event, args)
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
    _WALL["hosts"], _WALL["ips"] = net_hosts(cfg), set()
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
                          f"  | {media / max(el, 1):.0f}x realtime, ETA {eta_str(el / n * (len(todo) - n))}")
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

    def consistent(self, have, sample=300):
        """Do the flat files still line up with the .npz files (the source of truth)? Checks the first and last
        face of up to `sample` videos spread over the library, and the files' lengths."""
        n = self.meta["n"]
        for k, (dt, w) in self.FIELDS.items():
            f = self._path(k)
            if n and (not f.exists() or f.stat().st_size < n * w * np.dtype(dt).itemsize):
                return False
        names = sorted(r for r in self.meta["videos"] if r in have and self.meta["videos"][r]["n"])
        for r in names[::max(1, len(names) // sample)]:
            try:
                d, g = np.load(have[r][0]), self.get(r)
                box = np.asarray(d["box"], np.float32).reshape(-1, 4)
                if len(box) != len(g["box"]) or not (np.allclose(box[[0, -1]], g["box"][[0, -1]]) and
                                                      np.allclose(np.asarray(d["emb"], np.float16).reshape(-1, 128)[[0, -1]],
                                                                  g["emb"][[0, -1]])):
                    return False
            except Exception:
                return False
        return True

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
            if db.meta.get("tfix") != 1 or (db.meta.get("checked") != 2 and not db.consistent(have)):
                # older databases hold times half an interval early, or an interrupted update left the files
                # out of step (fingerprints paired with the wrong faces' boxes): rebuild from the .npz files
                if not quiet or len(have) > 200:
                    print("  Rebuilding the face database from the scan files (one time)...", flush=True)
                gone, new = list(vids), list(have)
                vids = {}
                db.meta.update(n=0, gen=db.meta["gen"] + 1, tfix=1)
            first_check = db.meta.get("checked") != 2
            db.meta["checked"] = 2
            if not gone and not new:
                if first_check:   # remember that it's been checked
                    tmp = db.dir / "meta.json.part"
                    tmp.write_text(json.dumps(db.meta))
                    os.replace(tmp, db.dir / "meta.json")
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
            fhs = {}
            for k, (dt, w) in FaceDB.FIELDS.items():
                # exactly as long as the database says: whatever an interrupted update left behind is cut off,
                # so new faces start where the database thinks they do
                f = db._path(k, gen)
                fh = open(f, "r+b" if f.exists() else "w+b")
                fh.truncate(n * w * np.dtype(dt).itemsize)
                fh.seek(0, os.SEEK_END)
                fhs[k] = fh
            try:
                for i, r in enumerate(sorted(new)):
                    if len(new) > 200 and i and i % 250 == 0:
                        print(f"  face database: {i} of {len(new)} videos added", flush=True)
                    try:   # read everything first, check it fits together, then write: never half a video
                        d = np.load(have[r][0])
                        emb = np.asarray(d["emb"], np.float16).reshape(-1, 128)
                        t = np.asarray(d["t"], np.float32)
                        if "tmid" not in d.files:   # scanned before the time fix
                            t = t + np.float32(d["interval"]) / 2
                        box = np.asarray(d["box"], np.float32).reshape(-1, 4)
                        sc = np.asarray(d["score"], np.float16).reshape(-1)
                        info = dict(duration=float(d["duration"]), interval=float(d["interval"]),
                                    wh=[int(x) for x in d["frame_wh"]])
                        k = len(t)
                        if not (len(emb) == len(box) == len(sc) == k):
                            raise ValueError(f"face lists of different lengths in {have[r][0]}")
                    except Exception:
                        log_error(cfg, "face database", r)
                        continue
                    fhs["emb"].write(emb.tobytes())
                    fhs["t"].write(t.tobytes())
                    fhs["box"].write(box.tobytes())
                    fhs["score"].write(sc.tobytes())
                    vids[r] = dict(start=n, n=k, mtime=have[r][1], **info)
                    n += k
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
    print(f"  {len(refs)} people, {n} photos/named faces" + (f" (fewest: {few_txt}; ✓ answers are added below)" if len(refs) > 3 else ""))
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
    for name in ("corrections.csv", "excluded.csv", "expected.csv", "dates.csv", "review_later.csv", "unused_refs.csv",
                 "catalog.csv", "shares.csv", "scores.csv", "summary.csv", "segments.csv", "hits.csv", "index.csv"):
        fix_file_col(o / name)
    fix_file_col(o / "dup_choices.csv", cols=("a", "b"))
    fix_file_col(o / "family.csv", cols=("id",))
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


EXPECT_EASE = 0.06   # how much easier it is to be found in a video where you said they are


def expected(cfg):
    """'X is in this video somewhere' (video page): {file: {person key}}. match accepts weaker matches for
    them in that video only, so a face in the dark or at the back still turns up as a guess to check."""
    f = cfg.out / "expected.csv"
    out = {}
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["file"], set()).add(r["person"])
    return out


def set_expected(cfg, file, key, on):
    cur = {(f, k) for f, ks in expected(cfg).items() for k in ks}
    cur = (cur | {(file, key)}) if on else (cur - {(file, key)})
    write_csv(cfg.out / "expected.csv", ["file", "person"], sorted(cur))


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

    @staticmethod
    def union(iv):
        out = []
        for a, b in sorted(iv):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out

    @staticmethod
    def minus(iv, cut):
        """iv with the parts inside `cut` removed (both lists of (a, b))."""
        for c0, c1 in cut:
            iv = [x for a, b in iv for x in ((a, min(b, c0)), (max(a, c1), b)) if x[1] - x[0] > 0.5]
        return iv

    def search(self, cfg, q, people, mode, order, dates, proc, anyof=(), without=()):
        """people: all of them; anyof: at least one of these too (Gale and (Rory or Erin or Gavin));
        without: none of these (on screen at that moment; in 'same video', anywhere in the video)."""
        self.load(cfg)
        alts = self.parse(q)
        hit = lambda said: any(all(w in said for w in t) and not any(w in said for w in x) for t, x in alts)
        out = []
        anyof = [p for p in anyof if p not in people]
        without = [p for p in without if p not in people and p not in anyof]
        seg = self.seg
        if anyof:   # 'one of them' acts as one more person: on screen whenever any of them is
            seg = {}
            for f, d in self.seg.items():
                got = [p for p in anyof if p in d]
                seg[f] = dict(d, **({"\x00any": self.union([x for p in got for x in d[p]])} if got else {}))
            if mode == "any":
                people = people + anyof
            else:
                people = people + ["\x00any"]
        if people:
            files = [f for f, d in seg.items() if all(p in d for p in people)]
            if without and mode == "video":
                files = [f for f in files if not any(p in seg[f] for p in without)]
            if mode == "any":
                for f, d in seg.items():
                    for p in people:
                        for a, b in d.get(p, []):
                            out.append(dict(file=f, t=a, kind="seen", who=[p], until=b, iv=[(a, b)]))
            elif mode == "video" or (len(people) == 1 and not without):
                for f in files:
                    first = min(seg[f][p][0][0] for p in people)
                    out.append(dict(file=f, t=first, kind="video", who=people,
                                    counts=[len(seg[f][p]) for p in people],
                                    iv=seg[f][people[0]] if len(people) == 1 else [(0, 1e9)]))
            else:
                for f in files:
                    iv = seg[f][people[0]]
                    for p in people[1:]:
                        iv = sorted((max(a0, b0), min(a1, b1)) for a0, a1 in iv for b0, b1 in seg[f][p]
                                    if max(a0, b0) < min(a1, b1))
                    iv = self.minus(iv, [x for p in without for x in seg[f].get(p, [])])
                    out += [dict(file=f, t=a, kind="together", who=people, secs=round(b - a), iv=[(a, b)])
                            for a, b in iv]
            if without and mode == "any":
                out = [m for m in out if not self.minus(m["iv"], [x for p in without
                                                                   for x in seg[m["file"]].get(p, [])]) == []]
            if anyof:   # say which of 'one of them' it was
                for m in out:
                    if "\x00any" in m["who"]:
                        a, b = min(x for x, _ in m["iv"]), max(y for _, y in m["iv"])
                        got = [p for p in anyof if any(x < b and y > a for x, y in seg[m["file"]].get(p, []))]
                        i = m["who"].index("\x00any")
                        m["who"] = m["who"][:i] + got + m["who"][i + 1:]
                        if "counts" in m:
                            m["counts"] = m["counts"][:i] + [len(seg[m["file"]][p]) for p in got] + m["counts"][i + 1:]
                        m["anyof"] = got
            if alts:   # words too: lines said during those moments
                by = {}
                for m in out:
                    by.setdefault(m["file"], []).extend(m["iv"])
                out = [dict(file=f, t=a, end=b, kind="speech", said=said) for f, a, b, _, said, low in self.speech
                       if f in by and hit(low) and any(a <= y + 2 and b >= x - 2 for x, y in by[f])]
        elif alts:
            out = [dict(file=f, t=a, end=b, kind="speech", said=said) for f, a, b, _, said, low in self.speech
                   if hit(low)]
        for m in out:   # where each moment ends (so a reel can be cut from any search)
            iv = m.pop("iv", None)
            m.setdefault("end", m.get("until") or (m["t"] + m["secs"] if "secs" in m else
                                                  max(b for _, b in iv) if iv else m["t"] + 6))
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


def crop_path(cfg, file, t, box, clean=False):
    """Where the Review picture of one appearance is kept (the web page and the thumbs job agree).
    clean=True: the same face without the yellow box (for a person's picture)."""
    import hashlib
    key = hashlib.sha1(f"{file}|{t}|{box}|{'clean' if clean else 'marked'}".encode()).hexdigest()[:20]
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


def score_cache(cfg, db, keys, refs, NEG, JUNK, say=print):
    """Every face's score for every person (and its closeness to their ✗ faces, and to 'not a face'), kept on
    disk next to the face database (out/facedb/scores/). A re-match recomputes only the people whose
    references or ✗ answers changed since last time: after an hour of answering about Tom, that's Tom, not
    7000 references x millions of faces. Returns {key: (score, notmax)} arrays over all faces, and junk."""
    import hashlib
    d = db.dir / "scores"
    d.mkdir(parents=True, exist_ok=True)
    n, gen = db.meta["n"], db.meta["gen"]
    mf = d / "meta.json"
    try:
        meta = json.loads(mf.read_text())
    except (OSError, ValueError):
        meta = {}
    if meta.get("gen") != gen or meta.get("n") != n:   # new scans or a compaction: start over
        meta = {"gen": gen, "n": n, "sig": {}}
    sig = lambda a: "-" if a is None or not len(a) else hashlib.sha1(np.ascontiguousarray(a, np.float32).tobytes()).hexdigest()[:16]
    want = {k: [sig(refs[k]), sig(NEG[i])] for i, k in enumerate(keys)}
    want["\x00junk"] = ["-", sig(JUNK)]
    todo = [k for k, s_ in want.items() if meta["sig"].get(k) != s_ or not (d / f"{k.encode().hex()}.bin").exists()]
    if todo and n:
        t0 = time.time()
        named = [cfg.people[k]["name"] for k in todo if k in cfg.people]
        say(f"  Working out scores for {len(todo) if len(todo) < len(want) else 'everyone'}"
            + (f" ({', '.join(named[:5])}{'…' if len(named) > 5 else ''})" if len(todo) < len(want) else "")
            + f" over {n} faces...")
        emb = db.a["emb"]
        for k in todo:
            f = d / f"{k.encode().hex()}.bin"
            part = f.with_suffix(".part")
            out = np.memmap(part, dtype=np.float16, mode="w+", shape=(n, 2))
            R = refs.get(k) if k in refs else None
            N = JUNK if k == "\x00junk" else NEG[keys.index(k)]
            for b in range(0, n, 20000):
                E = emb[b:b + 20000].astype(np.float32)
                E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
                out[b:b + len(E), 0] = person_score(E @ R.T) if R is not None and len(R) else -1
                out[b:b + len(E), 1] = (E @ N.T).max(1) if N is not None and len(N) else -2
            out.flush()
            del out
            os.replace(part, f)
            meta["sig"][k] = want[k]
        tmp = mf.with_suffix(".part")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, mf)
        say(f"  ...done in {fmt_t(time.time() - t0)}")
    elif not todo:
        say("  Scores: nobody's references or ✗ answers changed, nothing to work out again.")
    for f in d.glob("*.bin"):   # people who are gone
        try:
            if bytes.fromhex(f.stem).decode() not in want:
                f.unlink()
        except ValueError:
            f.unlink()
    get = lambda k: np.memmap(d / f"{k.encode().hex()}.bin", dtype=np.float16, mode="r", shape=(n, 2)) \
        if n else np.zeros((0, 2), np.float16)
    return {k: get(k) for k in keys}, get("\x00junk")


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


def plausible_date(d, source=""):
    """A date that could be when a home video was filmed: not after today (a camera with a wrong clock says
    2087), and not a clock's 'zero' (1904/1970/1980-01-01, left by cameras whose battery died)."""
    if not d or not re.fullmatch(r"\d{4}(-\d\d(-\d\d)?)?", d):
        return False
    if d > time.strftime("%Y-%m-%d")[:len(d)] or d[:4] < "1900":
        return False
    return not (source != "you" and d in ("1904-01-01", "1970-01-01", "1980-01-01"))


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
        if o and (o.get("source") == "you" or (o.get("source") in ("name", "metadata")
                                               and plausible_date(o["date"], o["source"]))):
            rows.append([r, o["date"], o["source"]])   # (a saved date from the future is worked out again)
            continue
        d = path_date(r)
        if plausible_date(d, "name"):
            rows.append([r, d, "name"])
            continue
        d = ffprobe_date(vpath(cfg, r))
        probed += 1
        if plausible_date(d, "metadata"):
            rows.append([r, d, "metadata"])
            continue
        try:
            d = time.strftime("%Y-%m-%d", time.localtime(vpath(cfg, r).stat().st_mtime))
        except OSError:
            d = o["date"] if o else ""
        rows.append([r, d if plausible_date(d, "file time") else "", "file time"])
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
    if refs:   # the real totals: photos + named + ✓ faces, after ✗ and outliers
        few = sorted(refs.items(), key=lambda kv: len(kv[1]))[:3]
        print(f"  In all: {sum(len(v) for v in refs.values())} reference faces for {len(refs)} people (fewest: "
              + ", ".join("%s %d" % (cfg.people[k]["name"], len(v)) for k, v in few) + ")")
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
            then_others(cfg, a)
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
    expect = expected(cfg)
    print(f"\nMatching {len(scanned)} scanned videos" + (f" ({len(nobody)} marked 'nobody we know')" if nobody else "")
          + (f" ({len(second)} duplicates skipped)" if second else "") + "...")
    SC, JK = score_cache(cfg, db, keys, refs, NEG, JUNK)
    for i, r in enumerate(scanned, 1):
        if r in skip:
            continue
        d = db.get(r)
        v0 = db.meta["videos"][r]["start"]
        dt, dsrc = dates.get(r, ("", ""))
        vyear = int(dt[:4]) if dt[:4].isdigit() and dsrc != "file time" else None
        dur, interval = float(d["duration"]), float(d["interval"])
        row = [r, fmt_t(dur)] + [0] * len(keys)
        if len(d["t"]):
            ok = facelike(cfg, d)
            t, box = d["t"][ok], d["box"][ok]
            E = d["emb"][ok].astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            gi = v0 + np.flatnonzero(ok)                        # these faces' rows in the score cache
            per = np.full((len(E), len(keys)), -1.0, np.float32)
            for j, k in enumerate(keys):
                if vyear and born[j] and vyear < born[j]:
                    continue                                     # filmed before they were born
                sc = SC[k][gi].astype(np.float32)
                per[:, j] = sc[:, 0]
                # closer to a face you marked ✗ than to their refs: not them,
                # so it falls to whoever it looks like next (or to nobody)
                per[sc[:, 1] >= sc[:, 0], j] = -1
            best = per.argmax(1)                                # each face -> one person
            bscore = per[np.arange(len(E)), best]
            if JUNK is not None:   # looks like something you marked "not a face"
                bscore[JK[gi, 1].astype(np.float32) >= 0.5] = -1
            tv = thr
            if r in expect:   # you said they're in here: weaker matches count for them, in this video only
                tv = thr - np.array([EXPECT_EASE if k in expect[r] else 0 for k in keys], np.float32)
            matched = bscore >= tv[best]
            for j, key in enumerate(keys):   # best score per video, even below threshold (slider)
                m = (best == j) & (bscore >= 0.15)
                if m.any():
                    k = np.flatnonzero(m)[int(np.argmax(bscore[m]))]
                    near_rows.append([r, names[j], round(float(bscore[k]), 3), fmt_t(float(t[k])),
                                      int((m & (bscore >= tv[j])).sum())])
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
        then_others(cfg, a)
    if seg_rows and not getattr(a, "no_thumbs", False):   # Review's pictures, ready before you look
        start_background(cfg, "thumbs", ["thumbs", str(cfg.path)])
    reels_stale(cfg)   # reels aren't re-cut on every answer (too much, too often): just marked out of date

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


def others_needed(cfg):
    """After a re-match, does 'Faces to name' need working out again? Only if something could have freed a
    face: a ✗ / 'not a face', a picture taken out of someone's references, newly scanned videos, or never yet.
    A ✓ can't (a face it now matches leaves 'Faces to name' through prune_others in match)."""
    stamp = cfg.out / "others.stamp"
    if not stamp.exists() or not (cfg.out / "others.csv").exists():
        return True
    since = stamp.stat().st_mtime
    meta = cfg.out / "facedb" / "meta.json"
    if meta.exists() and meta.stat().st_mtime > since:
        return True
    cf = cfg.out / "corrections.csv"
    if cf.exists() and cf.stat().st_mtime > since:
        for c in read_corrections(cfg):
            if c.get("verdict") in ("no", "noface") and added_time(c.get("added")) + 60 > since:
                return True
    for p in cfg.people.values():
        d = p["refs"] / "removed"
        if d.is_dir() and d.stat().st_mtime > since:
            return True
    return False


def then_others(cfg, a):
    if not others_needed(cfg):
        print("'Faces to name' is still up to date (only ✓ answers since): not worked out again.")
        return
    a.top, a.min_videos, a.scanned = getattr(a, "top", 40), None, True
    try:
        cmd_others(cfg, a)
    except SystemExit:
        pass


def cmd_others(cfg, a):
    """Group the faces that don't match anyone, and show the ones that turn up most."""
    (cfg.out / "others.stamp").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))   # answers after this: run again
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


def transcriber_lock(cfg):
    """Only one transcription at a time per library (whisper uses every core it's given): True = it's ours."""
    f = cfg.out / "transcribe.running"
    try:
        host, pid = f.read_text().split()[:2]
        fresh = time.time() - f.stat().st_mtime < LOCK_STALE
        if host == HOST:
            os.kill(int(pid), 0)   # still alive on this machine: busy
            if int(pid) != os.getpid():
                return False
        elif fresh:
            return False
    except (OSError, ValueError):
        pass
    f.write_text(f"{HOST} {os.getpid()} {time.ctime()}\n")
    return True


def queue_transcripts(cfg, prefixes):
    """Ask the running transcription to do these next (videos or folders)."""
    with open(cfg.out / "transcribe_queue.txt", "a", encoding="utf-8") as fh:
        for p in prefixes:
            fh.write(p.strip() + "\n")


def take_queue(cfg):
    f = cfg.out / "transcribe_queue.txt"
    if not f.exists():
        return []
    tmp = f.with_name(f.name + ".taking")
    try:
        os.replace(f, tmp)
    except OSError:
        return []
    out = [x.strip() for x in tmp.read_text(encoding="utf-8").splitlines() if x.strip()]
    tmp.unlink(missing_ok=True)
    return list(dict.fromkeys(out))


def cmd_transcribe(cfg, a):
    if not transcriber_lock(cfg):   # one at a time: queue these for the one that's running
        if cfg.only:
            queue_transcripts(cfg, cfg.only)
            print(f"A transcription is already running; it will do {', '.join(cfg.only)} next.")
        else:
            print("A transcription is already running (only one at a time, so Tigger stays usable).")
        return
    try:
        _transcribe(cfg, a)
    finally:
        (cfg.out / "transcribe.running").unlink(missing_ok=True)


def _transcribe(cfg, a):
    tr = cfg.tr
    if not tr.get("model"):
        sys.exit("Set [transcribe] model in the config (a whisper.cpp ggml .bin file).")
    exe = tr.get("whisper", "whisper-cli")
    if not shutil.which(exe) and not Path(exe).exists():
        sys.exit(f"Can't find whisper.cpp binary '{exe}'. Set [transcribe] whisper = ...")
    threads = str(max(1, int(tr.get("threads", 1))))   # one core by default: Tigger runs other services too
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
    everything, seen, n = None, set(), 0
    while True:
        q = take_queue(cfg)   # videos asked for while this runs (Process on the page): they go next
        if q:
            everything = everything or list_videos(cfg, everything=True)
            asked = [v for v in everything if any(rel(cfg, v) == p or rel(cfg, v).startswith(p.rstrip("/") + "/")
                                                  for p in q)]
            asked = [v for v in asked if v not in seen and not (cfg.subs_dir / (rel(cfg, v) + ".srt")).exists()]
            todo = asked + [v for v in todo if v not in set(asked)]
            print(f"   (queued: {len(asked)} video{'s' if len(asked) != 1 else ''} from {', '.join(q)}, done next)")
        if not todo:
            break
        v = todo.pop(0)
        if v in seen:
            continue
        seen.add(v)
        n += 1
        (cfg.out / "transcribe.running").touch()   # still alive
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
            print(f"[{n}/{n + len(todo)}] skipped {r}: {dur.strip().splitlines()[-1][:150] if dur.strip() else '?'}")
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
        print(f"[{n}/{n + len(todo)}] {r} ({fmt_t(dur)})  | {media / max(el, 1):.1f}x realtime,"
              f" ETA {fmt_t(el / done * len(todo))}")
    if busy:
        print(f"\n{busy} videos were done or in progress on another machine.")
    print(f"{time.ctime()}  transcribe finished.")
    if done:   # new things said: searchable, and in the descriptions
        try:
            cmd_index(cfg, a)
        except Exception:
            log_error(cfg, "index after transcribe")
    if done + nerr and not getattr(a, "quiet_notify", False):
        notify(cfg, "transcribe finished", f"{done} videos transcribed, {nerr} skipped "
                    f"(most of those just have no sound). Took {fmt_t(time.time() - t_start)}.")


def transcribe_one(cfg, v, dest, exe, threads, lang, extra):
    """Returns the audio length in seconds, or an error message (str)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    nice = ["nice", "-n", "19"] if shutil.which("nice") else []   # lowest priority: other services first
    with tempfile.TemporaryDirectory(dir=cfg.tmp) as td:
        wav = os.path.join(td, "a.wav")
        try:
            p = subprocess.run(nice + ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", threads, "-i", str(v),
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


GENERIC_PARTS = re.compile(r"(?i)^(dcim|\d{3}[a-z_]{0,8}|camera( roll)?|videos?|movies?|photos?|home ?videos?|_*todo|misc|"
                           r"import(ed)?|new folder|untitled|mobile|iphone|android|\d{4}|\d{4}[-_.]\d\d([-_.]\d\d)?)$")
GENERIC_NAME = re.compile(r"(?i)^(img|mvi|mov|vid|dsc|dscn|pxl|gopr|gp|clip|video|movie|mah|m2u|00)[-_ ]?\d*([-_ ]\d+)*(\(\d+\))?$|^\d+$")


JUNK_WORDS = {"todo", "misc", "backup", "backups", "export", "exports", "copy", "copies", "unsorted", "sort", "sorted",
              "temp", "tmp", "old", "new", "stuff", "random", "dump", "files", "data", "folder", "untitled", "final",
              "edit", "edits", "raw", "import", "imported", "upload", "uploads", "download", "downloads", "dupes",
              "duplicates", "test", "keep", "delete", "later", "done", "other", "various", "mixed", "archive", "check"}


def reasonable_title(p):
    """Does a folder or file name read like a title someone gave it ('Ireland 2015 trip', "Sloane's 5th birthday"),
    rather than filing debris ('__TODO', 'New folder (2)', 'backup_old_3', 'DCIM', '20150704_123456')?"""
    t = re.sub(r"[_.]+", " ", p).strip()
    if GENERIC_PARTS.match(p.strip()) or GENERIC_NAME.match(p.strip()) or not t:
        return False
    if p.strip().startswith(("_", "~", ".", "$")) or re.search(r"\(\d{1,2}\)$|copy|[0-9a-f]{8,}", p, re.I):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z']+", t)
    letters = sum(len(w) for w in words)
    return (1 <= len(words) <= 8 and letters >= 3 and letters >= len(t.replace(" ", "")) * 0.5
            and not any(w.lower() in JUNK_WORDS for w in words))


def describe(cfg, file, date, people, maybe, secs, lines, meta):
    """A plain description from what facefind knows: where it sits, when, who, how long, a few things said."""
    # your folders are only trusted when a name reads like a title: the nearest one, plus the file's own name
    parts = [p for p in Path(file).parts[:-1] if reasonable_title(p)]
    stem = Path(file).stem
    name = meta.get("title") or " · ".join(([parts[-1]] if parts else []) + ([stem] if reasonable_title(stem) else []))
    # the date is written out anyway: take it out of the name, tidy what's left, capitalise
    name = re.sub(r"(?<!\d)(19|20)\d\d([-_. ]?\d\d){0,2}(?!\d)", " ", name)
    name = re.sub(r"[_]+", " ", name)
    name = re.sub(r"[(\[]\s*[)\]]", " ", name)   # brackets the date was in
    name = re.sub(r"\s*·\s*(·\s*)+", " · ", re.sub(r"\s+", " ", name)).strip(" ·-")
    name = name[:1].upper() + name[1:]
    out = [x for x in (name, nice_date(date)) if x]
    first = ", ".join(out)
    if meta.get("place"):
        first += f" ({meta['place']})"
    bits = [first + "." if first else ""]
    if people:
        bits.append("With " + " and ".join([", ".join(people[:-1]), people[-1]] if len(people) > 1 else people)
                    + (f"; probably {', '.join(maybe)}." if maybe else "."))
    elif maybe:
        bits.append(f"Probably {', '.join(maybe)}.")
    if secs:
        m = round(secs / 60)
        bits.append(f"{m} minute{'s' if m != 1 else ''}." if m else f"{round(secs)} seconds.")
    if lines:
        bits.append("Said: " + " · ".join(f"“{x}”" for x in lines))
    return " ".join(b for b in bits if b)


def pick_lines(texts, k=3):
    """A few things said, spread through the video: real sentences (4+ words), no repeats, not too long."""
    seen, good = set(), []
    for t in texts:
        t = " ".join(t.split())
        key = re.sub(r"\W", "", t.lower())
        if len(t.split()) >= 4 and key not in seen and not t.startswith(("[", "(")):
            seen.add(key)
            good.append(t if len(t) <= 80 else t[:77].rsplit(" ", 1)[0] + "…")
    if len(good) <= k:
        return good
    return [good[round(i * (len(good) - 1) / (k - 1))] for i in range(k)]


def read_descriptions(cfg):
    f = cfg.out / "descriptions.csv"
    return {x["file"]: x["description"] for x in csv.DictReader(open(f, encoding="utf-8"))} if f.exists() else {}


def write_descriptions(cfg):
    """descriptions.csv: one plain description per scanned video, made from what facefind knows."""
    db = FaceDB(cfg)
    vids = db.meta["videos"]
    names = {k: p["name"] for k, p in cfg.people.items()}
    yes, no = {}, {}
    for c in read_corrections(cfg):
        (yes if c["verdict"] == "yes" else no).setdefault(c["file"], set()).add(names.get(c["person"], c["person"]))
    sure = {}
    sf = cfg.out / "summary.csv"
    if sf.exists():
        for x in csv.DictReader(open(sf, encoding="utf-8")):
            if float(x.get("best_score") or 0) >= 0.5:
                sure.setdefault(x["file"], set()).add(x["person"])
    dates = {}
    df = cfg.out / "dates.csv"
    if df.exists():
        dates = {x["file"]: x["date"] for x in csv.DictReader(open(df, encoding="utf-8"))
                 if x.get("source") != "file time"}
    cat = read_catalog(cfg)
    rows = []
    for f in sorted(vids):
        srt = cfg.subs_dir / (f + ".srt")
        said = pick_lines([t for _, _, t in parse_srt(srt)]) if srt.exists() else []
        people = sorted(yes.get(f, set()))
        maybe = sorted(sure.get(f, set()) - set(people) - no.get(f, set()))
        rows.append([f, describe(cfg, f, dates.get(f, ""), people, maybe, vids[f].get("duration") or 0, said,
                                 cat.get(f, {}))])
    write_csv(cfg.out / "descriptions.csv", ["file", "description"], rows)
    return len(rows)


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
    try:
        print(f"descriptions.csv: {write_descriptions(cfg)} videos described.")
    except Exception:
        log_error(cfg, "describing videos")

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
    pd = path_date(r)
    return _cache.get("d", {}).get(r) or (pd if plausible_date(pd) else "") or "?"


def hms(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def confirmed(cfg, name):
    """{file: [times you gave ✓ for this person]}: what a reel may use without guessing."""
    key = next((k for k, p in cfg.people.items() if p["name"] == name), name)
    out = {}
    for c in read_corrections(cfg):
        if c["verdict"] == "yes" and c["person"] in (key, name):
            out.setdefault(c["file"], []).append(float(c["seconds"]))
    return out


def is_confirmed(cfg, yes, file, a, b):
    """Does a ✓ fall inside this appearance (a..b seconds, with the scan interval's slack)?"""
    return any(a - 1 <= t <= b + cfg.interval + 1 for t in yes.get(file, []))


def reel_opts(cfg, key):
    f = cfg.out / "reels" / f"{key}.opts.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except ValueError:
        return {}


def reel_clips(cfg, name, pad=2, min_length=2, max_clip=60, guesses=None):
    """The clips a reel of `name` is made of: [(date, file, start, length)], oldest first.
    Only appearances you've confirmed (✓), unless guesses (a reel shouldn't speculate)."""
    if guesses is None:
        key = next((k for k, p in cfg.people.items() if p["name"] == name), name)
        guesses = bool(reel_opts(cfg, key).get("guesses"))
    segf = cfg.out / "segments.csv"
    with open(segf, encoding="utf-8") as fh:
        segs = [r for r in csv.DictReader(fh) if r["person"] == name]
    segs = [r for r in segs if int(r["length_s"]) >= min_length]
    if not guesses:
        yes = confirmed(cfg, name)
        segs = [r for r in segs if is_confirmed(cfg, yes, r["file"], hms(r["start"]), hms(r["end"]))]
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


def search_clips(cfg, spec, pad=2, min_length=2, max_clip=60):
    """The clips of a reel made from a search (words and/or people, e.g. Tom and Rory together)."""
    people, anyof, without = spec.get("people") or [], spec.get("anyof") or [], spec.get("without") or []
    mode = spec.get("mode") or ("together" if len(people) + bool(anyof) > 1 else "any")
    rows = SearchIndex().search(cfg, spec.get("q", ""), people, mode, "oldest", {}, {}, anyof=anyof, without=without)
    skip = excluded(cfg) | set(dupes(cfg))
    yes = {p: confirmed(cfg, p) for p in people + anyof} if not spec.get("guesses") else None
    clips = []
    for m in rows:
        if m["file"] in skip:
            continue
        if yes is not None:   # every named person you've confirmed in this moment, or it's a guess: left out
            who = m.get("who") or people
            ok = lambda p: is_confirmed(cfg, yes[p], m["file"], m["t"] - 30, m["end"] + 30)
            if not all(ok(p) for p in who if p in yes and p not in anyof):
                continue
            if anyof and mode != "any" and not any(ok(p) for p in m.get("anyof", anyof)):   # one of them, ✓'d
                continue
        s0, s1 = max(0.0, m["t"] - pad), min(m["end"], m["t"] + max_clip) + pad
        if s1 - s0 >= min_length:
            clips.append((video_date(cfg, m["file"]), m["file"], s0, min(s1 - s0, max_clip)))
    clips.sort()
    merged = []
    for c in clips:
        if merged and merged[-1][1] == c[1] and c[2] <= merged[-1][2] + merged[-1][3]:
            d, f, st, ln = merged[-1]
            merged[-1] = (d, f, st, min(max_clip * 3, max(ln, c[2] + c[3] - st)))
        else:
            merged.append(c)
    return merged


def reel_spec(cfg, key):
    """A reel made from a search: out/reels/<key>.json = {title, q, people, mode}."""
    f = cfg.out / "reels" / f"{key}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except ValueError:
        return None


def clips_sig(merged, extra=""):
    import hashlib
    return hashlib.sha1((repr([(f, round(st, 1), round(ln, 1)) for _, f, st, ln in merged]) + "intro4" + extra)
                        .encode()).hexdigest()[:16]


def person_picture_file(cfg, key):
    """A file for the person's picture: the one chosen on their page, else their first reference face."""
    import urllib.parse
    p = cfg.people[key]
    u = p.get("picture", "")
    if u.startswith("/out/refs_check/"):
        f = cfg.out / urllib.parse.unquote(u[5:])
        if f.exists():
            return f
    if u.startswith("/api/crop?"):
        q = dict(urllib.parse.parse_qsl(u.split("?", 1)[1]))
        try:
            f = crop_path(cfg, q["file"], q["t"], q["box"], clean=True)
            if not f.exists():
                grab_face(cfg, vpath(cfg, q["file"]), float(q["t"]), [float(v) for v in q["box"].split()],
                          [int(v) for v in q["wh"].split()], f, mark=False)
            if f.exists():
                return f
        except (KeyError, ValueError, OSError):
            pass
    chk = cfg.out / "refs_check" / key
    faces = sorted(x for x in chk.glob("*.jpg") if not x.name.startswith("NOT_USED")) if chk.is_dir() else []
    return faces[0] if faces else None


def make_slide(cfg, lines, dest, pic=None, secs=5.0, W=1280, H=720):
    """A title card: [(text, size, colour)] lines, centred (or beside a picture). Same format as the reel's clips
    (1280x720, 30 fps, h264 + 48 kHz stereo aac) so they join without re-encoding. -> its length, or 0 on failure."""
    td = Path(tempfile.mkdtemp(dir=cfg.tmp))
    try:
        filt, total = [], sum(size + 28 for _, size, _ in lines) - 28
        y = (H - total) // 2
        for i, (txt, size, col) in enumerate(lines):
            tf = td / f"t{i}.txt"
            tf.write_text(txt, encoding="utf-8")   # a text file: no escaping trouble with quotes or colons
            xpos = str(W // 2 + 40) if pic else "(w-text_w)/2"
            filt.append(f"drawtext=textfile='{tf}':expansion=none:fontsize={size}:fontcolor={col}:x={xpos}:y={y}")
            y += size + 28
        fd = min(0.8, secs / 4)
        fade = f"fade=in:st=0:d={fd},fade=out:st={secs - fd}:d={fd}"
        base = f"color=c=0x1c1c1c:s={W}x{H}:r=30:d={secs}"
        if pic:
            graph = (f"[1:v]scale=360:360:force_original_aspect_ratio=increase,crop=360:360,format=yuv420p[p];"
                     f"[0:v][p]overlay=x={W // 2 - 400}:y={(H - 360) // 2},{','.join(filt)},{fade},format=yuv420p[v]")
            inputs = ["-f", "lavfi", "-i", base, "-loop", "1", "-t", str(secs), "-i", str(pic)]
        else:
            graph = f"[0:v]{','.join(filt)},{fade},format=yuv420p[v]"
            inputs = ["-f", "lavfi", "-i", base]
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *inputs, "-f", "lavfi", "-t", str(secs), "-i",
               "anullsrc=r=48000:cl=stereo", "-filter_complex", graph, "-map", "[v]", "-map", f"{2 if pic else 1}:a",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", "30", "-c:a", "aac", "-b:a", "160k",
               "-t", str(secs), str(dest)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  (no title card: {r.stderr.strip()[-200:]})")
            return 0.0
        return float(secs)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def make_intro(cfg, key, merged, dest):
    """The reel's opening card: their picture, name, who they are, and what's in it (no born–died dates:
    it's a celebration, not a headstone)."""
    p = cfg.people[key]
    y0, y1 = merged[0][0][:4], merged[-1][0][:4]
    span = f"Home videos from {y0} to {y1}" if y0 != y1 else f"Home videos from {y0}"
    lines = [(p["name"], 64, "white"), (span, 30, "0xbbbbbb")]   # no 'who they were' line: a person, not a role
    total = sum(c[3] for c in merged)
    lines.append((f"{len(merged)} clips · {fmt_t(total).lstrip('0:') or '0'}", 24, "0x999999"))
    return make_slide(cfg, lines, dest, pic=person_picture_file(cfg, key), secs=5.0)


def nice_date(d):
    """'2004-12-25' -> 'December 25, 2004'; '2004-12' -> 'December 2004'; '2004' stays."""
    import calendar
    m = re.fullmatch(r"(\d{4})(?:-(\d\d)(?:-(\d\d))?)?", d or "")
    if not m:
        return d or ""
    y, mo, da = m.groups()
    if not mo:
        return y
    name = calendar.month_name[int(mo)]
    return f"{name} {int(da)}, {y}" if da else f"{name} {y}"


def make_card(cfg, date, file, dest):
    """The short card before each new video in a reel: when it was, and its title and place if you've said."""
    meta = read_catalog(cfg).get(file, {})
    lines = [(nice_date(date) or "Date unknown", 52, "white")]
    sub = " · ".join(x for x in (meta.get("title", ""), meta.get("place", "")) if x)
    if sub:
        lines.append((sub, 30, "0xcccccc"))
    return make_slide(cfg, lines, dest, secs=2.5)


def wait_for_match(cfg, say=print):
    """A reel made while your latest answers are still being applied would use the old ones: wait for that.
    (The page starts that update a few seconds after your last answer, so give it a moment to begin.)"""
    pidf = cfg.out / "ui_logs" / "match.pid"
    segs = cfg.out / "segments.csv"

    def running():
        try:
            os.kill(int(pidf.read_text()), 0)
            return True
        except (OSError, ValueError):
            return False

    def pending():
        try:
            st = segs.stat().st_mtime
            return any(f.exists() and f.stat().st_mtime > st for f in
                       (cfg.out / "corrections.csv", cfg.out / "review_later.csv"))
        except OSError:
            return False
    t0, told = time.time(), False
    while running() or (pending() and time.time() - t0 < 20):
        if not told and running():
            say("Waiting for your latest answers to be applied first, so the reel uses them…")
            told = True
        time.sleep(3)
    if told:
        say("Done; making the reel now.")


def cmd_reel(cfg, a):
    """Cut every appearance of one person (or every moment a search finds) into one date-ordered video."""
    if not getattr(a, "nowait", False):   # `reels` runs right after a match: no need
        wait_for_match(cfg)
    spec = reel_spec(cfg, a.person) if a.person.startswith("search-") else None
    if spec is not None:
        return reel_from_spec(cfg, a, a.person, spec)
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
        sys.exit(f"No confirmed appearances of {name} yet: say ✓ to some in Review (or tick 'use guesses too').")
    total = sum(c[3] for c in merged)
    print(f"{name}: {len(merged)} clips, {fmt_t(total)} total, "
          f"{merged[0][0]} to {merged[-1][0]}")
    key = next(k for k, p in cfg.people.items() if p is match[0])
    cut_reel(cfg, a, key, merged, lambda dest: make_intro(cfg, key, merged, dest))


def reel_from_spec(cfg, a, key, spec):
    merged = search_clips(cfg, spec, a.pad, a.min_length, a.max_clip)
    if not merged:
        sys.exit(f"Nothing confirmed for that search yet, so no reel ({spec.get('title', '')}). "
                 "Say ✓ in Review, or tick 'use guesses too'.")
    print(f"{spec.get('title')}: {len(merged)} clips, {fmt_t(sum(c[3] for c in merged))} total")
    people = [k for k, p in cfg.people.items() if p["name"] in (spec.get("people") or [])]

    def intro(dest):
        y0, y1 = merged[0][0][:4], merged[-1][0][:4]
        lines = [(spec.get("title") or "Highlights", 60, "white"),
                 (f"Home videos from {y0} to {y1}" if y0 != y1 else f"Home videos from {y0}", 30, "0xbbbbbb"),
                 (f"{len(merged)} clips · {fmt_t(sum(c[3] for c in merged)).lstrip('0:') or '0'}", 24, "0x999999")]
        return make_slide(cfg, lines, dest, pic=person_picture_file(cfg, people[0]) if len(people) == 1 else None)
    cut_reel(cfg, a, key, merged, intro)


def cut_reel(cfg, a, key, merged, intro_fn):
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
        intro = os.path.join(td, "00000_intro.mp4")
        lead = intro_fn(intro) if not getattr(a, "no_intro", False) else 0.0
        if lead:
            parts.append(intro)
            print(f"  title slide ({lead:.0f}s)")
        at, starts, prev = lead, [], None   # where each clip starts in the reel (after the cards)
        for i, (d, f, s, ln) in enumerate(merged, 1):
            src = vpath(cfg, f)
            if not src.exists():
                print(f"  [{i}/{len(merged)}] missing {f}, skipping")
                continue
            part = os.path.join(td, f"{i:05d}.mp4")
            label = f"{d}  {Path(f).stem}".replace("\\", "").replace(":", "\\:").replace("'", "")
            vfi = vf + (f",drawtext=text='{label}':expansion=none:x=20:y=h-50:fontsize=26:fontcolor=white:"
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
            if f != prev and not getattr(a, "no_intro", False):   # a new video: its card first
                card = os.path.join(td, f"{i:05d}_card.mp4")
                cl = make_card(cfg, d, f, card)
                if cl:
                    parts.append(card)
                    at += cl
            prev = f
            parts.append(part)
            used.append((d, f, s, ln))
            starts.append(at)
            at += ln
            print(f"  [{i}/{len(merged)}] {d}  {f} @ {fmt_t(s)} ({ln:.0f}s)")
        if not used:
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
              [[i + 1, d, f, fmt_t(s), round(ln), fmt_t(starts[i]), round(starts[i], 2)]
               for i, (d, f, s, ln) in enumerate(used)])
    (rdir / f"{key}.sig").write_text(clips_sig(merged))
    print(f"\nDone: {out}  (clip list with timestamps: {key}.csv)")

def reels_stale(cfg):
    """Which reels your answers have changed since they were cut: out/reels/stale.json {key: {now, was}}
    (clips it would have now, clips in the reel). Cheap: it works out the clip lists, it doesn't cut video.
    The Reels tab shows them as out of date with a button; nothing is re-cut by itself."""
    rdir = cfg.out / "reels"
    if not rdir.exists():
        return {}
    keys = {m.stem for m in rdir.glob("*.mp4") if not m.name.endswith(".part.mp4")}
    keys |= {j.stem for j in rdir.glob("search-*.json")}   # search reels still waiting for a confirmed clip
    out = {}
    for key in sorted(keys):
        spec = reel_spec(cfg, key) if key.startswith("search-") else None
        if spec is None and key not in cfg.people:
            continue
        try:
            merged = search_clips(cfg, spec) if spec is not None else reel_clips(cfg, cfg.people[key]["name"])
        except Exception as e:   # one odd reel mustn't stop match
            log_error(cfg, f"reels_stale {key}")
            continue
        sigf = rdir / f"{key}.sig"
        if sigf.exists() and sigf.read_text().strip() == clips_sig(merged):
            continue
        if not (rdir / f"{key}.mp4").exists() and not merged:
            continue   # a search reel with nothing confirmed yet: still waiting
        was = 0
        if (rdir / f"{key}.csv").exists():
            with open(rdir / f"{key}.csv", encoding="utf-8") as fh:
                was = sum(1 for _ in csv.DictReader(fh))
        out[key] = {"now": len(merged), "was": was}
    tmp = rdir / "stale.json.part"
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, rdir / "stale.json")
    if out:
        print(f"{len(out)} highlight reel{'s are' if len(out) > 1 else ' is'} out of date (re-make on the Reels tab when you're ready).")
    return out


def read_reels_stale(cfg):
    """stale.json, minus reels re-made since it was written."""
    f = cfg.out / "reels" / "stale.json"
    try:
        st, t = json.loads(f.read_text(encoding="utf-8")), f.stat().st_mtime
    except (OSError, ValueError):
        return {}
    mp = cfg.out / "reels"
    return {k: v for k, v in st.items() if not (mp / f"{k}.mp4").exists() or (mp / f"{k}.mp4").stat().st_mtime <= t}


def cmd_reels(cfg, a):
    """Rebuild highlight reels whose clips have changed (after your ✓/✗ answers). Runs after match.
    A reel with nothing confirmed left is taken down (it would only show guesses); a search reel comes back
    by itself once something it finds is confirmed."""
    rdir = cfg.out / "reels"
    if not rdir.exists():
        return
    keys = {m.stem for m in rdir.glob("*.mp4") if not m.name.endswith(".part.mp4")}
    keys |= {j.stem for j in rdir.glob("search-*.json")}
    for key in sorted(keys):
        spec = reel_spec(cfg, key) if key.startswith("search-") else None
        if spec is None and key not in cfg.people:
            continue
        p = {"name": spec.get("title", key)} if spec is not None else cfg.people[key]
        merged = search_clips(cfg, spec) if spec is not None else reel_clips(cfg, p["name"])
        sigf = rdir / f"{key}.sig"
        if sigf.exists() and sigf.read_text().strip() == clips_sig(merged) and (rdir / f"{key}.mp4").exists():
            continue
        if not merged:
            if (rdir / f"{key}.mp4").exists():
                for x in (f"{key}.mp4", f"{key}.csv", f"{key}.sig"):
                    (rdir / x).unlink(missing_ok=True)
                print(f"{p['name']}: nothing confirmed in it any more, so the reel is taken down "
                      "(it comes back when you confirm some, or tick 'use guesses too').")
            continue
        print(f"\n{p['name']}'s reel is out of date: rebuilding")
        ra = argparse.Namespace(person=key, pad=2, min_length=2, max_clip=60, captions=False, dry_run=False, nowait=True)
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
        if name == "transcribe":   # the running one does these next (it would otherwise never get to them)
            queue_transcripts(cfg, [x[7:] if x.startswith("--only=") else x for i, x in enumerate(args)
                                    if x.startswith("--only=") or (i and args[i - 1] == "--only")])
            print("   (a transcription is already running; it does these next)")
        else:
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
           "corrections", "dates", "catalog", "descriptions"]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "person"


def person_by_name(cfg, name):
    """The person this exact name (or key, or one of their 'also called' names) belongs to, or None."""
    n = (name or "").strip().lower()
    about = read_about(cfg)
    for k, p in cfg.people.items():
        aka = [x.strip().lower() for x in (about.get(k, {}).get("aka") or "").split(",") if x.strip()]
        if n in (p["name"].lower(), k) or n in aka:
            return k
    return None


def new_person_ok(cfg, j):
    """Only make a new person when the page says you confirmed it: a typo or a short name ('rory' for Rory Pace)
    must never quietly become a new person."""
    if not j.get("new"):
        n = (j.get("name") or "").strip().lower()
        like = [p["name"] for p in cfg.people.values() if any(w.startswith(n) for w in p["name"].lower().split())]
        raise ValueError(f"“{j.get('name')}” isn't anyone yet" + (f" (did you mean {', '.join(like)}?)" if like else "")
                         + ". Reload the page and try again; it will ask before making a new person.")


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
    csv_cache, csv_rows = {}, {}   # whole files packed once per change; and rows by file / by person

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
            if _WALL.get("on"):   # a Plex/ntfy address set on the page may be connected to at once
                _WALL["hosts"] = net_hosts(cfg)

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
                lines = [re.sub(r"^(\d{4}-\d\d-\d\d [\d:]+ (\[\w+\] )?|\d\d:\d\d:\d\d  )", "", x).strip() for x in tail.split("\n")]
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
            st = cf.stat()
            key = (st.st_mtime, st.st_size, last)
            if PEND["key"] != key:   # read 25k answers only when they changed, not every 2 s
                PEND.update(key=key, n=sum(1 for r in csv.DictReader(open(cf, encoding="utf-8"))
                                           if added_time(r.get("added")) + 60 > last))
            n += PEND["n"]
        for p in cfg.people.values():   # photos/faces added or removed since
            for d in (p["refs"], p["refs"] / "removed"):
                if d.is_dir() and d.stat().st_mtime > last:
                    n += sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS and f.stat().st_mtime > last)
        return n

    # The slow half of status (walking every result file, every person's pictures) changes only when a job
    # finishes or you do something: worked out at most every 30 s, or at once after a POST / a job's end.
    HEAVY = {"at": 0.0, "val": None, "jobs": None, "cfg": None}

    def status_heavy(running):
        if HEAVY["val"] is not None and time.time() - HEAVY["at"] < 30 and HEAVY["jobs"] == running \
                and HEAVY["cfg"] is cfg:
            return HEAVY["val"]
        v = status_slow()
        HEAVY.update(at=time.time(), val=v, jobs=running, cfg=cfg)
        return v

    PEND = {"key": None, "n": 0}

    def status():
        reload()
        jobs = {n: job_info(n) for n in job_names()}
        v = dict(status_heavy(frozenset(n for n, j in jobs.items() if j.get("running"))))
        v.update(jobs=jobs, pending=pending_answers(), tz=time.strftime("%Z (UTC%z), now %H:%M"))
        return v

    def status_slow():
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
            setup=setup_problems(cfg), config=str(cfg.path),
            roots=[{"label": l, "name": l or cfg.videos.name or "videos"} for l, _ in cfg.roots], plex=bool(cfg.plex.get("token")),
            reels=sorted(f.name for f in (cfg.out / "reels").glob("*.mp4") if not f.name.endswith(".part.mp4")),
            reelv={f.name: int(f.stat().st_mtime) for f in (cfg.out / "reels").glob("*.mp4")},
            reelstale=read_reels_stale(cfg),
            reels_waiting=[{"key": j.stem, "title": (reel_spec(cfg, j.stem) or {}).get("title", j.stem)} for j in (cfg.out / "reels").glob("search-*.json")
                           if not j.with_suffix(".mp4").exists()],
            reeltitle={f.stem: (reel_spec(cfg, f.stem) or {}).get("title", f.stem) if f.stem.startswith("search-")
                       else cfg.people.get(f.stem, {}).get("name", f.stem) for f in (cfg.out / "reels").glob("*.mp4")},
            login=bool(read_auth(cfg)), public_url=cfg.public_url)

    # A busy Tigger (load 30) made each status check take 1-2 minutes, and every open page asked again.
    # One worker computes it; everyone gets the latest answer at once, and a fresh one is made behind them.
    import threading
    ST = {"val": None, "at": 0.0, "busy": False}
    st_lock = threading.Lock()

    def status_refresh():
        try:
            import hashlib
            v = status()
            # the tag covers everything but the fast-changing bits (jobs' progress, pending, clock), which
            # go along with every answer anyway: while a job runs, each check is a few hundred bytes
            slow = {k: x for k, x in v.items() if k not in ("jobs", "pending", "tz")}
            v["tag"] = hashlib.sha1(json.dumps(slow, sort_keys=True, default=str).encode()).hexdigest()[:16]
            ST.update(val=v, at=time.time())
        except Exception:
            log_error(cfg, "status")
        finally:
            ST["busy"] = False

    def status_now():
        with st_lock:
            start = not ST["busy"] and time.time() - ST["at"] > 2
            if start:
                ST["busy"] = True
        if ST["val"] is None:   # the very first one: wait for it
            if start:
                status_refresh()
            else:
                while ST["busy"] and ST["val"] is None:
                    time.sleep(0.2)
            if ST["val"] is None:
                return status()
        elif start:
            threading.Thread(target=status_refresh, daemon=True).start()
        return ST["val"]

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
            if not post and re.fullmatch(r"/p/[A-Za-z0-9_-]{20,40}(/v/\d{1,5}|/reel|/pic)?", path):   # a person page
                return True
            if not post and re.fullmatch(r"/f/[A-Za-z0-9_-]{20,40}(/[vr]/\d{1,5})?", path):   # the family page
                return True
            if re.fullmatch(r"/h/[A-Za-z0-9_-]{20,40}" + (r"/answer" if post else r"(/f/[0-9a-f]{12})?"), path):
                return True   # a helper link: its own page, its faces, its answers (checked against the link below)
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
            if len(fails) > 5000:   # forget addresses whose 15 minutes are up
                for k in [k for k, v in fails.items() if not v or now - v[-1] > 900]:
                    fails.pop(k, None)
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
            if not f.is_file():   # a folder, or gone
                return self.send("not found", "text/plain", 404)
            # pictures/videos: this browser may keep them a while (private: never a shared cache)
            self.cache = ("private, max-age=3600" if f.suffix.lower() in (".jpg", ".png")
                          # a re-made reel keeps its name: the browser must ask every time, never replay the old one
                          else "no-cache, private, no-transform" if f.parent.name == "reels" else "private, no-transform")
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
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end or start >= size:   # nonsense or past the end: say so, don't send garbage
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            m = m if m and (m.group(1) or m.group(2)) else None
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
                m = re.fullmatch(r"/f/([A-Za-z0-9_-]{20,40})(?:/([vr])/(\d{1,5}))?", path)
                if m:   # the family page: only what you put on it
                    sh = share_lookup(cfg, m.group(1), None if m.group(2) else "views")
                    if not sh or sh["file"] != "family":
                        return self.send("This link has been turned off, or isn't right.", "text/plain; charset=utf-8", 404)
                    reels, vids = memo(cfg, "fam", ANSWER_FILES, family_items, cfg)
                    if m.group(2):
                        i, lst = int(m.group(3)), (vids if m.group(2) == "v" else reels)
                        if i >= len(lst):
                            return self.send("not found", "text/plain", 404)
                        if qs.get("dl") == "1":
                            share_lookup(cfg, m.group(1), "downloads")
                        f = inside_video(cfg, lst[i][0]) if m.group(2) == "v" else cfg.out / "reels" / f"{lst[i]}.mp4"
                        return self.send_file(f, download=qs.get("dl") == "1")
                    return self.send(family_page_html(cfg, m.group(1), reels, vids), "text/html; charset=utf-8")
                m = re.fullmatch(r"/h/([A-Za-z0-9_-]{20,40})(?:/f/([0-9a-f]{12}))?", path)
                if m:   # a relative helping: 'is this <person>?'
                    sh = share_lookup(cfg, m.group(1), None if m.group(2) else "views")
                    key = sh["file"][5:] if sh and sh["file"].startswith("help:") else None
                    if not key or key not in cfg.people:
                        return self.send("This link has been turned off, or isn't right.", "text/plain; charset=utf-8", 404)
                    items = memo(cfg, "help", ANSWER_FILES, help_items, cfg, key)
                    if m.group(2):
                        g = next((x for x in items if x["id"] == m.group(2)), None)
                        if not g:
                            return self.send("not found", "text/plain", 404)
                        dest = crop_path(cfg, g["file"], g["peak_at"], g["box"])
                        if not dest.exists():
                            grab_face(cfg, vpath(cfg, g["file"]), float(g["peak_at"]), [float(v) for v in g["box"].split()],
                                      [int(v) for v in g["frame_wh"].split()], dest, mark=True)
                        return self.send_file(dest) if dest.exists() else self.send("no picture", "text/plain", 404)
                    return self.send(help_page_html(cfg, key, m.group(1), items, sh.get("note") or "there"),
                                     "text/html; charset=utf-8")
                m = re.fullmatch(r"/p/([A-Za-z0-9_-]{20,40})(?:/v/(\d{1,5})|/(reel)|/(pic))?", path)
                if m:   # someone opened a page about a person
                    sh = share_lookup(cfg, m.group(1))
                    key = sh["file"][7:] if sh and sh["file"].startswith("person:") else None
                    if not key or key not in cfg.people:
                        return self.send("This link has been turned off, or isn't right.", "text/plain; charset=utf-8", 404)
                    vids = memo(cfg, "pv", ANSWER_FILES, person_videos, cfg, key, sh.get("note") == "guesses")
                    if m.group(2) is not None:   # one of their videos (by its place in the list, never by name)
                        i = int(m.group(2))
                        if i >= len(vids):
                            return self.send("not found", "text/plain", 404)
                        if qs.get("dl") == "1":
                            share_lookup(cfg, m.group(1), "downloads")
                        return self.send_file(inside_video(cfg, vids[i][0]), download=qs.get("dl") == "1")
                    if m.group(3):
                        f = cfg.out / "reels" / f"{key}.mp4"
                        return self.send_file(f, download=qs.get("dl") == "1") if f.exists() else \
                            self.send("not found", "text/plain", 404)
                    if m.group(4):
                        f = person_picture_file(cfg, key)
                        return self.send_file(f) if f else self.send("not found", "text/plain", 404)
                    share_lookup(cfg, m.group(1), "views")
                    return self.send(person_page_html(cfg, key, m.group(1), vids), "text/html; charset=utf-8")
                m = re.fullmatch(r"/s/([A-Za-z0-9_-]{20,40})(/v)?", path)
                if m:   # someone opened a share link
                    import html
                    sh = share_lookup(cfg, m.group(1), None if m.group(2) else "views")
                    if not sh or sh["file"].startswith("person:"):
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
                if path == "/api/onthisday":
                    how, items = on_this_day(cfg)
                    return self.send({"how": how, "items": items})
                if path == "/api/answers_by_day":   # how many ✓ / ✗ / not-a-face answers you gave each day
                    days = {}
                    for c in read_corrections(cfg):
                        d = days.setdefault((c.get("added") or "")[:10] or "unknown", {"yes": 0, "no": 0, "noface": 0})
                        d[c["verdict"]] += 1
                    return self.send(sorted(([k, v] for k, v in days.items()), reverse=True))
                if path == "/api/backups":
                    return self.send({"dir": str(backup_dir(cfg)), "keep": int(cfg.backup.get("keep", 30)),
                                      "list": [dict(name=x.name, when=time.strftime("%Y-%m-%d %H:%M",
                                                    time.localtime(x.stat().st_mtime))) for x in list_backups(cfg)]})
                if path == "/api/family":
                    return self.send({"items": read_family(cfg), "title": cfg.ui.get("family_title") or "Our home videos"})
                if path == "/api/shares":   # every link you've given out
                    return self.send(read_shares(cfg)[::-1])
                if path == "/":
                    return self.send(ui_html(), "text/html; charset=utf-8")
                if path == "/api/status":
                    t0 = time.time()
                    st = status_now()
                    dt = time.time() - t0
                    if dt > 5:   # say why the page is waiting, where you'll see it
                        load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0
                        busy = [n for n, j in st.get("jobs", {}).items() if j.get("running")]
                        console(f"the page's status check took {dt:.0f}s (Tigger load {load:.1f}; running: "
                                f"{', '.join(busy) or 'nothing'})", info=True)
                    if qs.get("since") and qs.get("since") == st.get("tag"):   # nothing changed: say just that
                        return self.send({"same": True, "tag": st["tag"], "jobs": st["jobs"],
                                          "pending": st["pending"], "tz": st["tz"]})
                    return self.send(st)
                if path == "/api/library":
                    return self.send(library())
                if path == "/api/config":   # secrets stay on Tigger: the page only learns that they're set
                    c = tomllib.loads(cfg.path.read_text(encoding="utf-8"))
                    for sec in c.values():
                        if isinstance(sec, dict):
                            for k in ("token", "smtp_password"):
                                if sec.get(k):
                                    sec[k] = "__saved__"
                    return self.send(c)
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
                    if qs.get("file") or qs.get("person"):   # just one video's or some people's rows, not all
                        if csv_rows.get(name, (None,))[0] != key:
                            with open(f, encoding="utf-8") as fh:
                                rows = list(csv.DictReader(fh))
                            by_f, by_p = {}, {}
                            for x in rows:
                                by_f.setdefault(x.get("file"), []).append(x)
                                by_p.setdefault(x.get("person"), []).append(x)
                            csv_rows[name] = (key, by_f, by_p)
                        _, by_f, by_p = csv_rows[name]
                        if qs.get("file"):
                            return self.send(by_f.get(qs["file"], []))
                        return self.send([x for p in qs["person"].split("|") for x in by_p.get(p, [])])
                    _, raw, gz = csv_cache[name]
                    return self.send(raw, gz=gz)
                if path.startswith("/api/log/"):
                    if path[9:] not in job_names():
                        return self.send("", "text/plain; charset=utf-8")
                    f = logs / (path[9:] + ".log")
                    txt = f.read_text(errors="replace")[-20000:] if f.exists() else ""
                    return self.send(txt, "text/plain; charset=utf-8")
                if path.startswith("/out/"):   # pictures, reels, playable copies and reports; not the CSVs or logs
                    sub = path[5:]
                    if not (sub.split("/", 1)[0] in ("thumbs", "refs_check", "others", "crops", "reels", "playable")
                            or re.fullmatch(r"problem-report-[\d-]+\.txt", sub)):
                        return self.send("not found", "text/plain", 404)
                    return self.send_file(inside(cfg.out, sub))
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
                                          qs.get("sort", "name"), dates, proc,
                                          anyof=[x for x in qs.get("po", "").split("|") if x],
                                          without=[x for x in qs.get("pn", "").split("|") if x])
                    if qs.get("rev") == "1":   # ⇅ on the page
                        res = list(reversed(res))
                    if qs.get("files") == "1":   # every video in the results (for 'add all to the family page')
                        return self.send({"files": list(dict.fromkeys(m["file"] for m in res))})
                    page, per = max(1, int(qs.get("page", 1))), 100
                    return self.send({"total": len(res), "videos": len({m["file"] for m in res}),
                                      "indexed": bool(searcher.key), "rows": res[(page - 1) * per:page * per]})
                if path.startswith("/api/reel/"):   # a reel's clips, and whether your answers changed them
                    key = path[10:]
                    spec = reel_spec(cfg, key) if key.startswith("search-") else None
                    p = cfg.people.get(key)
                    f = cfg.out / "reels" / f"{key}.csv"
                    if not (p or spec) or not f.exists():
                        return self.send({"clips": [], "stale": False})
                    sigf = cfg.out / "reels" / f"{key}.sig"
                    now = search_clips(cfg, spec) if spec else reel_clips(cfg, p["name"])
                    stale = not sigf.exists() or ((cfg.out / "segments.csv").exists() and
                                                  sigf.read_text().strip() != clips_sig(now))
                    return self.send({"clips": list(csv.DictReader(open(f, encoding="utf-8"))), "stale": stale,
                                      "name": p["name"] if p else spec.get("title", key), "search": spec,
                                      "guesses": bool(spec.get("guesses") if spec else reel_opts(cfg, key).get("guesses"))})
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
                    return self.send(dict(file=r, size=st.st_size, meta=meta,
                                          described=memo(cfg, "desc", ("descriptions.csv",), read_descriptions, cfg).get(r, ""), date=dates.get(r, {}), paths=paths,
                                          duration=v["duration"] if v else None, faces=v["n"] if v else 0,
                                          dup=dupes(cfg).get(r, ""), excluded=r in excluded(cfg), transcript=lines,
                                          expected=sorted(expected(cfg).get(r, ()))))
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
                    clean = qs.get("clean") == "1"
                    dest = crop_path(cfg, qs["file"], qs["t"], qs["box"], clean)
                    if not dest.exists():
                        box = [float(x) for x in qs["box"].split()]
                        wh = [int(x) for x in qs["wh"].split()]
                        bad = dest.with_suffix(".failed")
                        if bad.exists():
                            return self.send(bad.read_text(), "text/plain", 404)
                        try:
                            ok = grab_face(cfg, src, float(qs["t"]), box, wh, dest, mark=not clean)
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
                if re.match(r"/[spfh]/", path):   # public links: never show Tigger's paths or errors to the world
                    return self.send("This video isn't available right now.", "text/plain; charset=utf-8", 404)
                if path.startswith("/api/"):   # say what went wrong; a bare 404 hides it
                    return self.send(f"{type(e).__name__}: {e}"[:300], "text/plain", 500)
            except Exception as e:
                log_error(cfg, "ui GET", path)
                if re.match(r"/[spfh]/", path):
                    return self.send("Something went wrong. Please try again later.", "text/plain; charset=utf-8", 500)
                return self.send(f"error: {type(e).__name__}: {e}"[:300] + " (details in errors.log)", "text/plain", 500)
            self.send("not found", "text/plain", 404)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0 or n > 60_000_000:
                raise ValueError("too big")
            return self.rfile.read(n)

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            HEAVY["at"] = 0.0   # you changed something: the next status works it all out again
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
                if path == "/api/logout_all":   # every browser that's logged in has to log in again
                    auth = read_auth(cfg)
                    if auth and not auth.get("locked"):
                        import secrets
                        auth["secret"] = secrets.token_hex(32)
                        f = auth_file(cfg)
                        tmp = f.with_name(f.name + ".part")
                        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        with os.fdopen(fd, "w") as fh:
                            json.dump(auth, fh)
                        os.replace(tmp, f)
                    return self.send({"ok": True})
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
                key = person_by_name(cfg, nm)
                if not key:
                    new_person_ok(cfg, j)
                    key = config_add_person(cfg.path, nm)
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
            if path == "/api/undo_day":   # take back every answer given on one day (e.g. while pictures were wrong)
                day = str(json.loads(self.body()).get("day", ""))
                if not re.fullmatch(r"\d{4}-\d\d-\d\d|unknown", day):
                    raise ValueError("a day like 2026-12-01")
                make_backup(cfg, "before-undo-" + day, force=True)   # so this can be undone too
                with CORR_LOCK:
                    f = cfg.out / "corrections.csv"
                    rows = list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []
                    keep = [x for x in rows if ((x.get("added") or "")[:10] or "unknown") != day]
                    write_csv(f, CORR_HEADER, [[x.get(k, "") for k in CORR_HEADER] for x in keep])
                start("match", ["match", str(cfg.path), "--then-others"])
                return self.send({"ok": True, "removed": len(rows) - len(keep)})
            if path == "/api/backup_now":
                d = make_backup(cfg, "by-hand", force=True)
                return self.send({"ok": True, "name": d.name})
            if path == "/api/restore":
                b = restore_backup(cfg, json.loads(self.body())["name"])
                console(f"restored the backup {b.name}", info=True)
                start("match", ["match", str(cfg.path), "--then-others"])
                return self.send({"ok": True})
            if path == "/api/share":   # a permanent link to one video, for family
                j = json.loads(self.body())
                inside_video(cfg, j["file"])
                tok = share_link(cfg, j["file"], str(j.get("note", ""))[:200])
                return self.send({"ok": True, "token": tok, "path": f"/s/{tok}"})
            m = re.fullmatch(r"/h/([A-Za-z0-9_-]{20,40})/answer", path)
            if m:   # a helper's answer: only yes/no, only about a face on their list
                sh = share_lookup(cfg, m.group(1))
                key = sh["file"][5:] if sh and sh["file"].startswith("help:") else None
                j = json.loads(self.body()[:2000] or b"{}")
                if not key or key not in cfg.people or j.get("verdict") not in ("yes", "no"):
                    return self.send({"ok": False}, code=404)
                g = next((x for x in help_items(cfg, key) if x["id"] == j.get("id")), None)
                if not g:
                    return self.send({"ok": False, "error": "already answered"}, code=409)
                add_correction(cfg, g["file"], float(g["peak_at"]), key, j["verdict"], g["box"])
                help_log(cfg, dict(token=m.group(1), file=g["file"], seconds=str(round(float(g["peak_at"]), 1)),
                                   person=key, verdict=j["verdict"], when=time.strftime("%Y-%m-%d %H:%M")))
                share_lookup(cfg, m.group(1), "downloads")   # counts answers
                rematch_later()
                return self.send({"ok": True})
            if path == "/api/help_link":   # make a link for a relative to help with one person
                j = json.loads(self.body())
                if j.get("key") not in cfg.people:
                    raise ValueError("unknown person")
                return self.send({"ok": True, "token": help_link(cfg, j["key"], str(j.get("who") or "there").strip())})
            if path == "/api/help_undo":   # take back everything one helper answered
                n = help_undo(cfg, json.loads(self.body())["token"])
                rematch_later(5)
                return self.send({"ok": True, "removed": n})
            if path == "/api/family":   # put things on the family page / take them off; or make its link
                j = json.loads(self.body())
                if j.get("link"):
                    with SHARE_LOCK:
                        rows = read_shares(cfg)
                        cur = next((x for x in rows if x["file"] == "family" and x.get("off") != "1"), None)
                    if not cur:
                        import secrets
                        tok = secrets.token_urlsafe(18)
                        with SHARE_LOCK:
                            rows = read_shares(cfg)
                            rows.append(dict(token=tok, file="family", created=time.strftime("%Y-%m-%d %H:%M"), note="",
                                             off="", views=0, downloads=0, last_used=""))
                            write_shares(cfg, rows)
                    return self.send({"ok": True})
                items = []
                for k, i in j.get("items", []):
                    if k == "video":
                        inside_video(cfg, i)
                    elif k != "reel" or not re.fullmatch(r"[\w-]+", i):
                        raise ValueError("bad item")
                    items.append((k, i))
                set_family(cfg, items, bool(j.get("on", True)))
                return self.send({"ok": True})
            if path == "/api/reel_guesses":   # a reel may use unconfirmed guesses (off by default)
                j = json.loads(self.body())
                key, on = str(j.get("key", "")), bool(j.get("on"))
                if key.startswith("search-"):
                    spec = reel_spec(cfg, key)
                    if spec is None:
                        raise ValueError("no such reel")
                    spec["guesses"] = on
                    (cfg.out / "reels" / f"{key}.json").write_text(json.dumps(spec), encoding="utf-8")
                elif key in cfg.people:
                    (cfg.out / "reels").mkdir(parents=True, exist_ok=True)
                    (cfg.out / "reels" / f"{key}.opts.json").write_text(json.dumps({"guesses": on}), encoding="utf-8")
                else:
                    raise ValueError("no such reel")
                start("reels", ["reels", str(cfg.path)])
                return self.send({"ok": True})
            if path == "/api/search_reel":   # a reel from any search (usually two or more names together)
                j = json.loads(self.body())
                names = {p["name"] for p in cfg.people.values()}
                people = [x for x in (j.get("people") or []) if x in names]
                anyof = [x for x in (j.get("anyof") or []) if x in names]
                without = [x for x in (j.get("without") or []) if x in names]
                spec = dict(title=str(j.get("title") or " & ".join(people) or j.get("q") or "Highlights")[:80],
                            q=str(j.get("q") or "")[:200], people=people, mode=j.get("mode") if j.get("mode") in
                            ("together", "video", "any") else "together")
                if anyof:
                    spec["anyof"] = anyof
                if without:
                    spec["without"] = without
                if not spec["q"] and not people and not anyof:
                    raise ValueError("search for some words or people first")
                rd = cfg.out / "reels"
                rd.mkdir(parents=True, exist_ok=True)
                key, n = "search-" + slug(spec["title"]), 2
                while (rd / f"{key}.json").exists() and reel_spec(cfg, key) != spec:
                    key, n = f"search-{slug(spec['title'])}{n}", n + 1
                (rd / f"{key}.json").write_text(json.dumps(spec), encoding="utf-8")
                start("reel", ["reel", key, str(cfg.path)])
                return self.send({"ok": True, "key": key})
            if path == "/api/person_page":   # a page about one person, for family
                j = json.loads(self.body())
                if j.get("key") not in cfg.people:
                    raise ValueError("unknown person")
                tok = person_page_link(cfg, j["key"], bool(j.get("guesses")))
                return self.send({"ok": True, "token": tok, "path": f"/p/{tok}",
                                  "videos": len(person_videos(cfg, j["key"], bool(j.get("guesses"))))})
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
            if path == "/api/expect":   # "X is in this video somewhere" (a hint for match)
                j = json.loads(self.body())
                inside_video(cfg, j["file"])
                if j["person"] not in cfg.people:
                    return self.send({"ok": False, "error": "no such person"}, code=400)
                on = bool(j.get("on", True))
                set_expected(cfg, j["file"], j["person"], on)
                if on and j["file"] in excluded(cfg):   # someone we know IS in it, after all
                    set_excluded(cfg, [j["file"]], False)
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
                j = json.loads(self.body())
                name = j["name"].strip()[:60]
                if not name:
                    raise ValueError("needs a name")
                if person_by_name(cfg, name):
                    return self.send({"ok": True, "key": person_by_name(cfg, name)})
                new_person_ok(cfg, j)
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
                    j["key"] = person_by_name(cfg, j["name"])
                    if not j["key"]:
                        new_person_ok(cfg, j)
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
                    k = str(j["person"])   # a person, or a search reel that has its saved search
                    if k not in cfg.people and not (re.fullmatch(r"search-[\w-]+", k)
                                                    and (cfg.out / "reels" / f"{k}.json").is_file()):
                        raise ValueError("unknown person")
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
                start("reel", ["reel", path[10:], str(cfg.path)])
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
                           "ui": {"play_cache_gb", "windows_path", "mac_path", "public_url", "family_title", "timezone"},
                           "notify": {"ntfy", "email_to", "email_from", "smtp_host", "smtp_port",
                                      "smtp_user", "smtp_password"}}
                if sec == "backup" and key == "dir":     # the one folder the page may set: checked first
                    if val:
                        d = check_backup_dir(cfg, str(val))
                        WRITABLE.append(Path(os.path.realpath(d)))   # checked above: the wall may write there now
                        USER_ROOTS.add((os.path.normpath(str(d)), os.path.realpath(d)))
                        d.mkdir(parents=True, exist_ok=True)
                        val = str(d)
                    config_set(cfg.path, sec, key, val)
                    reload()
                    return self.send({"ok": True})
                if sec == "backup" and key == "keep":
                    val = max(1, min(1000, int(val)))
                    allowed["backup"] = {"keep"}
                if key not in allowed.get(sec, ()):
                    raise ValueError("that setting can't be changed here")
                if sec == "ui" and key == "timezone":
                    val = check_timezone(str(val))
                    os.environ.pop("TZ", None)
                    use_timezone(val)   # this page and the jobs it starts, from now on
                if val == "__saved__":   # the placeholder for a secret the page never saw: keep the real one
                    return self.send({"ok": True})
                config_set(cfg.path, sec, key, val)
                reload()
                if sec == "transcribe" and key == "enabled" and val in (False, "false", 0):
                    stop("transcribe")   # off means off: free the CPU now (finished transcripts are kept)
                elif sec == "transcribe" and key == "enabled" and val in (True, "true", 1) and not alive("transcribe"):
                    start("transcribe", ["transcribe", str(cfg.path)])   # on means on: start now (one at a time)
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
                if not plausible_date(j["date"], "you"):
                    raise ValueError("that date is in the future")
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
                    want = [(x["file"], float(x["seconds"]), x["person"]) for x in j["rows"]]

                    def hit(r):   # the same answer (times are rounded when saved: match within 0.06 s)
                        try:
                            t = float(r["seconds"])
                        except ValueError:
                            return False
                        return any(r["file"] == f and r["person"] == pn and abs(t - s) < 0.06 for f, s, pn in want)
                    f = cfg.out / "corrections.csv"
                    rows = list(csv.DictReader(open(f, encoding="utf-8")))
                    keep = [r for r in rows if not hit(r)]
                    if j.get("reject"):   # ✕ on a face they'd confirmed: it's NOT them, so it goes back into play
                        stamp = time.strftime("%Y-%m-%d %H:%M")
                        keep += [dict(r, verdict="no", added=stamp) for r in rows if hit(r) and r["verdict"] == "yes"]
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
    timer = {}

    def rematch_later(delay=60):   # answers from a helper link: one re-match once they pause
        import threading as th
        if timer.get("t"):
            timer["t"].cancel()

        def go():
            if not alive("match"):
                start("match", ["match", str(cfg.path), "--then-others"])
        timer["t"] = th.Timer(delay, go)
        timer["t"].daemon = True
        timer["t"].start()

    def daily_backup():   # once a day, while the page is up (skipped when nothing changed)
        while True:
            try:
                b = list_backups(cfg)
                if not b or time.time() - b[0].stat().st_mtime > 86400:
                    d = make_backup(cfg)
                    if d:
                        console(f"backed up your answers, people and refs to {d}", info=True)
            except Exception:
                log_error(cfg, "daily backup")
            time.sleep(3600)
    threading.Thread(target=daily_backup, daemon=True).start()
    srv = Server((a.host, a.port), H)
    shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"facefind is open at  http://{shown}:{a.port}   (Ctrl-C to close it)")
    if a.host == "0.0.0.0":
        print(f"Other machines at home: http://{HOST}:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed. (Anything you started from the page keeps running.)")


def ui_html():
    """The web page lives in facefind_ui.html next to this file (read fresh, so an edit shows on reload)."""
    return Path(__file__).resolve().with_name("facefind_ui.html").read_text(encoding="utf-8")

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


def on_this_day(cfg, today=None, widen=3):
    """Videos filmed on this day in earlier years (real dates only: not file times). If none, this week.
    -> (how: 'today'|'this week', [dict(file, date, years_ago, title, place, people, thumbnail, best_at)])"""
    import datetime as dt
    today = today or dt.date.today()
    f = cfg.out / "dates.csv"
    rows = [x for x in csv.DictReader(open(f, encoding="utf-8"))] if f.exists() else []
    cands = []
    for x in rows:
        m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", x.get("date", ""))
        if not m or x.get("source") == "file time" or int(m.group(1)) >= today.year:
            continue
        try:
            d = dt.date(today.year, int(m.group(2)), int(m.group(3)))
        except ValueError:   # 29 February
            d = dt.date(today.year, 2, 28)
        cands.append((abs((d - today).days), x["file"], x["date"], int(m.group(1))))
    how, pick = "today", [c for c in cands if c[0] == 0]
    if not pick:
        how, pick = "this week", [c for c in cands if c[0] <= widen]
    skip = excluded(cfg) | set(dupes(cfg))
    pick = sorted((c for c in pick if c[1] not in skip), key=lambda c: c[3])
    who, thumb = {}, {}
    sf = cfg.out / "summary.csv"
    if sf.exists():
        for x in csv.DictReader(open(sf, encoding="utf-8")):
            who.setdefault(x["file"], []).append(x["person"])
            if x.get("thumbnail") and x["file"] not in thumb:
                thumb[x["file"]] = (x["thumbnail"], x.get("best_at", ""))
    cat = read_catalog(cfg)
    return how, [dict(file=fl, date=date, years_ago=today.year - y, title=cat.get(fl, {}).get("title", ""),
                      place=cat.get(fl, {}).get("place", ""), people=who.get(fl, []),
                      thumbnail=thumb.get(fl, ("", ""))[0], best_at=thumb.get(fl, ("", ""))[1])
                 for _, fl, date, y in pick[:30]]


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


def person_page_link(cfg, key, guesses=False):
    """A permanent link to a page about one person (their videos: confirmed ones, or guesses too)."""
    import secrets
    tag = "person:" + key
    with SHARE_LOCK:
        rows = read_shares(cfg)
        for r in rows:
            if r["file"] == tag and r.get("off") != "1":
                r["note"] = "guesses" if guesses else ""
                write_shares(cfg, rows)
                return r["token"]
        tok = secrets.token_urlsafe(18)
        rows.append(dict(token=tok, file=tag, created=time.strftime("%Y-%m-%d %H:%M"), note="guesses" if guesses else "",
                         off="", views=0, downloads=0, last_used=""))
        write_shares(cfg, rows)
        return tok


def person_videos(cfg, key, guesses=False):
    """The videos a person page shows, oldest first: [(file, start seconds, date)]. Confirmed (✓) ones only,
    unless guesses: then everything facefind matched too. Never ones marked 'nobody we know' or duplicates."""
    name = cfg.people[key]["name"]
    yes = {}
    for c in read_corrections(cfg):
        if c["person"] in (key, name) and c["verdict"] == "yes":
            yes[c["file"]] = min(yes.get(c["file"], 1e9), float(c["seconds"]))
    found = {}
    sf = cfg.out / "segments.csv"
    if sf.exists():
        for g in csv.DictReader(open(sf, encoding="utf-8")):
            if g["person"] == name:
                found[g["file"]] = min(found.get(g["file"], 1e9), hms_to_s(g["start"]))
    pick = dict(found) if guesses else {}
    pick.update({f: min(t, found.get(f, t)) for f, t in yes.items()})
    skip = excluded(cfg) | set(dupes(cfg))
    dates = {}
    df = cfg.out / "dates.csv"
    if df.exists():
        dates = {x["file"]: x["date"] for x in csv.DictReader(open(df, encoding="utf-8")) if x.get("source") != "file time"}
    return sorted(((f, max(0.0, t - 2), dates.get(f, "")) for f, t in pick.items() if f not in skip),
                  key=lambda x: (x[2] or "9999", x[0]))


_MEMO = {}


def memo(cfg, name, files, fn, *args):
    """fn(*args), recomputed only when one of these out/ files changes (or after 10 minutes)."""
    stamp = tuple((cfg.out / f).stat().st_mtime if (cfg.out / f).exists() else 0 for f in files)
    k = (name, str(cfg.out), args)
    hit = _MEMO.get(k)
    if hit and hit[0] == stamp and time.time() - hit[1] < 600:
        return hit[2]
    v = fn(*args)
    if len(_MEMO) > 200:
        _MEMO.clear()
    _MEMO[k] = (stamp, time.time(), v)
    return v


ANSWER_FILES = ("segments.csv", "corrections.csv", "excluded.csv", "expected.csv", "duplicates.csv", "dates.csv", "family.csv",
                "catalog.csv", "review_later.csv")


def help_link(cfg, key, who):
    """A link that lets one relative answer 'is this <person>?' for facefind's guesses, and nothing else."""
    import secrets
    tok = secrets.token_urlsafe(18)
    with SHARE_LOCK:
        rows = read_shares(cfg)
        rows.append(dict(token=tok, file="help:" + key, created=time.strftime("%Y-%m-%d %H:%M"), note=who[:60],
                         off="", views=0, downloads=0, last_used=""))
        write_shares(cfg, rows)
    return tok


def help_items(cfg, key):
    """The faces a helper is asked about: facefind's unchecked guesses of this person, surest first."""
    import hashlib
    name = cfg.people[key]["name"]
    items = [g for grp in review_groups(cfg) if grp["person"] == name for g in grp["items"]]
    items.sort(key=lambda g: -float(g["peak_score"]))
    for g in items:
        g["id"] = hashlib.sha1(f"{g['file']}|{g['peak_at']}|{g['box']}".encode()).hexdigest()[:12]
    return items


HELP_LOG = ["token", "file", "seconds", "person", "verdict", "when"]


def help_log(cfg, row):
    f = cfg.out / "helpers.csv"
    new = not f.exists()
    may_write(f)
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HELP_LOG)
        w.writerow([row[k] for k in HELP_LOG])


def help_undo(cfg, token):
    """Take back every answer given through one helper link."""
    f = cfg.out / "helpers.csv"
    if not f.exists():
        return 0
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    mine = {(r["file"], r["seconds"], r["person"]) for r in rows if r["token"] == token}
    with CORR_LOCK:
        cf = cfg.out / "corrections.csv"
        cor = list(csv.DictReader(open(cf, encoding="utf-8"))) if cf.exists() else []
        keep = [c for c in cor if (c["file"], c["seconds"], c["person"]) not in mine]
        write_csv(cf, CORR_HEADER, [[c.get(k, "") for k in CORR_HEADER] for c in keep])
    write_csv(f, HELP_LOG, [[r[k] for k in HELP_LOG] for r in rows if r["token"] != token])
    return len(cor) - len(keep)


def help_page_html(cfg, key, tok, items, who):
    import html
    e = html.escape
    name = e(cfg.people[key]["name"])
    cards = "".join(f"""<div class="c" id="c{g['id']}"><img loading="lazy" src="/h/{tok}/f/{g['id']}" alt="">
      <div class="b"><button onclick="a('{g['id']}','yes')">Yes, {name}</button><button class="n" onclick="a('{g['id']}','no')">No</button>
      <button class="s" onclick="a('{g['id']}','skip')">Not sure</button></div></div>""" for g in items[:30])
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>Is this {name}?</title><style>body{{font:16px system-ui,sans-serif;background:#f6f5f1;color:#222;
margin:0;padding:16px}}@media(prefers-color-scheme:dark){{body{{background:#1c1c1c;color:#eee}}}}main{{max-width:1000px;margin:auto}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}}.c img{{width:100%;aspect-ratio:1;object-fit:contain;
background:#000;border-radius:10px}}.b{{display:flex;gap:6px;margin-top:6px}}button{{flex:1;font:inherit;padding:10px 4px;border:0;
border-radius:8px;background:#2e6e5e;color:#fff;cursor:pointer}}button.n{{background:#c0603a}}button.s{{background:#888}}
.done{{opacity:.35}}.m{{opacity:.7}}</style></head><body><main><h2 style="margin:4px 0">Is this {name}?</h2>
<p class="m">Hi {e(who)}! These are faces from family videos that might be {name} (the face in the yellow box). Tap an answer for each;
“Not sure” is fine. Thank you!</p><div class="g">{cards or '<p>Nothing to look at right now. Thank you!</p>'}</div>
<p class="m" id="more" hidden>All done on this page. <a href="">Load more</a></p></main><script>
let left={min(30, len(items))};async function a(id,v){{const c=document.getElementById('c'+id);c.classList.add('done');
c.querySelectorAll('button').forEach(b=>b.disabled=true);if(v!=='skip'){{await fetch('/h/{tok}/answer',{{method:'POST',
headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{id,verdict:v}})}})}}if(--left<=0)document.getElementById('more').hidden=false}}
</script></body></html>"""


FAMILY_COLS = ["kind", "id", "added"]   # kind: video (id = file) or reel (id = reel key)


def read_family(cfg):
    f = cfg.out / "family.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def set_family(cfg, items, on):
    """Put videos/reels on the family page, or take them off. items = [(kind, id)]."""
    with SHARE_LOCK:
        rows = read_family(cfg)
        have = {(x["kind"], x["id"]) for x in rows}
        if on:
            rows += [dict(kind=k, id=i, added=time.strftime("%Y-%m-%d %H:%M")) for k, i in items if (k, i) not in have]
        else:
            drop = set(items)
            rows = [x for x in rows if (x["kind"], x["id"]) not in drop]
        write_csv(cfg.out / "family.csv", FAMILY_COLS, [[x[k] for k in FAMILY_COLS] for x in rows])


def family_items(cfg):
    """What the family page shows: (reels [key], videos [(file, date)] oldest first), skipping gone ones."""
    rows = read_family(cfg)
    reels = [x["id"] for x in rows if x["kind"] == "reel" and (cfg.out / "reels" / f"{x['id']}.mp4").exists()]
    dates = {}
    df = cfg.out / "dates.csv"
    if df.exists():
        dates = {x["file"]: x["date"] for x in csv.DictReader(open(df, encoding="utf-8")) if x.get("source") != "file time"}
    vids = []
    for x in rows:
        if x["kind"] == "video":
            try:
                if inside_video(cfg, x["id"]).exists():
                    vids.append((x["id"], dates.get(x["id"], "")))
            except (ValueError, OSError):
                pass
    vids.sort(key=lambda v: (v[1] or "9999", v[0]))
    return reels, vids


def family_page_html(cfg, tok, reels, vids):
    import html
    e = html.escape
    title = e(cfg.ui.get("family_title") or "Our home videos")
    cat = read_catalog(cfg)
    names = {k: p["name"] for k, p in cfg.people.items()}
    seen = {}
    for c in read_corrections(cfg):   # only people you've confirmed: a wrong guess never becomes a name here
        if c["verdict"] == "yes":
            seen.setdefault(c["file"], set()).add(names.get(c["person"], c["person"]))
    desc = memo(cfg, "desc", ("descriptions.csv",), read_descriptions, cfg)
    rtitle = lambda k: (reel_spec(cfg, k) or {}).get("title") if k.startswith("search-") else names.get(k, k)
    rh = "".join(f"""<div class="v"><video controls preload="metadata" playsinline src="/f/{tok}/r/{i}"></video>
      <div><b>{e(rtitle(k) or k)}</b> <a href="/f/{tok}/r/{i}?dl=1">⬇ download</a></div></div>""" for i, k in enumerate(reels))
    years, body = {}, ""
    for i, (f, d) in enumerate(vids):
        years.setdefault(d[:4] if d[:4].isdigit() else "", []).append((i, f, d))
    for y in sorted(years, key=lambda y: y or "9999"):
        body += f"<h2>{e(y or 'Date unknown')}</h2><div class='grid'>"
        for i, f, d in years[y]:
            m = cat.get(f, {})
            who = ", ".join(sorted(seen.get(f, [])))
            body += f"""<div class="v"><video controls preload="none" playsinline src="/f/{tok}/v/{i}"></video><div>
              <b>{e(m.get("title") or Path(f).stem)}</b> <span class="m">{e(" · ".join(x for x in (nice_date(d), m.get("place", "")) if x))}</span>
              {f'<div class="m">{e(who)}</div>' if who else ''}
              {f'<div class="m" style="font-size:14px">{e(desc.get(f, ""))}</div>' if desc.get(f) else ''}<a href="/f/{tok}/v/{i}?dl=1">⬇ download</a></div></div>"""
        body += "</div>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{title}</title><style>body{{font:16px system-ui,sans-serif;background:#f6f5f1;color:#222;
margin:0;padding:16px}}@media(prefers-color-scheme:dark){{body{{background:#1c1c1c;color:#eee}}}}main{{max-width:1100px;margin:auto}}
h1{{margin:4px 0 12px}}.m{{opacity:.7}}video{{width:100%;border-radius:10px;background:#000}}.grid{{display:grid;
grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px}}.v div{{margin-top:4px}}a{{color:#2e6e5e}}</style></head>
<body><main><h1>{title}</h1>{f'<h2>Highlights</h2><div class="grid">{rh}</div>' if reels else ''}{body or '<p class="m">Nothing here yet.</p>'}
</main></body></html>"""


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


def person_page_html(cfg, key, tok, vids):
    import html
    e = html.escape
    p = cfg.people[key]
    about = read_about(cfg).get(key, {})
    yrs = sorted(d[:4] for _, _, d in vids if d[:4].isdigit())
    years = (f"Home videos from {yrs[0]} to {yrs[-1]}" if yrs[0] != yrs[-1] else f"Home videos from {yrs[0]}") if yrs else ""
    cat = read_catalog(cfg)
    has_pic = person_picture_file(cfg, key) is not None
    reel = (cfg.out / "reels" / f"{key}.mp4").exists()
    items = "".join(f"""<div class="v"><video controls preload="none" playsinline src="/p/{tok}/v/{i}#t={t:.0f}"></video>
      <div><b>{e(cat.get(f, {}).get("title") or Path(f).stem)}</b> <span class="m">{e(" · ".join(x for x in (d, cat.get(f, {}).get("place", "")) if x))}</span>
      <a href="/p/{tok}/v/{i}?dl=1">⬇ download</a></div></div>""" for i, (f, t, d) in enumerate(vids))
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{e(p["name"])}</title><style>body{{font:16px system-ui,sans-serif;background:#f6f5f1;color:#222;
margin:0;padding:16px}}@media(prefers-color-scheme:dark){{body{{background:#1c1c1c;color:#eee}}}}main{{max-width:980px;margin:auto}}
header{{display:flex;gap:20px;align-items:center;flex-wrap:wrap;margin-bottom:16px}}header img{{width:140px;height:140px;object-fit:cover;border-radius:50%}}
h1{{margin:0;font-size:34px}}.m{{opacity:.7}}video{{width:100%;border-radius:10px;background:#000}}.grid{{display:grid;
grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px}}.v div{{margin-top:4px}}a{{color:#2e6e5e}}
p.notes{{white-space:pre-wrap;max-width:70ch}}</style></head><body><main>
<header>{f'<img src="/p/{tok}/pic" alt="">' if has_pic else ''}<div><h1>{e(p["name"])}</h1>
<div class="m">{e(years)}</div></div></header>
{f'<p class="notes">{e(about["notes"])}</p>' if about.get("notes") else ''}
{f'<h2>Highlights</h2><video controls preload="metadata" playsinline src="/p/{tok}/reel"></video><p><a href="/p/{tok}/reel?dl=1">⬇ download the highlights</a></p>' if reel else ''}
<h2>{len(vids)} video{'s' if len(vids) != 1 else ''}</h2><div class="grid">{items or '<p class="m">None yet.</p>'}</div>
</main></body></html>"""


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


# ======================================================================= backups

BACKUP_OUT = ["family.csv", "corrections.csv", "people.csv", "catalog.csv", "shares.csv", "dates.csv", "excluded.csv", "expected.csv",
              "review_later.csv", "dup_choices.csv", "moved.csv", "helpers.csv", "others/later"]
SYSTEM_DIRS = ["/etc", "/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/lib", "/usr/libexec", "/lib", "/boot",
               "/dev", "/proc", "/sys", "/root", "/var/db", "/var/run", "/usr/local/etc", "/usr/local/bin",
               "/usr/local/sbin", "/usr/local/lib"]


def backup_dir(cfg):
    return Path(cfg.backup.get("dir") or cfg.path.parent / "backups")


def check_backup_dir(cfg, d):
    """A folder the page may set for backups: a full path, not a system folder, not inside the videos."""
    p = Path(d)
    if not p.is_absolute() or ".." in p.parts:
        raise ValueError("use a full path, like /tank/backups/facefind")
    real = Path(os.path.realpath(p))
    if any(real == Path(x) or Path(x) in real.parents for x in SYSTEM_DIRS) or real == Path("/"):
        raise ValueError("not a system folder")
    if any(real == r.resolve() or r.resolve() in real.parents for _, r in cfg.roots):
        raise ValueError("not inside the videos (they're read-only)")
    if p.exists() and (p.is_symlink() or not p.is_dir()):
        raise ValueError("that's not a plain folder")
    return p


def backup_sources(cfg):
    """(path, name inside the backup) for everything you've put work into."""
    out = [(cfg.out / x, "out/" + x) for x in BACKUP_OUT]
    out += [(p["refs"], f"refs/{k}") for k, p in cfg.people.items()]
    out += [(cfg.path, "config/" + cfg.path.name), (auth_file(cfg), "config/facefind.auth")]
    return [(src, name) for src, name in out if src.exists()]


def _newest(paths):
    t = 0
    for p in paths:
        for f in ([p] if p.is_file() else p.rglob("*")):
            try:
                t = max(t, f.stat().st_mtime)
            except OSError:
                pass
    return t


def list_backups(cfg):
    d = backup_dir(cfg)
    return sorted((x for x in d.iterdir() if x.is_dir() and not x.name.endswith(".part")), reverse=True) \
        if d.is_dir() else []


def make_backup(cfg, why="daily", force=False):
    """Copy your answers, people, notes, refs and config into backups/<date time>/ (atomically).
    Skipped when nothing changed since the newest backup. Keeps [backup] keep (30) of them."""
    src = backup_sources(cfg)
    old = list_backups(cfg)
    if not force and old and _newest([s for s, _ in src]) <= old[0].stat().st_mtime:
        return None
    dest = backup_dir(cfg) / (time.strftime("%Y-%m-%d_%H%M%S") + ("" if why == "daily" else "_" + why))
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    for s, name in src:
        t = part / name
        t.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if s.is_dir() else shutil.copy2)(s, t)
    os.chmod(part, 0o700)   # it holds the password hash and your notes
    os.replace(part, dest)
    for x in list_backups(cfg)[int(cfg.backup.get("keep", 30)):]:   # oldest go
        shutil.rmtree(x, ignore_errors=True)
    return dest


def restore_backup(cfg, name):
    """Put a backup back. The current state is backed up first, so this can be undone too."""
    b = backup_dir(cfg) / Path(name).name
    if not b.is_dir() or b.name.endswith(".part"):
        raise ValueError("no such backup")
    make_backup(cfg, "before-restore", force=True)
    for s, n in backup_sources(cfg) + [(cfg.out / x, "out/" + x) for x in BACKUP_OUT] + \
            [(p["refs"], f"refs/{k}") for k, p in cfg.people.items()]:
        src = b / n
        if not src.exists():
            continue
        if src.is_dir():
            shutil.rmtree(s, ignore_errors=True)
            shutil.copytree(src, s)
        else:
            if not s.parent.is_dir():
                s.parent.mkdir(parents=True)
            shutil.copy2(src, s)
    return b


def cmd_backup(cfg, a):
    if a.restore:
        print(f"Restored {restore_backup(cfg, a.restore)} (what was there before is in a 'before-restore' backup).")
        return
    if a.list:
        for x in list_backups(cfg):
            print(x.name)
        return
    d = make_backup(cfg, "by-hand", force=True)
    print(f"Backed up to {d}")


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
    p = cmd("backup", "back up your answers, people, notes and refs (the page does this daily by itself)")
    p.add_argument("--list", action="store_true", help="list backups")
    p.add_argument("--restore", metavar="NAME", help="put a backup back (the current state is backed up first)")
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
    p.add_argument("--captions", action="store_true", help="burn the date and file name into every clip (off: the cards between videos say when)")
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
    use_timezone(str(cfg.ui.get("timezone", "")).strip())
    if a.command not in ("ui", "status", "doctor", "report"):
        if not sys.stdout.isatty():   # a job started from the page: its log gets times on every line
            sys.stdout, sys.stderr = Stamp(sys.stdout), Stamp(sys.stderr)
        sys.stdout = Tee(sys.stdout, cfg.out / "facefind.log", f"[{a.command}] ")
        sys.stderr = Tee(sys.stderr, cfg.out / "facefind.log", f"[{a.command}!] ")
    {"refs": cmd_refs, "scan": cmd_scan, "match": cmd_match, "transcribe": cmd_transcribe,
     "index": cmd_index, "models": cmd_models, "doctor": cmd_doctor, "status": cmd_status,
     "reel": cmd_reel, "plex": cmd_plex, "others": cmd_others, "report": cmd_report, "password": cmd_password, "backup": cmd_backup, "thumbs": cmd_thumbs, "reels": cmd_reels, "process": cmd_process,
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
