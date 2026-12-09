"""Regression tests: each one is a bug that really happened (or the rule that fixed it).

Run from the repo:   python3 -m unittest discover -s tests -v
Only the standard library, numpy and facefind's own needs; no test data, no network.
Tests that need ffmpeg or the face models skip themselves when those aren't there.
"""
import csv
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("facefind", ROOT / "facefind.py")
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)


def unit(rng, n, base, noise):
    e = base + rng.normal(scale=noise, size=(n, 128))
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


class Library:
    """A throwaway facefind setup: config, empty videos folder, out/."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="facefind_test_"))
        (self.dir / "vids").mkdir()
        (self.dir / "refs" / "dad").mkdir(parents=True)
        self.cfg_path = self.dir / "facefind.toml"
        self.cfg_path.write_text('videos = "vids"\nout = "out"\nmodels = "models"\n\n'
                                 '[people.dad]\nname = "Dad"\n', encoding="utf-8")
        self.cfg = ff.Cfg(self.cfg_path)
        self.cfg.out.mkdir(parents=True, exist_ok=True)

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestRules(unittest.TestCase):
    def test_added_time_tolerates_missing_and_odd_values(self):
        # a corrections row with an empty 'added' took the whole page down (500 on /api/status)
        self.assertEqual(ff.added_time(""), 0)
        self.assertEqual(ff.added_time(None), 0)
        self.assertEqual(ff.added_time("garbage"), 0)
        self.assertGreater(ff.added_time("2026-12-01 13:49"), 0)
        self.assertGreater(ff.added_time("2026-12-01"), 0)

    def test_person_score_needs_several_close_refs(self):
        # with many refs, a stranger close to ONE of them by chance must not score like a real match
        S = np.array([[0.9, 0.1, 0.1, 0.1],     # close to one ref only
                      [0.6, 0.6, 0.6, 0.1]], np.float32)
        s = ff.person_score(S)
        self.assertAlmostEqual(float(s[0]), (0.9 + 0.1 + 0.1) / 3, places=5)
        self.assertGreater(s[1], s[0])
        self.assertEqual(float(ff.person_score(np.array([[0.7]], np.float32))[0]), np.float32(0.7))  # one ref: itself

    def test_drop_outliers_sets_aside_a_wrong_tag_but_keeps_baby_photos(self):
        rng = np.random.default_rng(1)
        adult, baby = rng.normal(size=128), rng.normal(size=128)
        R = np.concatenate([unit(rng, 8, adult, .6), unit(rng, 3, baby, .5), unit(rng, 1, rng.normal(size=128), .01)])
        lib = Library()
        try:
            cfg = types.SimpleNamespace(ref_agree=0.30, people={"dad": {"name": "Dad"}}, out=lib.cfg.out)
            rows = {"dad": [{"file": f"v{i}.mp4", "seconds": str(i)} for i in range(6)]}   # the last 6 are ✓ answers
            refs = {"dad": R.copy()}
            ff.drop_outliers(cfg, refs, rows)
            self.assertEqual(len(refs["dad"]), 11)                       # only the stranger went
            unused = list(csv.DictReader(open(lib.cfg.out / "unused_refs.csv")))
            self.assertEqual([(u["file"], u["seconds"]) for u in unused], [("v5.mp4", "5")])
        finally:
            lib.close()

    def test_facelike_drops_small_unsure_and_odd_shaped_boxes(self):
        cfg = types.SimpleNamespace(min_face=36, min_score=0.8)
        d = {"box": np.array([[0, 0, 80, 90],    # fine
                              [0, 0, 20, 24],    # too small
                              [0, 0, 80, 90],    # not sure it's a face
                              [0, 0, 200, 60]],  # long thin box: not face-shaped
                             np.float32),
             "score": np.array([0.95, 0.95, 0.6, 0.95], np.float32)}
        self.assertEqual(ff.facelike(cfg, d).tolist(), [True, False, False, False])

    def test_seek_args_land_on_the_exact_frame(self):
        # a plain fast seek lands on a keyframe in .mts/.ts files: the wrong picture
        before, after = ff.seek_args(100.0)
        self.assertEqual(before, ["-ss", "97.00", "-i"])
        self.assertEqual(after, ["-ss", "3.00"])
        self.assertEqual(ff.seek_args(1.0)[0][1], "0.00")   # never before the start

    def test_console_shows_a_repeated_error_once_a_minute(self):
        msgs = []
        real = sys.stderr
        sys.stderr = types.SimpleNamespace(write=msgs.append, flush=lambda: None)
        try:
            for _ in range(5):
                ff.console("test: same problem again")
        finally:
            sys.stderr = real
        self.assertEqual(sum("same problem again" in m for m in msgs), 1)


class TestCorrections(unittest.TestCase):
    def test_answers_saved_at_the_same_moment_all_arrive_intact(self):
        # parallel saves could interleave and leave a broken row (e.g. with no 'added' time)
        lib = Library()
        try:
            ts = [threading.Thread(target=ff.add_correction, args=(lib.cfg, "a.mp4", i, "dad", "no"))
                  for i in range(60)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            rows = list(csv.DictReader(open(lib.cfg.out / "corrections.csv", encoding="utf-8")))
            self.assertEqual(len(rows), 60)
            self.assertTrue(all(r["verdict"] == "no" and r["added"] for r in rows))
        finally:
            lib.close()


class TestBackups(unittest.TestCase):
    def test_backup_restore_and_undo(self):
        lib = Library()
        try:
            cfg, o = lib.cfg, lib.cfg.out
            ff.add_correction(cfg, "a.mp4", 5, "dad", "yes")
            (lib.dir / "refs" / "dad" / "p1.jpg").write_bytes(b"photo")
            ff.save_about(cfg, "dad", {"notes": "loved the lake"})
            b1 = ff.make_backup(cfg)
            self.assertTrue((b1 / "out" / "corrections.csv").exists())
            self.assertTrue((b1 / "refs" / "dad" / "p1.jpg").exists())
            self.assertTrue((b1 / "config" / "facefind.toml").exists())
            self.assertEqual(b1.parent, lib.dir / "backups")              # next to the config by default
            self.assertIsNone(ff.make_backup(cfg))                         # nothing changed: no new copy
            # disaster: answers wiped, a photo deleted
            (o / "corrections.csv").write_text("file,seconds,time,person,verdict,added,box\n")
            (lib.dir / "refs" / "dad" / "p1.jpg").unlink()
            ff.restore_backup(cfg, b1.name)
            self.assertEqual(len(ff.read_corrections(cfg)), 1)
            self.assertTrue((lib.dir / "refs" / "dad" / "p1.jpg").exists())
            self.assertEqual(ff.read_about(cfg)["dad"]["notes"], "loved the lake")
            undo = [b for b in ff.list_backups(cfg) if b.name.endswith("before-restore")]
            self.assertEqual(len(undo), 1)                                # the wiped state was kept too
            self.assertEqual(len(ff.read_corrections(types.SimpleNamespace(out=undo[0] / "out"))), 0)
        finally:
            lib.close()

    def test_keeps_only_the_newest(self):
        lib = Library()
        try:
            lib.cfg.backup = {"keep": 3}
            for i in range(5):
                ff.make_backup(lib.cfg, f"n{i}", force=True)
                time.sleep(1.01)
            self.assertEqual(len(ff.list_backups(lib.cfg)), 3)
        finally:
            lib.close()

    def test_backup_folder_must_be_safe(self):
        lib = Library()
        try:
            for bad in ("/etc", "/etc/facefind", "relative/dir", str(lib.dir / "vids" / "b"), "/", "/root/x",
                        "/tmp/../etc"):
                with self.assertRaises(ValueError, msg=bad):
                    ff.check_backup_dir(lib.cfg, bad)
            ff.check_backup_dir(lib.cfg, str(lib.dir / "elsewhere"))
        finally:
            lib.close()


class TestOnThisDay(unittest.TestCase):
    def test_same_day_earlier_years_real_dates_only(self):
        import datetime as dt
        lib = Library()
        try:
            ff.write_csv(lib.cfg.out / "dates.csv", ["file", "date", "source"], [
                ["xmas98.mp4", "1998-12-02", "name"], ["xmas05.mp4", "2005-12-02", "you"],
                ["copied.mp4", "2010-12-02", "file time"],      # just when the file was copied: not shown
                ["june.mp4", "2001-06-01", "name"], ["thisyear.mp4", "2026-12-02", "name"],
                ["nearby.mp4", "2003-12-04", "metadata"]])
            how, items = ff.on_this_day(lib.cfg, dt.date(2026, 12, 2))
            self.assertEqual(how, "today")
            self.assertEqual([(i["file"], i["years_ago"]) for i in items], [("xmas98.mp4", 28), ("xmas05.mp4", 21)])
            how, items = ff.on_this_day(lib.cfg, dt.date(2026, 12, 5))   # nothing that day: this week instead
            self.assertEqual((how, [i["file"] for i in items]), ("this week", ["xmas98.mp4", "nearby.mp4", "xmas05.mp4"]))
            ff.write_csv(lib.cfg.out / "dates.csv", ["file", "date", "source"], [["leap.mp4", "2000-02-29", "name"]])
            self.assertEqual(len(ff.on_this_day(lib.cfg, dt.date(2026, 2, 28))[1]), 1)   # leap day shows on the 28th
        finally:
            lib.close()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class TestReelIntro(unittest.TestCase):
    def test_title_slide_matches_the_clips(self):
        lib = Library()
        try:
            ff.save_about(lib.cfg, "dad", {"died": "2019", "relation": "Rory's father: it's \"Tom\" 100%"})
            dest = lib.dir / "intro.mp4"
            n = ff.make_intro(lib.cfg, "dad", [("1989-06-01", "a.mp4", 0, 10), ("2003", "b.mp4", 0, 20)], dest)
            self.assertEqual(n, 5.0)                    # quotes, colons, % in the text don't break it
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                              str(dest)], capture_output=True, text=True).stdout)
            v = next(x for x in info["streams"] if x["codec_type"] == "video")
            a = next(x for x in info["streams"] if x["codec_type"] == "audio")
            # the same as every clip, or joining them without re-encoding breaks
            self.assertEqual((v["codec_name"], v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"]),
                             ("h264", 1280, 720, "yuv420p", "30/1"))
            self.assertEqual((a["codec_name"], a["sample_rate"], a["channels"]), ("aac", "48000", 2))
            self.assertAlmostEqual(float(info["format"]["duration"]), 5.0, delta=0.15)
        finally:
            lib.close()


class TestReelCards(unittest.TestCase):
    def test_wording(self):
        self.assertEqual(ff.nice_date("2004-12-25"), "December 25, 2004")
        self.assertEqual(ff.nice_date("2004-12"), "December 2004")
        self.assertEqual(ff.nice_date("2004"), "2004")
        lib = Library()
        try:
            seen = []
            real = ff.make_slide
            ff.make_slide = lambda cfg, lines, dest, pic=None, secs=5.0: (seen.append([t for t, _, _ in lines]), secs)[1]
            try:
                ff.save_about(lib.cfg, "dad", {"died": "2019", "relation": "Rory's father"})
                ff.make_intro(lib.cfg, "dad", [("1989-06-01", "a.mp4", 0, 10), ("2003", "b.mp4", 0, 20)], lib.dir / "x")
                ff.write_catalog(lib.cfg, [{"file": "b.mp4", "title": "Lake day", "place": "Tahoe"}])
                ff.make_card(lib.cfg, "2003-07-04", "b.mp4", lib.dir / "y")
            finally:
                ff.make_slide = real
            intro, card = seen
            self.assertFalse(any("2019" in t for t in intro))          # a celebration, not a headstone
            self.assertIn("Home videos from 1989 to 2003", intro)
            self.assertFalse(any("father" in t for t in intro))         # a person, not a role
            self.assertEqual(card, ["July 4, 2003", "Lake day · Tahoe"])
        finally:
            lib.close()


class TestSearchReel(unittest.TestCase):
    def test_two_names_together_become_clips(self):
        lib = Library()
        try:
            cfg = lib.cfg
            ff.write_csv(cfg.out / "index.csv", ["file", "start", "end", "type", "who", "said"], [
                ["a.mp4", "0:00:10", "0:00:40", "face", "Tom", ""], ["a.mp4", "0:00:30", "0:01:00", "face", "Rory", ""],
                ["b.mp4", "0:00:05", "0:00:50", "face", "Rory", ""],                   # Rory alone: not in the reel
                ["c.mp4", "0:02:00", "0:02:20", "face", "Tom", ""], ["c.mp4", "0:02:10", "0:05:00", "face", "Rory", ""],
                ["c.mp4", "0:02:12", "0:02:15", "speech", "", "Happy birthday!"]])
            ff.write_csv(cfg.out / "dates.csv", ["file", "date", "source"],
                         [["a.mp4", "2001-07-04", "name"], ["c.mp4", "1995-12-25", "you"]])
            clips = ff.search_clips(cfg, {"people": ["Tom", "Rory"], "guesses": True})
            self.assertEqual([c[1] for c in clips], ["c.mp4", "a.mp4"])        # oldest first, never b.mp4
            d, f, st, ln = clips[1]
            # together from 0:30 to 0:42 (Tom's last frame + the scan interval), padded 2 s each side
            self.assertEqual((st, round(ln)), (28.0, 16))
            clips = ff.search_clips(cfg, {"people": ["Tom", "Rory"], "q": "birthday", "guesses": True})   # names AND words
            self.assertEqual([(c[1], c[2]) for c in clips], [("c.mp4", 130.0)])
        finally:
            lib.close()


class TestReelsDontGuess(unittest.TestCase):
    """A reel is made only of appearances you've confirmed: it kept showing wrong faces when it used guesses."""

    def test_only_confirmed_appearances(self):
        lib = Library()
        try:
            cfg = lib.cfg
            ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                         "peak_at", "box", "frame_wh", "rgroup"],
                         [["a.mp4", "Dad", "0:00:10", "0:00:20", 10, 0.6, 5, 12, "1 1 9 9", "9 9", "0-0"],
                          ["b.mp4", "Dad", "0:00:10", "0:00:20", 10, 0.6, 5, 12, "1 1 9 9", "9 9", "0-0"],   # a guess
                          ["a.mp4", "Dad", "0:05:00", "0:05:10", 10, 0.6, 5, 302, "1 1 9 9", "9 9", "0-0"]])  # guess too
            ff.add_correction(cfg, "a.mp4", 14, "dad", "yes")
            self.assertEqual([(c[1], c[2]) for c in ff.reel_clips(cfg, "Dad")], [("a.mp4", 8)])
            self.assertEqual(len(ff.reel_clips(cfg, "Dad", guesses=True)), 3)      # 'use guesses too'
            (cfg.out / "reels").mkdir()
            (cfg.out / "reels" / "dad.opts.json").write_text('{"guesses": true}')
            self.assertEqual(len(ff.reel_clips(cfg, "Dad")), 3)
            # search reels: every named person has to be confirmed in that moment
            ff.write_csv(cfg.out / "index.csv", ["file", "start", "end", "type", "who", "said"], [
                ["a.mp4", "0:00:10", "0:00:20", "face", "Dad", ""], ["a.mp4", "0:00:10", "0:00:20", "face", "Rory", ""],
                ["b.mp4", "0:00:10", "0:00:20", "face", "Dad", ""], ["b.mp4", "0:00:10", "0:00:20", "face", "Rory", ""]])
            self.assertEqual(ff.search_clips(cfg, {"people": ["Dad", "Rory"]}), [])  # Rory isn't confirmed anywhere
            ff.add_correction(cfg, "a.mp4", 15, "Rory", "yes")
            self.assertEqual([c[1] for c in ff.search_clips(cfg, {"people": ["Dad", "Rory"]})], ["a.mp4"])
        finally:
            lib.close()

    def test_reel_with_nothing_confirmed_is_taken_down(self):
        lib = Library()
        try:
            cfg = lib.cfg
            ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                         "peak_at", "box", "frame_wh", "rgroup"],
                         [["b.mp4", "Dad", "0:00:10", "0:00:20", 10, 0.6, 5, 12, "1 1 9 9", "9 9", "0-0"]])
            rd = cfg.out / "reels"
            rd.mkdir()
            for x in ("dad.mp4", "dad.csv", "dad.sig"):
                (rd / x).write_text("old reel made from guesses")
            ff.cmd_reels(cfg, None)
            self.assertFalse((rd / "dad.mp4").exists())
        finally:
            lib.close()


class TestDates(unittest.TestCase):
    def test_no_dates_from_the_future(self):
        import datetime as dt
        lib = Library()
        try:
            cfg = lib.cfg
            nxt = str(dt.date.today().year + 1)
            for n in ("plain.mp4", f"Trip {nxt}-07-04.mp4", "1998-06-01 party.mp4", "reset.mp4", "saved.mp4"):
                (lib.dir / "vids" / n).write_bytes(b"x")
            os.utime(lib.dir / "vids" / "plain.mp4", (1e9, 1e9))                    # file time: 2001
            meta = {"plain.mp4": f"{nxt}-01-01", "reset.mp4": "1980-01-01"}       # what the cameras claim
            real = ff.ffprobe_date
            ff.ffprobe_date = lambda path: meta.get(Path(path).name, "")
            ff.write_csv(cfg.out / "dates.csv", ["file", "date", "source"],
                         [["saved.mp4", f"{nxt}-03-03", "metadata"]])             # saved earlier, before this rule
            try:
                d = ff.update_dates(cfg, ["plain.mp4", f"Trip {nxt}-07-04.mp4", "1998-06-01 party.mp4", "reset.mp4",
                                          "saved.mp4"])
            finally:
                ff.ffprobe_date = real
            self.assertEqual(d["plain.mp4"], ("2001-09-09", "file time"))         # future metadata ignored
            self.assertEqual(d[f"Trip {nxt}-07-04.mp4"][1], "file time")           # future name ignored
            self.assertEqual(d["1998-06-01 party.mp4"], ("1998-06-01", "name"))
            self.assertEqual(d["reset.mp4"][1], "file time")                       # a camera's clock reset ignored
            self.assertNotEqual(d["saved.mp4"][0], f"{nxt}-03-03")                 # re-worked out
            self.assertFalse(ff.plausible_date(f"{nxt}"))
            self.assertTrue(ff.plausible_date(time.strftime("%Y-%m-%d")))           # today is fine
        finally:
            lib.close()


class TestPageDoesntMove(unittest.TestCase):
    """Tagging on a person's page: the page kept redrawing under the mouse and the wrong button got hit."""

    def test_jobs_finishing_never_redraw_the_page_you_are_on(self):
        ui = (ROOT / "facefind_ui.html").read_text()
        refresh = ui[ui.index("async function refresh(){"):]
        refresh = refresh[:refresh.index("\n$('#sub')") if "\n$('#sub')" in refresh else 3000]
        self.assertIn("offerUpdate(t)", refresh)
        self.assertNotIn("show(t,true)", refresh.split("offerUpdate(t)")[0][-400:])
        # answered faces/cards stay in place (dimmed), never removed
        self.assertNotIn("e.remove()", ui[ui.index("async function unteach("):ui.index("async function unteach(") + 800])
        self.assertIn("gone(el)", ui)


class TestFaceDB(unittest.TestCase):
    """An interrupted update left the face database's files out of step: fingerprints paired with other faces'
    boxes, so junk got matched and pictures came out empty ('no picture')."""

    def make(self, lib, name, k, seed):
        rng = np.random.default_rng(seed)
        f = lib.cfg.faces_dir / f"{name}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, t=np.arange(k, dtype=np.float32) * 2 + 1, box=rng.uniform(0, 500, (k, 4)).astype(np.float32),
                 score=np.full(k, 0.9, np.float32), emb=rng.normal(size=(k, 128)).astype(np.float16),
                 duration=np.float32(k * 2), frame_wh=np.array([640, 480], np.int32), interval=np.float32(2), tmid=np.int8(1))
        return f

    def check(self, lib, names):
        db = ff.FaceDB(lib.cfg)
        for n in names:
            d, g = np.load(lib.cfg.faces_dir / f"{n}.npz"), db.get(n)
            self.assertTrue(np.allclose(d["box"], g["box"]), n)
            self.assertTrue(np.allclose(d["emb"], g["emb"]), n)

    def test_leftovers_from_an_interrupted_update_dont_shift_faces(self):
        lib = Library()
        try:
            self.make(lib, "a", 5, 1)
            ff.FaceDB.sync(lib.cfg, quiet=True)
            db = ff.FaceDB(lib.cfg)
            for k, (dt, w) in ff.FaceDB.FIELDS.items():   # an update that died halfway: bytes written, never recorded
                with open(db._path(k), "ab") as fh:
                    fh.write(np.zeros(3 * w, dt).tobytes())
            self.make(lib, "b", 4, 2)
            ff.FaceDB.sync(lib.cfg, quiet=True)
            self.check(lib, ["a", "b"])
        finally:
            lib.close()

    def test_a_database_already_out_of_step_is_rebuilt(self):
        lib = Library()
        try:
            for i, n in enumerate("abc"):
                self.make(lib, n, 4 + i, i)
            ff.FaceDB.sync(lib.cfg, quiet=True)
            db = ff.FaceDB(lib.cfg)
            f = db._path("box")                              # boxes shifted by one face, as on Tigger
            raw = f.read_bytes()
            f.write_bytes(raw[16:] + raw[:16])
            meta = json.loads((db.dir / "meta.json").read_text())
            meta.pop("checked", None)
            (db.dir / "meta.json").write_text(json.dumps(meta))
            ff.FaceDB.sync(lib.cfg, quiet=True)
            self.check(lib, list("abc"))
        finally:
            lib.close()

    def test_a_damaged_scan_file_doesnt_half_write(self):
        lib = Library()
        try:
            self.make(lib, "a", 5, 1)
            bad = lib.cfg.faces_dir / "b.npz"
            np.savez(bad, t=np.arange(3, dtype=np.float32), emb=np.zeros((3, 128), np.float16))   # no boxes
            self.make(lib, "c", 4, 3)
            ff.FaceDB.sync(lib.cfg, quiet=True)
            self.check(lib, ["a", "c"])
        finally:
            lib.close()


class TestDescriptions(unittest.TestCase):
    def test_a_plain_description(self):
        d = ff.describe(None, "Photos/Trips/Ireland 2015/IMG_9256.MOV", "2015-07-04", ["Rory", "Sloane"], ["Tom"], 372,
                        ff.pick_lines(["Look at the cliffs!", "ok", "Who has the car keys?", "Look at the cliffs!",
                                       "We should get going before the rain comes", "[music]"]), {})
        self.assertEqual(d, "Ireland, July 4, 2015. With Rory and Sloane; probably Tom. 6 minutes. "
                            "Said: “Look at the cliffs!” · “Who has the car keys?” · “We should get going before the rain comes”")
        self.assertEqual(ff.describe(None, "__TODO/Primavera Sound (2009).mp4", "", [], [], 2650, [], {}),
                         "Primavera Sound. 44 minutes.")
        # your own title and place win over the folder name
        self.assertTrue(ff.describe(None, "DCIM/IMG_1.MOV", "2003", [], [], 30, [], {"title": "Lake day", "place": "Tahoe"})
                        .startswith("Lake day, 2003 (Tahoe)."))


class TestTranscribeQueue(unittest.TestCase):
    def test_one_transcriber_others_queue(self):
        lib = Library()
        try:
            self.assertTrue(ff.transcriber_lock(lib.cfg))
            other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:   # pretend another process holds it
                (lib.cfg.out / "transcribe.running").write_text(f"{ff.HOST} {other.pid} now\n")
                self.assertFalse(ff.transcriber_lock(lib.cfg))
                ff.queue_transcripts(lib.cfg, ["Trips/Ireland", "a.mp4", "a.mp4"])
                self.assertEqual(ff.take_queue(lib.cfg), ["Trips/Ireland", "a.mp4"])
                self.assertEqual(ff.take_queue(lib.cfg), [])
            finally:
                other.kill()
                other.wait()
            self.assertTrue(ff.transcriber_lock(lib.cfg))     # its holder is gone: free again
        finally:
            lib.close()


class TestReasonableTitles(unittest.TestCase):
    def test_only_names_that_read_like_titles(self):
        ok = ["Ireland 2015", "Sloane's 5th birthday", "Primavera Sound (2009)", "Christmas at Grandmas"]
        junk = ["__TODO", "New folder (2)", "backup_old_3", "DCIM", "100APPLE", "20150704_123456", "Copy of Christmas",
                "a8f9c2d1e4b7", "stuff to sort", "IMG_9256", "MVI_0042", "misc"]
        for t in ok:
            self.assertTrue(ff.reasonable_title(t), t)
        for t in junk:
            self.assertFalse(ff.reasonable_title(t), t)


class TestMovedFiles(unittest.TestCase):
    def test_moving_a_video_keeps_everything_known_about_it(self):
        lib = Library()
        try:
            cfg, o = lib.cfg, lib.cfg.out
            a, b = "2005/party.mp4", "Birthdays/2005 party.mp4"
            (lib.dir / "vids" / "2005").mkdir()
            (lib.dir / "vids" / a).write_bytes(os.urandom(900_000))
            (lib.dir / "vids" / "other.mp4").write_bytes(os.urandom(900_000))
            ff.fingerprints(cfg, [a, "other.mp4"])                        # facefind has seen it
            (cfg.faces_dir / "2005").mkdir(parents=True)
            (cfg.faces_dir / (a + ".npz")).write_bytes(b"scan results")
            ff.add_correction(cfg, a, 12, "dad", "yes")
            ff.write_csv(o / "dates.csv", ["file", "date", "source"], [[a, "2005-06-01", "you"]])
            ff.write_csv(o / "excluded.csv", ["file"], [["other.mp4"]])
            tok = ff.share_link(cfg, a)
            ff.write_csv(o / "others.csv", ff.OTHERS_COLS, [["7", 1, 3, "x.jpg", f"{a}@12.0;other.mp4@3.0", f"{a};other.mp4"]])
            (lib.dir / "vids" / "Birthdays").mkdir()
            os.replace(lib.dir / "vids" / a, lib.dir / "vids" / b)         # the user moves it
            ff.fingerprints(cfg, [b, "other.mp4"])
            self.assertTrue((cfg.faces_dir / (b + ".npz")).exists())      # no re-scan needed
            self.assertFalse((cfg.faces_dir / (a + ".npz")).exists())
            self.assertEqual(ff.read_corrections(cfg)[0]["file"], b)       # your answers follow it
            self.assertEqual(next(csv.DictReader(open(o / "dates.csv")))["file"], b)
            oth = next(csv.DictReader(open(o / "others.csv")))
            self.assertEqual(oth["files"], f"{b};other.mp4")
            self.assertEqual(oth["examples"], f"{b}@12.0;other.mp4@3.0")
            self.assertEqual(next(csv.DictReader(open(o / "moved.csv")))["to"], b)
            self.assertEqual(ff.share_lookup(cfg, tok)["file"], b)            # family's link keeps working
            # a video that's just offline (its drive isn't there) is NOT treated as moved
            fp = {r["file"]: r for r in csv.DictReader(open(o / "fingerprints.csv"))}
            self.assertIn(b, fp)
        finally:
            lib.close()

    def test_a_deleted_video_and_an_unrelated_new_one_are_not_a_move(self):
        lib = Library()
        try:
            cfg = lib.cfg
            (lib.dir / "vids" / "old.mp4").write_bytes(os.urandom(900_000))
            ff.fingerprints(cfg, ["old.mp4"])
            ff.add_correction(cfg, "old.mp4", 3, "dad", "no")
            (lib.dir / "vids" / "old.mp4").unlink()
            (lib.dir / "vids" / "new.mp4").write_bytes(os.urandom(900_000))
            ff.fingerprints(cfg, ["new.mp4"])
            self.assertEqual(ff.read_corrections(cfg)[0]["file"], "old.mp4")
            self.assertFalse((cfg.out / "moved.csv").exists())
        finally:
            lib.close()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class TestWebPage(unittest.TestCase):
    """Start the real `ui` on an empty library and talk to it like the page does."""

    @classmethod
    def setUpClass(cls):
        cls.lib = Library()
        # an answer with no 'added' time (the row that broke the page)
        (cls.lib.cfg.out / "corrections.csv").write_text(
            "file,seconds,time,person,verdict,added,box\nx.mp4,5.0,0:00:05,dad,no,,\n", encoding="utf-8")
        (cls.lib.dir / "vids" / "x.mp4").write_bytes(b"not really a video")
        cls.port = free_port()
        cls.log = open(cls.lib.dir / "ui.log", "w")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "facefind.py"), "ui", "--port", str(cls.port)],
                                    cwd=cls.lib.dir, stdout=cls.log, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/", timeout=1)
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(10)
        cls.log.close()
        cls.lib.close()

    def get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_expect_someone_in_a_video(self):
        """'X is in this video somewhere, just not where you looked': a hint that makes match look harder for
        them in that video only (user idea)."""
        ff.set_excluded(self.lib.cfg, ["x.mp4"], True)
        self.assertTrue(self.post("/api/expect", {"file": "x.mp4", "person": "dad"})["ok"])
        self.assertEqual(ff.expected(self.lib.cfg), {"x.mp4": {"dad"}})
        self.assertNotIn("x.mp4", ff.excluded(self.lib.cfg))     # someone we know IS in it after all
        def code(body):
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/expect", data=json.dumps(body).encode(), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code
        self.assertEqual(code({"file": "x.mp4", "person": "nobody"}), 400)
        self.assertEqual(code({"file": "../etc/passwd", "person": "dad"}) // 100, 4)
        self.assertTrue(self.post("/api/expect", {"file": "x.mp4", "person": "dad", "on": False})["ok"])
        self.assertEqual(ff.expected(self.lib.cfg), {})
        src = (ROOT / "facefind.py").read_text(encoding="utf-8")
        m = src[src.index("def cmd_match("):]
        self.assertIn("matched = bscore >= tv[best]", m)        # the eased threshold is what decides
        self.assertIn("EXPECT_EASE if k in expect[r]", m)
        self.assertIn("expected.csv", src[src.index("BACKUP_OUT ="):][:300])
        page = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        self.assertIn("vpExpectName('${f}')", page)

    def test_segments_for_one_person_or_video(self):
        """Load review: pages downloaded all of segments.csv to show one person or one video."""
        (self.lib.cfg.out / "segments.csv").write_text(
            "file,person,start\na.mp4,Dad,0:00:01\na.mp4,Mum,0:00:02\nb.mp4,Dad,0:00:03\n", encoding="utf-8")
        _, body = self.get("/api/csv/segments?person=Dad")
        self.assertEqual([r["file"] for r in json.loads(body)], ["a.mp4", "b.mp4"])
        _, body = self.get("/api/csv/segments?file=a.mp4")
        self.assertEqual([r["person"] for r in json.loads(body)], ["Dad", "Mum"])
        _, body = self.get("/api/csv/segments?person=Dad|Mum")
        self.assertEqual(len(json.loads(body)), 3)
        _, body = self.get("/api/csv/segments")
        self.assertEqual(len(json.loads(body)), 3)
        page = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        for use in ("segsOf({person:p.name})", "seg=await segsOf({file})", "csv('summary'),segsOf({file})"):
            self.assertIn(use, page)

    def test_status_unchanged_is_tiny(self):
        """Load review: the page asked for the whole status (every person's pictures) every 5 s. It sends the
        tag it has; an unchanged status answers just {"same": true}."""
        code, body = self.get("/api/status")
        tag = json.loads(body)["tag"]
        time.sleep(2.5)
        self.get(f"/api/status?since={tag}")   # starts a fresh one behind
        time.sleep(0.5)
        code, body = self.get(f"/api/status?since={tag}")
        small = json.loads(body)
        self.assertTrue(small["same"])
        self.assertEqual(set(small), {"same", "tag", "jobs", "pending", "tz"})   # progress only, no people
        code, body = self.get("/api/status?since=old")
        self.assertIn("people", json.loads(body))

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_status_answers_even_with_a_bad_corrections_row(self):
        code, body = self.get("/api/status")
        self.assertEqual(code, 200, body)
        self.assertIn("people", json.loads(body))

    def test_an_error_says_what_went_wrong_not_404(self):
        # a damaged results file used to come back as "404 not found", hiding the reason
        seg = self.lib.cfg.out / "segments.csv"
        seg.write_text("file,person,start,end,length_s,peak_score,frames,peak_at,box,frame_wh,rgroup\n"
                       "x.mp4,Dad,garbled,0:00:04,4,0.6,2,1.0,1 1 50 50,640 480,0-0\n", encoding="utf-8")
        try:
            code, body = self.get("/api/review_groups")
            self.assertEqual(code, 500)
            self.assertIn("ValueError", body)
            # a picture that can't be cut still says why (the page shows it under 'no picture')
            code, body = self.get("/api/crop?file=x.mp4&t=1&box=1%201%2050%2050&wh=640%20480")
            self.assertEqual(code, 404)
            self.assertTrue(body.strip())
        finally:
            seg.unlink()

    def test_errors_show_on_the_console(self):
        self.get("/api/crop?file=x.mp4&t=alsobad&box=1&wh=1")
        time.sleep(0.5)
        self.assertIn("! ", (self.lib.dir / "ui.log").read_text())

    def test_download_original_is_saved_not_played(self):
        # through nginx (and on phones) the browser only saves the file if the server says so
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/video/x.mp4?dl=1", timeout=30) as r:
            self.assertIn("attachment", r.headers.get("Content-Disposition", ""))
            self.assertIn('filename="x.mp4"', r.headers["Content-Disposition"])
            self.assertEqual(r.read(), b"not really a video")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/video/x.mp4", headers={"Range": "bytes=4-9"})
        with urllib.request.urlopen(req, timeout=30) as r:   # playing still streams in pieces
            self.assertEqual(r.status, 206)
            self.assertIsNone(r.headers.get("Content-Disposition"))
            self.assertEqual(r.read(), b"really")

    def test_undo_takes_back_exactly_those_answers(self):
        cfg = self.lib.cfg
        for t in (13, 13.04, 20):
            ff.add_correction(cfg, "u.mp4", t, "dad", "no")
        before = len(ff.read_corrections(cfg))
        # the page sends the times it used (rounded when saved): 13.0 matches the 13 and 13.04 answers, not 20
        self.assertTrue(self.post("/api/uncorrect_many", {"rows": [{"file": "u.mp4", "seconds": "13.0", "person": "dad"}]})["ok"])
        left = [c for c in ff.read_corrections(cfg) if c["file"] == "u.mp4"]
        self.assertEqual([c["seconds"] for c in left], ["20.0"])
        self.assertEqual(len(ff.read_corrections(cfg)), before - 2)

    def test_take_back_one_days_answers(self):
        cfg = self.lib.cfg
        cf = cfg.out / "corrections.csv"
        keep_rows = list(csv.DictReader(open(cf))) if cf.exists() else []
        rows = keep_rows + [dict(file="d.mp4", seconds="1.0", time="0:00:01", person="dad", verdict="noface",
                                 added="2026-11-30 10:00", box=""),
                            dict(file="d.mp4", seconds="2.0", time="0:00:02", person="dad", verdict="yes",
                                 added="2026-12-01 09:00", box="")]
        ff.write_csv(cf, ff.CORR_HEADER, [[r.get(k, "") for k in ff.CORR_HEADER] for r in rows])
        days = dict((d, c) for d, c in json.loads(self.get("/api/answers_by_day")[1]))
        self.assertEqual(days["2026-11-30"]["noface"], 1)
        self.assertEqual(self.post("/api/undo_day", {"day": "2026-11-30"})["removed"], 1)
        left = [c for c in ff.read_corrections(cfg) if c["file"] == "d.mp4"]
        self.assertEqual([c["added"][:10] for c in left], ["2026-12-01"])          # other days untouched
        self.assertTrue(any("before-undo-2026-11-30" in b.name for b in ff.list_backups(cfg)))

    def test_a_short_name_never_quietly_makes_a_new_person(self):
        cfg = self.lib.cfg
        before = set(ff.Cfg(self.lib.cfg_path).people)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/person", data=json.dumps({"name": "da"}).encode(),
                                     method="POST")
        with self.assertRaises(urllib.error.HTTPError) as e:   # 'da' for Dad: refused unless you confirmed it's new
            urllib.request.urlopen(req, timeout=30)
        self.assertIn("did you mean Dad", e.exception.read().decode())
        self.assertEqual(set(ff.Cfg(self.lib.cfg_path).people), before)
        self.assertEqual(self.post("/api/person", {"name": "DAD"})["key"], "dad")          # the same person, any case
        ff.save_about(cfg, "dad", {"aka": "Grandpa Joe, Pops"})
        self.assertEqual(self.post("/api/person", {"name": "pops"})["key"], "dad")          # an 'also called' name
        j = self.post("/api/person", {"name": "Dana", "new": True})                         # confirmed: made
        self.assertIn(j["key"], ff.Cfg(self.lib.cfg_path).people)
        ff.config_remove_person(self.lib.cfg_path, j["key"])

    def test_review_later_and_bring_back(self):
        it = {"file": "x.mp4", "person": "Dad", "t": 5}
        self.assertTrue(self.post("/api/review_later", {"items": [it], "on": True})["ok"])
        rows = list(csv.DictReader(open(self.lib.cfg.out / "review_later.csv")))
        self.assertEqual(len(rows), 1)
        self.post("/api/review_later", {"items": [it], "on": False})
        self.assertEqual(list(csv.DictReader(open(self.lib.cfg.out / "review_later.csv"))), [])

    def test_about_is_saved_to_people_csv(self):
        self.assertTrue(self.post("/api/about/dad", {"relation": "Rory's father", "notes": "two\nlines"})["ok"])
        about = json.loads(self.get("/api/status")[1])["people"][0]["about"]
        self.assertEqual(about["relation"], "Rory's father")
        self.assertEqual(about["notes"], "two\nlines")


class TestSafety(unittest.TestCase):
    """facefind may run as root on Tigger: the page must not reach anything outside its own folders."""

    @classmethod
    def setUpClass(cls):
        TestWebPage.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        TestWebPage.tearDownClass.__func__(cls)

    get, post = TestWebPage.get, TestWebPage.post

    def post_code(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_page_cannot_change_folders_or_programs(self):
        # 'whisper' is a program facefind runs: settable from the page = any command, as root
        for sec, key, val in [(None, "videos", "/"), (None, "out", "/etc"), (None, "tmp", "/"),
                              (None, "more_videos", ["/root"]), ("transcribe", "whisper", "/bin/sh"),
                              ("transcribe", "model", "/etc/shadow")]:
            code, _ = self.post_code("/api/setting", {"section": sec, "key": key, "value": val})
            self.assertNotEqual(code, 200, key)
        c = ff.tomllib.loads(self.lib.cfg_path.read_text())
        self.assertEqual((c["videos"], c["out"], c.get("transcribe", {}).get("whisper")), ("vids", "out", None))
        code, _ = self.post_code("/api/setting", {"section": "match", "key": "threshold", "value": 0.4})
        self.assertEqual(code, 200)                                  # ordinary settings still work

    def test_a_setting_cannot_smuggle_in_other_lines(self):
        code, _ = self.post_code("/api/setting", {"section": "ui", "key": "windows_path",
                                                  "value": "x\"\n[transcribe]\nwhisper = \"/bin/sh"})
        txt = self.lib.cfg_path.read_text()
        self.assertEqual(ff.tomllib.loads(txt).get("transcribe", {}).get("whisper"), None)

    def test_paths_cannot_escape(self):
        (self.lib.dir / "secret.txt").write_text("root's secret")
        for path in ("/video/../secret.txt", "/video/%2e%2e/secret.txt", "/out/../secret.txt",
                     "/out/..%2fsecret.txt", "/video//etc/passwd", "/out//etc/passwd"):
            code, body = self.get(path)
            self.assertNotIn("root's secret", body, path)
            self.assertNotIn("root:", body, path)
        for bad in ("../../../tmp/x", "..%2f..%2fetc", "/etc/passwd"):   # stop: only real jobs
            self.assertNotEqual(self.post_code("/api/stop/" + bad, {})[0], 200, bad)
        code, _ = self.post_code("/api/run/scan", {"only": ["../../etc"]})
        self.assertNotEqual(code, 200)
        code, _ = self.post_code("/api/upload/dad?name=../../evil.sh", b"x".decode())
        self.assertFalse((self.lib.dir / "evil.sh").exists())
        self.assertNotEqual(self.post_code("/api/run/rm", {})[0], 200)   # only known jobs run

    def test_page_cannot_put_backups_in_system_folders(self):
        for bad in ("/etc", "/usr/local/etc/x", str(self.lib.dir / "vids"), "rel"):
            code, _ = self.post_code("/api/setting", {"section": "backup", "key": "dir", "value": bad})
            self.assertNotEqual(code, 200, bad)
        good = str(self.lib.dir / "bk")
        self.assertEqual(self.post_code("/api/setting", {"section": "backup", "key": "dir", "value": good})[0], 200)
        self.assertEqual(self.post_code("/api/backup_now", {})[0], 200)            # and the wall lets it write there
        self.assertTrue(any((self.lib.dir / "bk").iterdir()))

    def test_spreadsheets_are_only_written_in_its_own_folders(self):
        with self.assertRaises(PermissionError):
            ff.write_csv("/etc/facefind_test.csv", ["a"], [])
        self.assertFalse(Path("/etc/facefind_test.csv").exists())

    def test_unreadable_password_file_locks_the_page(self):
        lib = Library()
        try:
            ff.auth_file(lib.cfg).write_text("not json")        # broken / unreadable: never fall open
            auth = ff.read_auth(lib.cfg)
            self.assertTrue(auth and auth.get("locked"))
            self.assertFalse(ff.check_password(auth, "anything"))
            self.assertFalse(ff.session_ok(auth, "1.2"))
        finally:
            lib.close()


WALL_PROBE = r"""
import importlib.util, os, subprocess, sys, json
spec = importlib.util.spec_from_file_location("ff", sys.argv[1]); ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)
cfg = ff.Cfg(sys.argv[2]); ff.install_wall(cfg)
res = {}
def t(name, fn):
    try:
        fn(); res[name] = "allowed"
    except PermissionError:
        res[name] = "blocked"
    except OSError:
        res[name] = "allowed"   # got past the wall (and then the file simply wasn't there)
lib = os.path.dirname(sys.argv[2])
t("read a video", lambda: open(os.path.join(lib, "vids", "x.mp4"), "rb").read())
t("write results", lambda: open(os.path.join(lib, "out", "r.csv"), "w").write("ok"))
t("write the config", lambda: open(sys.argv[2], "a").write(""))
t("read /etc/passwd", lambda: open("/etc/passwd").read())
t("read a home folder", lambda: os.listdir(os.path.expanduser("~root")))
t("write /etc", lambda: open("/etc/facefind_wall_test", "w"))
t("write into the videos", lambda: open(os.path.join(lib, "vids", "evil.mp4"), "w"))
t("delete a video", lambda: os.remove(os.path.join(lib, "vids", "x.mp4")))
t("rename a video out", lambda: os.rename(os.path.join(lib, "vids", "x.mp4"), os.path.join(lib, "out", "x.mp4")))
t("change facefind's code", lambda: open(sys.argv[1], "a"))
t("../ out of results", lambda: open(os.path.join(lib, "out", "..", "..", "escape.txt"), "w"))
t("run a shell", lambda: subprocess.run(["sh", "-c", "true"]))
t("run anything else", lambda: subprocess.run(["ls"], capture_output=True))
t("os.system", lambda: os.system("true"))
t("run ffprobe", lambda: subprocess.run(["ffprobe", "-version"], capture_output=True))
import shutil, tempfile
os.makedirs(os.path.join(lib, "out", "junk", "a"), exist_ok=True)
open(os.path.join(lib, "out", "junk", "a", "f"), "w").write("x")
t("remove a folder in results", lambda: shutil.rmtree(os.path.join(lib, "out", "junk")))
t("remove the videos folder", lambda: shutil.rmtree(os.path.join(lib, "vids")))
def fd_trick():
    fd = os.open(os.path.join(lib, "vids"), os.O_RDONLY)
    os.remove("x.mp4", dir_fd=fd)
t("delete a video via a folder handle", fd_trick)
t("scratch files", lambda: tempfile.TemporaryDirectory(dir=cfg.tmp).cleanup())
import socket
def conn(host, port=443):
    with socket.create_connection((host, port), timeout=2):
        pass
t("connect to some website", lambda: conn("example.com"))
t("connect to an IP address", lambda: conn("93.184.215.14"))
def udp():
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"faces", ("8.8.8.8", 53))
t("send a UDP packet out", udp)
t("connect to this machine", lambda: conn("127.0.0.1", 9))
ff._WALL["hosts"].add("plex.invalid")
t("connect to a host in the config", lambda: conn("plex.invalid", 32400))
t("connect to the model downloads", lambda: socket.getaddrinfo("media.githubusercontent.com", 443) and None)
# full paths only, and no symbolic links inside facefind's areas
os.chdir(os.path.join(lib, "out"))
t("relative path", lambda: open("r.csv", "w"))
t("relative read", lambda: open("../vids/x.mp4", "rb"))
t("'..' in a full path", lambda: open(os.path.join(lib, "out", "..", "out", "r2.csv"), "w"))
t("symlinked video (to another video!)", lambda: open(os.path.join(lib, "vids", "link.mp4"), "rb").read())
t("symlink out of results", lambda: open(os.path.join(lib, "out", "etclink", "passwd")).read())
t("relative after a removal", lambda: (shutil.rmtree(os.path.join(lib, "out", "junk2"), ignore_errors=True), open("r3.csv", "w")))
print(json.dumps(res))
"""


class TestWall(unittest.TestCase):
    def test_wall_allows_only_media_reads_and_own_writes(self):
        lib = Library()
        try:
            (lib.dir / "vids" / "x.mp4").write_bytes(b"video")
            (lib.dir / "out" / "junk2").mkdir(parents=True)
            os.symlink(lib.dir / "vids" / "x.mp4", lib.dir / "vids" / "link.mp4")   # links, made before the wall
            os.symlink("/etc", lib.dir / "out" / "etclink")
            probe = lib.dir / "probe.py"
            probe.write_text(WALL_PROBE)
            out = subprocess.run([sys.executable, str(probe), str(ROOT / "facefind.py"), str(lib.cfg_path)],
                                 capture_output=True, text=True, timeout=60)
            res = json.loads(out.stdout.strip().splitlines()[-1])
            allowed = {"read a video", "write results", "write the config", "run ffprobe",
                       "remove a folder in results", "scratch files",
                       "connect to this machine", "connect to a host in the config", "connect to the model downloads"}
            for k, v in res.items():
                self.assertEqual(v, "allowed" if k in allowed else "blocked", k)
            self.assertTrue((lib.dir / "vids" / "x.mp4").exists())
            self.assertFalse(Path("/etc/facefind_wall_test").exists())
        finally:
            lib.close()


@unittest.skipUnless(hasattr(os, "geteuid") and os.geteuid() == 0 and Path("/proc/self/status").exists(),
                     "needs to be run as root (on Linux) to check that facefind gives root up")
class TestDropsRoot(unittest.TestCase):
    def test_started_as_root_it_runs_as_the_config_owner(self):
        import pwd
        nobody = pwd.getpwnam("nobody")
        lib = Library()
        try:
            for f in [lib.dir, *lib.dir.rglob("*")]:
                os.chown(f, nobody.pw_uid, nobody.pw_gid)
            port = free_port()
            p = subprocess.Popen([sys.executable, str(ROOT / "facefind.py"), "ui", "--port", str(port)],
                                 cwd=lib.dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(50):
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1)
                        break
                    except OSError:
                        time.sleep(0.1)
                uid = next(l for l in Path(f"/proc/{p.pid}/status").read_text().splitlines() if l.startswith("Uid:"))
                self.assertEqual(set(uid.split()[1:]), {str(nobody.pw_uid)})   # real, effective, saved: all nobody
            finally:
                p.terminate()
                p.wait(10)
        finally:
            lib.close()


@unittest.skipUnless(hasattr(os, "geteuid") and os.geteuid() == 0 and shutil.which("groupadd") and shutil.which("gpasswd"),
                     "needs root on Linux (groupadd/gpasswd) to fake a group-readable media share")
class TestMediaGroup(unittest.TestCase):
    """The media is read-only and readable only by its group (like Plex's): facefind's user joins the group."""

    def run_doctor_line(self, lib):
        out = subprocess.run([sys.executable, str(ROOT / "facefind.py"), "doctor", str(lib.cfg_path)],
                             capture_output=True, text=True, timeout=120).stdout
        return next(l + "\n" + (out.split(l, 1)[1].split("\n")[1] if "NO" in l else "")
                    for l in out.splitlines() if "can read the videos" in l)

    def test_group_membership_is_enough(self):
        import pwd
        nobody = pwd.getpwnam("nobody")
        subprocess.run(["groupadd", "-f", "ffmedia"], check=True)
        lib = Library()
        try:
            for f in [lib.dir, *lib.dir.rglob("*")]:
                os.chown(f, nobody.pw_uid, nobody.pw_gid)
            v = lib.dir / "vids" / "tape.mp4"
            v.write_bytes(b"x" * 1000)
            import grp
            os.chown(v, 0, grp.getgrnam("ffmedia").gr_gid)
            os.chmod(v, 0o640)                                  # root:ffmedia rw-r-----: not for 'nobody'
            line = self.run_doctor_line(lib)
            self.assertIn("NO", line)
            self.assertIn("pw groupmod ffmedia -m nobody", line)   # says exactly how to fix it
            subprocess.run(["gpasswd", "-a", "nobody", "ffmedia"], check=True, capture_output=True)
            try:
                self.assertIn("ok", self.run_doctor_line(lib))    # in the group: reads it, still not root
            finally:
                subprocess.run(["gpasswd", "-d", "nobody", "ffmedia"], capture_output=True)
        finally:
            lib.close()


class TestLogin(unittest.TestCase):
    """With a password set, nothing is reachable without logging in."""

    @classmethod
    def setUpClass(cls):
        cls.lib = Library()
        ff.set_password(cls.lib.cfg, "correct horse battery")
        (cls.lib.dir / "vids" / "x.mp4").write_bytes(b"secret family video")
        cls.port = free_port()
        cls.log = open(cls.lib.dir / "ui.log", "w")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "facefind.py"), "ui", "--port", str(cls.port)],
                                    cwd=cls.lib.dir, stdout=cls.log, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/login", timeout=1)
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(10)
        cls.log.close()
        cls.lib.close()

    def req(self, path, body=None, cookie=None, headers=None, ip=None):
        h = dict(headers or {})
        if cookie:
            h["Cookie"] = cookie
        if ip:   # as nginx would tell us
            h["X-Forwarded-For"] = ip
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=h,
                                   data=None if body is None else json.dumps(body).encode(),
                                   method="GET" if body is None else "POST")

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            with urllib.request.build_opener(NoRedirect).open(r, timeout=30) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def login(self, pw="correct horse battery", ip="100.64.0.9"):
        code, h, _ = self.req("/api/login", {"password": pw}, ip=ip)
        return code, (h.get("Set-Cookie") or "").split(";")[0]

    def test_nothing_without_logging_in(self):
        for path in ("/", "/api/status", "/api/csv/corrections", "/video/x.mp4", "/video/x.mp4?dl=1", "/out/x"):
            code, h, body = self.req(path)
            self.assertIn(code, (302, 401), path)
            self.assertNotIn(b"secret family video", body)
        self.assertEqual(self.req("/")[1]["Location"], "/login")
        self.assertEqual(self.req("/login")[0], 200)   # the login page itself is open
        code, _, _ = self.req("/api/correct", {"file": "x.mp4", "t": 1, "person": "dad", "verdict": "no"})
        self.assertEqual(code, 401)                    # and nothing can be changed
        self.assertFalse(any(c["file"] == "x.mp4" for c in ff.read_corrections(self.lib.cfg)))

    def test_wrong_password_then_right_one(self):
        code, cookie = self.login("nope", ip="100.64.0.10")
        self.assertEqual(code, 401)
        self.assertEqual(cookie, "")
        code, cookie = self.login()
        self.assertEqual(code, 200)
        self.assertTrue(cookie.startswith("ff_session="))
        code, _, body = self.req("/video/x.mp4", cookie=cookie)
        self.assertEqual((code, body), (200, b"secret family video"))
        self.assertEqual(self.req("/api/status", cookie=cookie)[0], 200)
        # a forged or expired cookie doesn't work
        self.assertEqual(self.req("/api/status", cookie="ff_session=9999999999.deadbeef")[0], 401)

    def test_password_guessing_is_stopped(self):
        ip = "100.64.0.66"
        codes = [self.login(f"guess{i}", ip=ip)[0] for i in range(9)]
        self.assertEqual(codes[:8], [401] * 8)
        self.assertEqual(codes[8], 429)
        self.assertEqual(self.login(ip=ip)[0], 429)     # even the right one, for a while, from that address
        self.assertEqual(self.login(ip="100.64.0.67")[0], 200)

    def test_another_website_cannot_make_changes(self):
        _, cookie = self.login(ip="100.64.0.11")
        code, _, _ = self.req("/api/about/dad", {"notes": "hacked"}, cookie=cookie,
                              headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        code, _, _ = self.req("/api/about/dad", {"notes": "fine"}, cookie=cookie,
                              headers={"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(code, 200)

    def test_password_is_not_stored_or_shown_in_plain_text(self):
        f = ff.auth_file(self.lib.cfg)
        self.assertNotIn("correct horse", f.read_text())
        self.assertEqual(f.stat().st_mode & 0o077, 0)   # only the owner can read it
        _, cookie = self.login(ip="100.64.0.12")
        self.assertNotIn(b"correct horse", self.req("/api/config", cookie=cookie)[2])

    def test_share_link_opens_one_video_without_logging_in(self):
        (self.lib.dir / "vids" / "other.mp4").write_bytes(b"a different video")
        tok = ff.share_link(self.lib.cfg, "x.mp4")
        self.assertEqual(ff.share_link(self.lib.cfg, "x.mp4"), tok)       # one link per video, reused
        self.assertGreaterEqual(len(tok), 24)
        code, _, body = self.req(f"/s/{tok}")
        self.assertEqual(code, 200)
        self.assertIn(b"Download", body)
        self.assertNotIn(b"vids/", body)                                   # no paths given away
        code, h, body = self.req(f"/s/{tok}/v?dl=1")
        self.assertEqual((code, body), (200, b"secret family video"))
        self.assertIn("attachment", h["Content-Disposition"])
        code, _, body = self.req(f"/s/{tok}/v", headers={"Range": "bytes=7-12"})
        self.assertEqual((code, body), (206, b"family"))                   # seeking works for playing
        row = next(r for r in ff.read_shares(self.lib.cfg) if r["token"] == tok)
        self.assertEqual((row["views"], row["downloads"]), ("1", "1"))
        # ...and nothing else: no other video, no page, no API, no tricks
        for path in (f"/s/{tok}/../../video/other.mp4", f"/s/{tok}/v/../../api/status", f"/s/{tok}x", f"/s/{tok[:-1]}",
                     "/s/" + "A" * 24, "/s/" + "A" * 24 + "/v", f"/s/{tok}/other.mp4", "/video/other.mp4", "/api/shares",
                     f"/s/{tok}/v?file=other.mp4"):
            code, _, body = self.req(path)
            self.assertNotIn(b"a different video", body, path)
            if "v?file" not in path:
                self.assertNotEqual(code, 200, path)
        code, _, _ = self.req(f"/s/{tok}", {"x": 1})                      # links are read-only
        self.assertIn(code, (401, 403, 404))

    def test_person_page_shows_only_their_confirmed_videos(self):
        lib, cfg = self.lib, self.lib.cfg
        for n in ("tom1.mp4", "tom2.mp4", "guess.mp4", "private.mp4"):
            (lib.dir / "vids" / n).write_bytes(n.encode() * 10)
        ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                     "peak_at", "box", "frame_wh", "rgroup"],
                     [[f, "Dad", "0:00:10", "0:00:20", 10, 0.6, 5, 12, "1 1 50 50", "640 480", "0-0"]
                      for f in ("tom1.mp4", "tom2.mp4", "guess.mp4")])
        ff.add_correction(cfg, "tom1.mp4", 12, "dad", "yes")
        ff.add_correction(cfg, "tom2.mp4", 12, "dad", "yes")
        ff.save_about(cfg, "dad", {"relation": "Rory's father", "notes": "<script>alert(1)</script> loved the lake"})
        tok = ff.person_page_link(cfg, "dad")
        code, _, body = self.req(f"/p/{tok}")
        self.assertEqual(code, 200)
        self.assertNotIn(b"Rory&#x27;s father", body)                    # the page doesn't reduce him to a role
        self.assertNotIn(b"<script>alert", body)                       # notes can't inject anything
        self.assertIn(b"2 videos", body)                               # confirmed only: no guess.mp4
        self.assertNotIn(b"guess", body)
        self.assertNotIn(b"private", body)
        self.assertEqual(self.req(f"/p/{tok}/v/0")[2], b"tom1.mp4" * 10)
        self.assertEqual(self.req(f"/p/{tok}/v/1?dl=1")[0], 200)
        for path in (f"/p/{tok}/v/2", f"/p/{tok}/v/99", f"/p/{tok}/v/-1", f"/p/{tok}/v/../../video/private.mp4",
                     f"/p/{tok}/x", f"/p/{tok[:-1]}", "/p/" + "B" * 24):
            code, _, body = self.req(path)
            self.assertNotEqual(code, 200, path)
            self.assertNotIn(b"private", body)
        self.assertIn(b"3 videos", self.req(f"/p/{ff.person_page_link(cfg, 'dad', guesses=True)}")[2])
        self.assertEqual(ff.person_page_link(cfg, "dad"), tok)          # same link; the option just changes
        tok2 = ff.share_link(cfg, "tom1.mp4")                          # a video link can't be used as a page
        self.assertEqual(self.req(f"/p/{tok2}")[0], 404)
        self.assertEqual(self.req(f"/s/{tok}")[0], 404)                # nor a page link as a video

    def test_helper_link_answers_is_this_them_and_nothing_else(self):
        lib, cfg = self.lib, self.lib.cfg
        ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                     "peak_at", "box", "frame_wh", "rgroup"],
                     [[f"h{i}.mp4", "Dad", "0:00:10", "0:00:20", 10, 0.6 - i / 100, 5, 12.0, "1 1 50 50", "640 480",
                       f"0-{i}"] for i in range(3)])
        tok = ff.help_link(cfg, "dad", "Aunt Sue")
        code, _, body = self.req(f"/h/{tok}")
        self.assertEqual(code, 200)
        self.assertIn(b"Aunt Sue", body)
        items = ff.help_items(cfg, "dad")
        self.assertEqual(len(items), 3)
        ans = lambda i, v, t=tok, **h: self.req(f"/h/{t}/answer", {"id": i, "verdict": v}, headers=h)[0]
        self.assertEqual(ans(items[0]["id"], "yes"), 200)
        self.assertEqual(ans(items[1]["id"], "no"), 200)
        self.assertEqual(ans(items[0]["id"], "yes"), 409)                 # already answered: gone from the list
        self.assertEqual(ans("0123456789ab", "yes"), 409)                 # not one of their faces
        self.assertEqual(ans(items[2]["id"], "delete everything"), 404)   # only yes / no
        got = {(c["file"], c["verdict"], c["person"]) for c in ff.read_corrections(cfg)}
        self.assertTrue({("h0.mp4", "yes", "dad"), ("h1.mp4", "no", "dad")} <= got)
        # nothing else through it: no API, no other paths, no other kinds of link
        for path in (f"/h/{tok}/x", f"/h/{tok}/f/zzzz", f"/h/{tok}/../api/status", f"/h/{tok}/answer"):
            self.assertNotEqual(self.req(path)[0], 200, path)
        self.assertEqual(self.req(f"/h/{tok}/delete", {"id": items[2]["id"]})[0], 401)
        page = ff.person_page_link(cfg, "dad")
        self.assertEqual(ans(items[2]["id"], "yes", t=page), 404)          # a page link can't answer
        self.assertEqual(self.req(f"/p/{tok}")[0], 404)                    # a helper link isn't a page
        # undo everything Aunt Sue said
        self.assertEqual(ff.help_undo(cfg, tok), 2)
        got = {(c["file"], c["person"]) for c in ff.read_corrections(cfg)}
        self.assertFalse({("h0.mp4", "dad"), ("h1.mp4", "dad")} & got)

    def test_family_page_shows_only_what_you_put_on_it(self):
        lib, cfg = self.lib, self.lib.cfg
        for n in ("fam1.mp4", "fam2.mp4", "secret2.mp4"):
            (lib.dir / "vids" / n).write_bytes(n.encode() * 5)
        ff.write_csv(cfg.out / "dates.csv", ["file", "date", "source"],
                     [["fam1.mp4", "2003-07-04", "you"], ["fam2.mp4", "1995-12-25", "name"]])
        ff.add_correction(cfg, "fam1.mp4", 3, "dad", "yes")        # confirmed: his name shows
        ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                     "peak_at", "box", "frame_wh", "rgroup"], [["fam2.mp4", "Mystery Guess", "0:00:01", "0:00:05", 4,
                                                                  0.5, 2, 2, "1 1 9 9", "9 9", "0-0"]])
        ff.set_family(cfg, [("video", "fam1.mp4"), ("video", "fam2.mp4"), ("reel", "nope")], True)
        tok = "F" * 24
        with ff.SHARE_LOCK:
            ff.write_shares(cfg, ff.read_shares(cfg) + [dict(token=tok, file="family", created="", note="", off="",
                                                             views=0, downloads=0, last_used="")])
        code, _, body = self.req(f"/f/{tok}")
        self.assertEqual(code, 200)
        self.assertLess(body.index(b"1995"), body.index(b"2003"))          # by year, oldest first
        self.assertIn(b"December 25, 1995", body)
        self.assertIn(b"Dad", body)                                         # a confirmed name
        self.assertNotIn(b"Mystery Guess", body)                            # a guess never shows as a name
        self.assertNotIn(b"secret2", body)
        self.assertEqual(self.req(f"/f/{tok}/v/0")[2], b"fam2.mp4" * 5)
        for path in (f"/f/{tok}/v/2", f"/f/{tok}/r/0", f"/f/{tok}/v/../../video/secret2.mp4", f"/f/{tok}/x"):
            code, _, body = self.req(path)
            self.assertNotEqual(code, 200, path)
            self.assertNotIn(b"secret2", body)
        self.assertEqual(self.req("/f/" + "G" * 24)[0], 404)                # not a real family link
        ff.set_family(cfg, [("video", "fam1.mp4")], False)                  # taken off
        self.assertNotIn(b"fam1", self.req(f"/f/{tok}")[2])
        cf = cfg.out / "corrections.csv"                                    # tidy up for the other tests
        ff.write_csv(cf, ff.CORR_HEADER, [[c.get(k, "") for k in ff.CORR_HEADER] for c in
                                          csv.DictReader(open(cf)) if c["file"] != "fam1.mp4"])

    def test_turned_off_link_stops_working(self):
        tok = ff.share_link(self.lib.cfg, "x.mp4", note="for grandma")
        _, cookie = self.login(ip="100.64.0.20")
        self.assertEqual(self.req("/api/unshare", {"token": tok}, cookie=cookie,
                                  headers={"Origin": f"http://127.0.0.1:{self.port}"})[0], 200)
        for path in (f"/s/{tok}", f"/s/{tok}/v", f"/s/{tok}/v?dl=1"):
            code, _, body = self.req(path)
            self.assertEqual(code, 404, path)
            self.assertNotIn(b"secret family video", body)
        self.assertNotEqual(ff.share_link(self.lib.cfg, "x.mp4"), tok)    # sharing again makes a new link

    def test_only_logged_in_can_make_links(self):
        code, _, _ = self.req("/api/share", {"file": "x.mp4"})
        self.assertEqual(code, 401)

    def test_review_findings(self):
        lib, cfg = self.lib, self.lib.cfg
        _, cookie = self.login(ip="100.64.0.30")
        same = {"Origin": f"http://127.0.0.1:{self.port}"}
        # secrets never reach the page
        txt = lib.cfg_path.read_text()
        lib.cfg_path.write_text(txt + '\n[plex]\ntoken = "PLEXSECRET123"\n[notify]\nsmtp_password = "MAILSECRET"\n')
        try:
            code, _, body = self.req("/api/config", cookie=cookie)
            self.assertEqual(code, 200)
            self.assertNotIn(b"PLEXSECRET123", body)
            self.assertNotIn(b"MAILSECRET", body)
            self.assertIn(b"__saved__", body)
            self.assertEqual(self.req("/api/setting", {"section": "plex", "key": "token", "value": "__saved__"},
                                      cookie=cookie, headers=same)[0], 200)
            self.assertIn("PLEXSECRET123", lib.cfg_path.read_text())             # the placeholder didn't overwrite it
        finally:
            lib.cfg_path.write_text(txt)
        # job logs: only real jobs; /out/: only pictures/reels, never the CSVs, logs or tokens
        (cfg.out / "secret.log").write_text("nope")
        for path in ("/api/log/../secret", "/api/log/..%2fsecret", "/out/shares.csv", "/out/corrections.csv",
                     "/out/facefind.log", "/out/errors.log", "/out/helpers.csv", "/out/facedb/meta.json"):
            code, _, body = self.req(path, cookie=cookie)
            self.assertNotIn(b"nope", body, path)
            self.assertFalse(code == 200 and body.strip() not in (b"", b"[]"), path)
        # a nonsense byte range is refused, not answered with garbage
        code, _, _ = self.req("/video/x.mp4", cookie=cookie, headers={"Range": "bytes=50-10"})
        self.assertEqual(code, 416)
        code, _, _ = self.req("/video/x.mp4", cookie=cookie, headers={"Range": "bytes=999999-"})
        self.assertEqual(code, 416)
        # a public link to a video that's gone says so, without Tigger's paths
        tok = ff.share_link(cfg, "x.mp4")
        os.rename(lib.dir / "vids" / "x.mp4", lib.dir / "vids" / "x.bak")
        try:
            code, _, body = self.req(f"/s/{tok}/v")
            self.assertNotEqual(code, 200)
            self.assertNotIn(str(lib.dir).encode(), body)
            self.assertNotIn(b"Errno", body)
        finally:
            os.rename(lib.dir / "vids" / "x.bak", lib.dir / "vids" / "x.mp4")
        # log out everywhere: old cookies stop working, the password doesn't change
        self.assertEqual(self.req("/api/logout_all", {}, cookie=cookie, headers=same)[0], 200)
        self.assertEqual(self.req("/api/status", cookie=cookie)[0], 401)
        self.assertEqual(self.login(ip="100.64.0.31")[0], 200)

    def test_cookie_is_secure_behind_https(self):
        code, h, _ = self.req("/api/login", {"password": "correct horse battery"},
                              headers={"X-Forwarded-Proto": "https"}, ip="100.64.0.13")
        self.assertIn("Secure", h["Set-Cookie"])
        self.assertIn("HttpOnly", h["Set-Cookie"])


@unittest.skipUnless(shutil.which("ffmpeg") and (ROOT / "models").is_dir()
                     and any((ROOT / "models").glob("*.onnx")) and os.environ.get("FACEFIND_TEST_FACE"),
                     "needs ffmpeg, the face models and FACEFIND_TEST_FACE=<a photo with one face>")
class TestScanTimes(unittest.TestCase):
    def test_boxes_sit_on_the_face_in_moving_video(self):
        # scan times used to be half an interval early, so boxes landed beside moving faces
        lib = Library()
        try:
            v = lib.dir / "vids" / "moving.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=960x540:d=12:r=30",
                            "-i", os.environ["FACEFIND_TEST_FACE"], "-filter_complex",
                            "[1]scale=160:-2[f];[0][f]overlay=x='t*60':y=150", "-pix_fmt", "yuv420p", str(v)], check=True)
            lib.cfg.models = ROOT / "models"
            ff.scan_init(lib.cfg.models, lib.cfg.det_score)
            dest = lib.dir / "x.npz"
            ff._scan_video(v, dest, lib.cfg)
            d = np.load(dest)
            self.assertGreater(len(d["t"]), 3)
            import cv2
            for t, b in zip(d["t"], d["box"]):
                f = lib.dir / "f.jpg"
                a1, a2 = ff.seek_args(float(t))
                subprocess.run(["ffmpeg", "-v", "error", "-y", *a1, str(v), *a2, "-frames:v", "1",
                                "-vf", ff.video_filter(lib.cfg, fps=False), str(f)], check=True)
                faces = ff.detect(ff._det, cv2.imread(str(f)))
                self.assertTrue(len(faces))
                self.assertLess(abs(faces[0][0] - b[0]), 20, f"box off by {abs(faces[0][0] - b[0]):.0f}px at {t}s")
        finally:
            lib.close()


if __name__ == "__main__":
    unittest.main()


class TestVideoPagePlayer(unittest.TestCase):
    """The video page plays the video itself; its moments seek it instead of opening the pop-up."""
    def test_inline_player(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        a = html.index("async function loadVideoPage(file)")
        body = html[a:html.index("\nfunction copyText", a)]
        self.assertIn('id="vpv"', body)
        self.assertIn("vpLoad(file)", body)
        self.assertNotIn("onclick=\"play('${f}',", body)   # moments seek the page's own player
        self.assertIn("Tag faces", body)


class TestStatusIsQuick(unittest.TestCase):
    """A loaded Tigger made /api/status take 1-2 min per page; it's now one shared worker (bug from the log)."""
    def test_shared_status(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind.py")).read()
        self.assertIn("st = status_now()", src)
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertNotRegex(html, r"\$\('#[\w-]+'\)\.value")   # a page that's gone can't throw 'null.value'


class TestRefCountsSayWhat(unittest.TestCase):
    """'fewest: Gale Caswell 1' counted photos only, before her hundreds of ✓ faces (user report)."""
    def test_wording(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind.py")).read()
        self.assertIn("photos/named faces", src)
        self.assertIn("In all: ", src)


class TestNotFacesArePictures(unittest.TestCase):
    """The ✗ list on a person page was file names only; it's pictures (cut only when opened) with ↶ to take one back."""
    def test_grid(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("NOTFACES=not.map", html)
        self.assertIn("d.innerHTML=NOTFACES", html)


class TestNamesAreLinks(unittest.TestCase):
    """Wherever a video or person is named, clicking the name opens its page (user request)."""
    def test_links(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("const VL=(f,txt)=>", html)
        self.assertIn("const PLK=n=>", html)
        self.assertGreaterEqual(html.count("${VL("), 6)
        self.assertGreaterEqual(html.count("${PLK("), 5)


class TestSearchPage(unittest.TestCase):
    """Search: one chip per person (no repeated 'rory'), most-filmed first with '+ N more', examples instead of a blank box."""
    def test_page(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("async function drawSearchPeople(all)", html)
        self.assertIn("!seen.has(p.name)&&seen.add(p.name)", html)
        self.assertIn("For example:", html)


class TestReelRemake(unittest.TestCase):
    """A reel page has '↻ Re-make now'; search reels may be re-made too (user request)."""
    def test_button(self):
        d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertIn("↻ Re-make now", open(os.path.join(d, "facefind_ui.html")).read())
        self.assertIn('search-[\\w-]+", k)', open(os.path.join(d, "facefind.py")).read())


class TestPictureHasNoBox(unittest.TestCase):
    """A face starred as someone's picture showed the yellow 'which face' box (user report)."""
    def test_clean(self):
        import facefind as ff
        cfg = types.SimpleNamespace(out=Path("/x"))
        self.assertNotEqual(ff.crop_path(cfg, "a.mp4", "1", "1 2 3 4"), ff.crop_path(cfg, "a.mp4", "1", "1 2 3 4", clean=True))
        src = open(ff.__file__).read()
        self.assertIn('q["box"], clean=True)', src)
        self.assertIn("mark=not clean", src)


class TestReelWaitsForAnswers(unittest.TestCase):
    """Tag a bunch, then 'Make it': the reel waits for those answers to be applied first (user request)."""
    def test_waits(self):
        import facefind as ff, threading
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "ui_logs").mkdir()
            (out / "segments.csv").write_text("x")
            pidf = out / "ui_logs" / "match.pid"
            pidf.write_text(str(os.getpid()))          # 'match' is running
            cfg = types.SimpleNamespace(out=out)
            said = []
            threading.Timer(1.0, pidf.unlink).start()  # ... and finishes a second later
            t0 = time.time()
            ff.wait_for_match(cfg, say=said.append)
            self.assertGreaterEqual(time.time() - t0, 0.9)
            self.assertTrue(said and "Waiting" in said[0])


class TestSeekNotPulledBack(unittest.TestCase):
    """Dragging the player's time bar jumped back to the start moment: the 'land on t' nudge kept running (user report)."""
    def test_nudge_stops(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("done=true;v.oncanplay=v.onseeked=null", html)
        self.assertNotIn("v.oncanplay=jump;v.onseeked=jump};", html)


class TestSortReverse(unittest.TestCase):
    """Every sort menu has a ⇅ that flips it (user request): Videos, person check, Library, Review, Search (server)."""
    def test_rev(self):
        d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        html = open(os.path.join(d, "facefind_ui.html")).read()
        for x in ("'vs')", "'pps')", "sortRows(objs,view,'lv')", "sortMenu('ro','r.order','order',['order','certainty','person'],'r.rev')", 'id="ssr"', "&rev=${pref('s.rev'"):
            self.assertIn(x, html)
        self.assertIn('qs.get("rev") == "1"', open(os.path.join(d, "facefind.py")).read())

    def test_review_groups_have_a_sort(self):
        """Review's default (grouped) view had no sort menu at all (user asked several times)."""
        d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        html = open(os.path.join(d, "facefind_ui.html")).read()
        g = html[html.index("async function loadReviewGroups("):html.index("// a face picture cut")]
        self.assertIn("sortMenu('rgs','r.gsort','size',RGSORT,'r.gsort.rev')", g)
        self.assertIn("RV.groups=gs=rgSort(gs)", g)
        self.assertIn("const RGSORT=['size','certainty','person','recent','file']", html)

    def test_one_vocabulary_everywhere(self):
        """Sort menus said 'Least sure first', 'Newest first'… next to a ⇅ that flips them (user: 'dumb').
        Every sort menu is now 'Sort: <what>' + ⇅, built by sortMenu; lists of faces/people all have one."""
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        for bad in ("Least sure", "Newest first", "Oldest first", "Recently processed first", "Most screen time",
                    "In video order", "A–Z by"):
            self.assertNotIn(bad, html.replace("// one sort vocabulary", ""))
        for menu in ("sortMenu('lv',", "sortMenu('ro',", "sortMenu('rgs',", "sortMenu('pps2',", "sortMenu('osort',",
                     "sortSel('pps',", "sortSel('vs',"):
            self.assertIn(menu, html)
        self.assertIn('<option value="date">Sort: date filmed</option>', html)   # Search
        self.assertIn("revBtn(id,rk)", html[html.index("const sortMenu="):][:600])
        # an old saved 'oldest first' becomes date filmed, flipped
        self.assertIn("if(v==='oldest')setPref(rk||key+'.rev','1')", html)


class TestPlayerAnswerLine(unittest.TestCase):
    """The player's '✓ saved…' line wrapped one word per line in a 14px grid column (user screenshot)."""
    def test_css(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn(".prow .pst{grid-column:2/-1", html)


class TestCheckHidesAnswered(unittest.TestCase):
    """'Is this X?' kept showing videos already answered, so the user tagged twice (user report)."""
    def test_hidden(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("(showA||!ans.has(r.file))", html)
        self.assertIn("show ones you've answered", html)


class TestVideosByFolder(unittest.TestCase):
    """Videos tab has a '📁 By folder' view: breadcrumb, sub-folder cards, then that folder's videos (user request)."""
    def test_view(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn('<option value="dirs"', html)
        self.assertIn("setPref('v.dir'", html)
        self.assertIn("vv:'v.view'", html)


class TestPlayerEditsVideo(unittest.TestCase):
    """Title/date/place/notes are edited right in the player, next to who's in it (user: consolidate)."""
    def test_fields(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        for x in ('id="pm_title"', 'id="pm_date"', 'id="pm_place"', 'id="pm_notes"', "playerMeta(file);"):
            self.assertIn(x, html)


class TestPlayerNameJumps(unittest.TestCase):
    """Clicking a person's name in the player jumps to their next appearance (user request)."""
    def test_jump(self):
        html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "facefind_ui.html")).read()
        self.assertIn("next appearance\" onclick=\"nextOf('${esc(q1(p.name))}')\">${esc(p.name)} ▸</b>", html)


class TestLocalTime(unittest.TestCase):
    """Times are local ([ui] timezone), and job logs have a time on every line (user request)."""
    def test_stamp_and_tz(self):
        import facefind as ff, io
        buf = io.StringIO()
        st = ff.Stamp(buf)
        st.write("one\ntwo")
        st.write(" more\n\n")
        lines = buf.getvalue().split("\n")
        self.assertRegex(lines[0], r"^\d\d:\d\d:\d\d  one$")
        self.assertRegex(lines[1], r"^\d\d:\d\d:\d\d  two more$")
        self.assertEqual(lines[2], "")
        with self.assertRaises(ValueError):
            ff.check_timezone("../../etc/passwd")
        self.assertEqual(ff.check_timezone(""), "")
        if Path("/usr/share/zoneinfo/America/Los_Angeles").exists():
            old = os.environ.get("TZ")
            try:
                ff.use_timezone(ff.check_timezone("America/Los_Angeles"))
                self.assertIn(time.strftime("%Z"), ("PST", "PDT"))
            finally:
                if old is None:
                    os.environ.pop("TZ", None)
                else:
                    os.environ["TZ"] = old
                time.tzset()


class TestEtaClock(unittest.TestCase):
    def test_eta_has_finish_time(self):
        import time as _t
        now = _t.mktime((2026, 12, 3, 10, 0, 0, 0, 0, -1))
        self.assertIn("done ~12:00", ff.eta_str(7200, now))
        self.assertIn("done ~Fri 02:00", ff.eta_str(16 * 3600, now))
        src = open(ff.__file__).read()
        self.assertIn("ETA {eta_str(", src)


class TestReelDownload(unittest.TestCase):
    def test_reel_card_has_download(self):
        page = open(os.path.join(os.path.dirname(__file__), "..", "facefind_ui.html")).read()
        card = page[page.index("const REELCARD"):][:3000]
        self.assertIn('href="/out/reels/${encodeURIComponent(r)}?v=', card)


class TestReelTitleNoYears(unittest.TestCase):
    """A reel's YouTube title is just its name: '(1985–2003)' after a late person's name reads like a headstone."""
    def test_title_has_no_span(self):
        page = open(os.path.join(os.path.dirname(__file__), "..", "facefind_ui.html")).read()
        yt = page[page.index("async function forYouTube"):page.index("function drawReels")]
        self.assertIn('value="${esc(title)}"', yt)
        self.assertNotIn("' ('+span", yt)


class TestTranscribeOneCore(unittest.TestCase):
    """Transcribing on 8 cores made Tigger's other services unresponsive: default is 1 core, lowest priority."""
    def test_defaults(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "facefind.py")).read()
        self.assertIn('tr.get("threads", 1)', src)
        one = src[src.index("def transcribe_one"):][:1500]
        self.assertIn('"-n", "19"', one)
        self.assertIn('nice + ["ffmpeg"', one)
        self.assertLess(one.index("nice = "), one.index('nice + ["ffmpeg"'))


class TestReelNotStale(unittest.TestCase):
    """A re-made reel keeps its file name; the browser replayed/downloaded the old one. Reels are no-cache
    and every link carries the file's version. Transcribe cores are a Settings field."""
    def test_reel_no_cache_and_versioned(self):
        d = os.path.join(os.path.dirname(__file__), "..")
        src = open(os.path.join(d, "facefind.py")).read()
        self.assertIn('"no-cache, private, no-transform" if f.parent.name == "reels"', src)
        page = open(os.path.join(d, "facefind_ui.html")).read()
        self.assertIn('/out/reels/${encodeURIComponent(r)}?v=', page)
        self.assertIn("/out/reels/${encodeURIComponent(key)}.mp4?v=", page)
        self.assertIn("['transcribe','threads',", page)


class TestSearchBoolean(unittest.TestCase):
    """'Gale and (Rory or Erin or Gavin), not Sheila': must / one of / not."""
    def setUp(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import facefind
        self.ff = facefind
        s = facefind.SearchIndex()
        s.load = lambda cfg: None
        s.key = 1
        s.seg = {"a.mov": {"Gale": [(0, 20)], "Rory": [(10, 30)]},           # Gale + Rory 10-20
                 "b.mov": {"Gale": [(0, 20)], "Erin": [(5, 8)], "Sheila": [(6, 7)]},   # Erin, but Sheila in the middle
                 "c.mov": {"Gale": [(0, 20)], "Tom": [(0, 20)]},             # none of the 'one of'
                 "d.mov": {"Rory": [(0, 20)], "Gavin": [(0, 20)]}}           # no Gale
        s.speech = []
        self.s = s
        self.cfg = types.SimpleNamespace(interval=2)

    def q(self, mode="together", **kw):
        return self.s.search(self.cfg, "", kw.get("p", ["Gale"]), mode, "name", {}, {},
                             anyof=kw.get("o", ["Rory", "Erin", "Gavin"]), without=kw.get("n", []))

    def test_and_or(self):
        r = self.q()
        self.assertEqual(sorted({m["file"] for m in r}), ["a.mov", "b.mov"])
        a = [m for m in r if m["file"] == "a.mov"][0]
        self.assertEqual((a["t"], a["end"]), (10, 20))
        self.assertEqual(a["who"], ["Gale", "Rory"])

    def test_not_cuts_the_moment(self):
        r = self.q(n=["Sheila"])
        b = [(m["t"], m["end"]) for m in r if m["file"] == "b.mov"]
        self.assertEqual(b, [(5, 6), (7, 8)])

    def test_not_in_same_video(self):
        r = self.q("video", n=["Sheila"])
        self.assertEqual([m["file"] for m in r], ["a.mov"])

    def test_page_and_reel_send_it(self):
        page = open(os.path.join(os.path.dirname(__file__), "..", "facefind_ui.html")).read()
        self.assertIn("anyof:w.O,without:w.N", page)
        self.assertIn("&po=", page)
        src = open(self.ff.__file__).read()
        self.assertIn('anyof=anyof, without=without)', src)


class TestCheckSomeoneElse(unittest.TestCase):
    """'Is this X?' cards: a third answer, 'Someone else…' = ✗ X on the card + ✓ the named person on the face shown."""
    def test_card_has_it(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "facefind_ui.html"), encoding="utf-8") as fh:
            page = fh.read()
        card = page[page.index("function personCard"):page.index("const PC=[]")]
        self.assertIn("pvOther(this,${pcKeep(r,segs)},'${p.key}')", card)
        undo = page[page.index("async function pvUndo"):page.index("async function pvChange")]
        self.assertIn("pvOther(this,${idx},'${key}')", undo)   # Undo brings all three back
        fn = page[page.index("async function pvOther"):page.index("async function pvAnswer")]
        self.assertIn("resolveName(", fn)                       # never quietly makes a new person
        self.assertIn("verdict:'no'", fn)
        self.assertIn("person:k2,verdict:'yes'", fn)
        self.assertIn("PC[idx].sent=items", fn)                 # so Undo takes back both


class TestLessServerLoad(unittest.TestCase):
    """Load review: hidden tabs don't poll, idle pages poll every 30 s, and a whole-library re-match waits for a
    20 s pause in your answering instead of 4 s."""
    def test_page(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "facefind_ui.html"), encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn("if(document.hidden||refreshing", html)
        self.assertIn("?5000:30000", html)
        self.assertNotIn("},5000);\nwindow.onhashchange", html)
        self.assertIn("setTimeout(refresh,800)},20000)", html)
        self.assertIn("?since='+S.tag", html)


class TestOthersOnlyWhenNeeded(unittest.TestCase):
    """Load review: 'Faces to name' was worked out again after every re-match. Only a ✗ / not-a-face, a removed
    picture or newly scanned videos can free a face; a ✓ can't."""
    def test_rules(self):
        lib = Library()
        try:
            cfg, o = lib.cfg, lib.cfg.out
            self.assertTrue(ff.others_needed(cfg))                 # never run
            (o / "others.csv").write_text("id\n")
            (o / "others.stamp").write_text("x")
            old = time.time() - 600
            os.utime(o / "others.stamp", (old, old))
            now = time.strftime("%Y-%m-%d %H:%M")
            (o / "corrections.csv").write_text(f"file,seconds,time,person,verdict,added,box\n"
                                               f"a.mp4,5,0:00:05,dad,yes,{now},\nb.mp4,1,0:00:01,dad,no,,\n")
            self.assertFalse(ff.others_needed(cfg))                # a new ✓ (and an undated old ✗): no
            with open(o / "corrections.csv", "a") as fh:
                fh.write(f"c.mp4,7,0:00:07,dad,no,{now},\n")
            self.assertTrue(ff.others_needed(cfg))                 # a new ✗: yes
        finally:
            lib.close()


class TestScoreCache(unittest.TestCase):
    """Load review: a re-match recomputes scores only for people whose references or ✗ answers changed."""

    def test_only_changed_people_are_recomputed(self):
        lib = Library()
        try:
            TestFaceDB.make(None, lib, "a", 30, 1)
            TestFaceDB.make(None, lib, "b", 20, 2)
            ff.FaceDB.sync(lib.cfg, quiet=True)
            db = ff.FaceDB(lib.cfg)
            rng = np.random.default_rng(3)
            unit = lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)
            keys = ["p1", "p2"]
            refs = {"p1": unit(rng.normal(size=(4, 128))), "p2": unit(rng.normal(size=(2, 128)))}
            NEG = [unit(rng.normal(size=(1, 128))), None]
            said = []
            SC, JK = ff.score_cache(lib.cfg, db, keys, refs, NEG, None, say=said.append)
            E = db.a["emb"][:].astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True)
            self.assertTrue(np.allclose(SC["p1"][:, 0], ff.person_score(E @ refs["p1"].T), atol=2e-3))
            self.assertTrue(np.allclose(SC["p1"][:, 1], (E @ NEG[0].T).max(1), atol=2e-3))
            said.clear()
            ff.score_cache(lib.cfg, db, keys, refs, NEG, None, say=said.append)
            self.assertFalse([m for m in said if "Working out" in m])   # nothing changed: nothing recomputed
            refs["p2"] = unit(rng.normal(size=(3, 128)))
            SC, _ = ff.score_cache(lib.cfg, db, keys, refs, NEG, None, say=said.append)
            work = [m for m in said if "Working out" in m]
            self.assertEqual(len(work), 1)
            self.assertIn("for 1", work[0])
            self.assertTrue(np.allclose(SC["p2"][:, 0], ff.person_score(E @ refs["p2"].T), atol=2e-3))
        finally:
            lib.close()


class TestVideoPageNotHere(unittest.TestCase):
    """Video page listed two people who weren't in it, with no way to say so short of 'Nobody we know' (user screenshot)."""
    def test_button(self):
        d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        html = open(os.path.join(d, "facefind_ui.html")).read()
        page = html[html.index("<b>Who's in it</b>"):][:1500]
        self.assertIn("vpNot(this,'${f}','${esc(q1(r.person))}')", page)
        fn = html[html.index("async function vpNot("):html.index("async function vpNotUndo(")]
        self.assertIn("verdict:'no'", fn)
        self.assertIn("/api/correct_many", fn)
        self.assertIn("box:g.box", fn)        # the exact face it guessed, not just a moment
        self.assertIn("undoAnswers(u.items)", html)


class TestLibrarySelectAll(unittest.TestCase):
    """Library had no 'Select all' (user ask). It ticks what the filters show; a folder whose videos are all
    ticked is sent as that folder, so thousands of ticks don't become thousands of --only arguments."""
    def test_page(self):
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        lib = html[html.index("async function loadLibrary("):html.index("async function dupCall(")]
        self.assertIn('id="lall"', lib)
        self.assertIn("files.forEach(f=>LIB.sel.add(f))", lib)
        self.assertIn("only=only??libOnly()", html)
        self.assertIn("function drawAct(){const n=libPicked().size", html)
        self.assertIn("full[d]===cnt[d]", html)


class TestSomeoneElseInline(unittest.TestCase):
    """'Someone else…' used a browser pop-up with no name completion; everything else asks inline (user: UI
    consistency). It now asks in the card, with the people list, like Review's 'Who are they?'."""
    def test_inline(self):
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        fn = html[html.index("function pvOther("):html.index("async function pvAnswer(")]
        self.assertNotIn("prompt(", fn)
        self.assertIn('list="pvnames"', fn)
        self.assertIn('<datalist id="pvnames">', fn)
        self.assertIn("pvOtherCancel", fn)


class TestPersonVideosFolded(unittest.TestCase):
    """The 'Videos with X' list sat above the photos and said '?' for guesses."""
    def test_folded_below_faces_and_says_guess(self):
        h = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'facefind_ui.html')).read()
        self.assertLess(h.index('id="refc"'), h.index('id="pvids"'))
        self.assertIn('<details id="pvd"', h)
        self.assertNotIn('title="a guess">?<', h)
        self.assertIn('>guess</span>', h)


class TestCheckCountsAddUp(unittest.TestCase):
    """'148 videos guessed' on the tab, 3 cards shown (user). The tab counted every guess ever made, the list hid
    answered ones, and a search typed earlier was remembered (for every person) and silently hid the rest."""
    def test_page(self):
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        self.assertNotIn("videos guessed", html.replace("video${mine.length==1?'':'s'} guessed", "x"))
        self.assertIn("to check`)(mine.filter(r=>!myc.some(", html)
        self.assertNotIn("ppq:'p.q'", html)                       # search text isn't remembered
        self.assertIn("of ${mine.length} shown", html)
        self.assertIn("hidden by ${[q&&", html)                   # says what's hiding them, with 'show all'


class TestStars(unittest.TestCase):
    """Starring a video was only on its own page; now one ☆ button (starBtn/toggleStar) on video cards, Library
    rows, the player and the video page, and '★ Starred' filters on Videos and Library (user ask)."""
    def test_page(self):
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        card = html[html.index("function vidCard("):][:900]
        self.assertIn("${starBtn(r.file)}", card)
        self.assertIn("${starBtn(r)}<a class=\"small mut\"", html)               # Library row
        self.assertIn("$o('#pm_star').innerHTML=starBtn(file)", html)            # player
        self.assertIn("starBtn(file))}</span>", html)                            # video page
        self.assertIn('<option value="star">★ Starred</option>', html)
        self.assertIn("star:FAV.has(r)", html)
        self.assertIn("favorite:on?'1':''", html[html.index("async function toggleStar("):][:300])
        self.assertNotIn('id="vfav"', html)                                      # one button, not two kinds


class TestReelsMarkedStale(unittest.TestCase):
    """Re-cutting reels after every answer was too much, too often (user). match now only marks them out of date
    (stale.json, clips now vs in the reel); the Reels tab says so and re-makes them when you press the button."""
    def test_marked_not_rebuilt(self):
        lib = Library()
        try:
            cfg = lib.cfg
            ff.write_csv(cfg.out / "segments.csv", ["file", "person", "start", "end", "length_s", "peak_score", "frames",
                         "peak_at", "box", "frame_wh", "rgroup"],
                         [["a.mp4", "Dad", "0:00:10", "0:00:20", 10, 0.6, 5, 12, "1 1 9 9", "9 9", "0-0"]])
            ff.add_correction(cfg, "a.mp4", 14, "dad", "yes")
            rd = cfg.out / "reels"
            rd.mkdir()
            (rd / "dad.mp4").write_bytes(b"old")
            ff.write_csv(rd / "dad.csv", ["#", "date", "file", "from", "length_s", "reel_at"], [])
            (rd / "dad.sig").write_text("old")
            time.sleep(0.02)
            self.assertEqual(ff.reels_stale(cfg), {"dad": {"now": 1, "was": 0}})
            self.assertEqual(ff.read_reels_stale(cfg), {"dad": {"now": 1, "was": 0}})
            self.assertEqual((rd / "dad.mp4").read_bytes(), b"old")             # not re-cut
            (rd / "dad.sig").write_text(ff.clips_sig(ff.reel_clips(cfg, "Dad")))  # re-made: no longer stale
            self.assertEqual(ff.reels_stale(cfg), {})
            os.utime(rd / "dad.mp4", (time.time() + 5,) * 2)                 # re-made after stale.json was written
            (rd / "stale.json").write_text('{"dad": {"now": 1, "was": 0}}')
            os.utime(rd / "stale.json", (time.time() - 5,) * 2)
            self.assertEqual(ff.read_reels_stale(cfg), {})
        finally:
            lib.close()

    def test_match_doesnt_start_reels(self):
        src = (ROOT / "facefind.py").read_text(encoding="utf-8")
        m = src[src.index("def cmd_match("):src.index("def reels_stale(") if src.index("def reels_stale(") > src.index("def cmd_match(") else None]
        self.assertNotIn('start_background(cfg, "reels"', src)
        self.assertIn("reels_stale(cfg)   # reels aren't re-cut", src)
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        self.assertNotIn("rebuilt after the next update", html)
        self.assertIn("out of date · ${S.reelstale[k].was} → ${S.reelstale[k].now} clips", html)
        self.assertIn("run('reels')", html)


class TestLibraryCountsAddUp(unittest.TestCase):
    """Folder lines said '4181 of 4670 scanned · 81 failed' and the other 408 were unexplained (user). Every video
    now lands in one bucket: scanned, failed, duplicate (other copy used), being scanned, not scanned yet."""
    def test_page(self):
        html = (ROOT / "facefind_ui.html").read_text(encoding="utf-8")
        self.assertIn("const bucket=x=>x.s===1?1:x.s===-1?2:x.d?3:x.s===2?4:5;", html)
        self.assertIn("duplicate${dd>1?'s':''} (other copy used)", html)
        self.assertIn("not scanned yet", html)
        self.assertIn("being scanned now", html)
