# facefind

Finds who's in your home videos and transcribes what they said. Everything
is driven by `facefind.toml`
(copy `facefind.example.toml` to `facefind.toml` to start; your copy is git-ignored).

## Quick start
```sh
python3 facefind.py init      # makes facefind.toml + refs/<person>/ folders. Edit the config.
python3 facefind.py models    # downloads the face models (add --whisper for transcripts)
python3 facefind.py doctor    # checks everything and tells you how to fix what's missing
python3 facefind.py ui        # the web page: progress, people, search, play clips, fix mistakes
python3 facefind.py status    # any time: how far along is each step, and what's next
```
Every command reads `facefind.toml` in the current folder unless you give
another config path, e.g. `python3 facefind.py scan tigger.toml`.
`python3 facefind.py <command> -h` lists each command's options.

## No photos? Start from a video
There's no training step: the face models come pre-trained, and you only tell facefind who's who.
You don't need any reference photos to start.
```sh
python3 facefind.py scan   --only "tapes/1999/picnic.mp4"   # one video (or a folder, nested is fine)
python3 facefind.py others --only "tapes/1999/picnic.mp4"   # group the faces it found
python3 facefind.py ui                                       # People tab → name each face
python3 facefind.py scan                                     # then the whole library
python3 facefind.py match
```
`--only` works on `scan`, `transcribe`, `others` and `run`. It takes a video or folder, either inside `videos`
or given relative to it, and you can repeat it. `match` always covers everything scanned.
With `--only`, `others` shows faces seen in even one video. Without it, it only shows faces in 3 or more
(`--min-videos` changes that).

## Big libraries
facefind is built for thousands of videos. The heavy work happens once, up front, not when you click:
- All scanned faces live in one face database (`out/facedb/`), kept up to date automatically, so matching and
  Review don't reread thousands of files.
- Review's look-alike groups are worked out during matching, and its face pictures are cut by a background job
  right after (on Home: "Getting Review pictures ready").
- Search runs on Tigger and sends one page at a time. Big answers are compressed.

## Do it all from the web page
You can skip the command line after installing:
```sh
python3 facefind.py ui --host 0.0.0.0     # makes facefind.toml if there isn't one
```
- **Settings**: point it at your videos folder, download the models, run the setup check, and fill in Plex
  and notifications (with test buttons). Everything is saved into `facefind.toml`.
- **Transcripts run as their own job**: Process finishes when the faces are done, and transcription carries on
  in the background (its own card and Stop button on Home, at low priority). On a CPU it's the slowest part:
  Home shows its speed. If it's too slow, download the **base** model in Settings (about 3× faster) and point
  "Whisper model file" at it, or run `transcribe` on the Mac, where whisper uses the GPU.
- **Library**: browse the videos folder (nested folders are fine), with ✓/✗ for faces and words on every video
  and the reason for any failure. Tick videos or folders and click **Process**. That does everything for
  them: finds every face, spots people you've named, groups new faces for you to name, and transcribes
  once transcripts are set up. A video that failed before is retried. Click a date to fix it.
  (Command line: `facefind.py process --only <video or folder>`.)
- **People**: name the faces it found, add people and photos, rename or remove people, set strictness, and undo corrections.
- **Home**: progress, with a **Stop** button on anything running. A stop is as tidy as Ctrl-C.

The command line still does everything too, and the two mix freely.

## More than one videos folder (an iPhone dump…)
Settings → **Also look in these folders**, one per line (or `more_videos = ["/pool/iPhone"]` in the config).
- Only videos are used. Photos are skipped, and so are the 2–3 second clips iPhones keep next to each Live Photo
  (`IMG_1234.MOV` beside `IMG_1234.HEIC`), which would otherwise be thousands of tiny "videos".
- Their videos show up as `<folder name>/…` (e.g. `iPhone/2019/IMG_0042.MOV`). The main folder's videos keep their
  names, so adding a folder never redoes anything.
- For reference photos, a few hand-picked shots per person from that dump still work best (People → drop them in).
- **Duplicates across folders are found and used once.** Identical files (by a file fingerprint) are never scanned
  twice; the same footage saved differently (re-encoded, resized) is recognised by its faces, moment by moment.
  One copy is used: the main folder's, or the bigger file. The others are skipped for matching, Review and
  Faces to name. Nothing is deleted. Library → **Duplicates** lists them, with **use this copy instead** and
  **not the same video**. `duplicates.csv` has the full list.
- **A page for every video** (click a title on Videos, "details" in Library, or the link under the player): give it a
  title, date, place, tags, notes and a ★; see who's in it (play any appearance) and what was said (searchable).
  **Where it is** shows its path on Tigger, and on Windows and the Mac (set how they see the share in Settings → Your
  videos), each with Copy, plus **⬇ Download original** to save the file and send it to someone.
  Your video drive stays untouched: this lives in `catalog.csv` (a spreadsheet), tied to each file's fingerprint so
  it follows a video that's moved or renamed. The Videos search box looks in titles, places, tags and notes too,
  and "★ Favorites" is a filter.
- **Folders aren't mixed unless you want them to be:** Videos and Library have an **All folders / each folder** filter.

## The web page
```sh
python3 facefind.py ui                    # then open http://localhost:8765
python3 facefind.py ui --host 0.0.0.0     # reachable from other machines at home
```
- **Home**: progress, plus buttons to start each step. A job started here keeps running after you close the page.
- **Review**: check what facefind matched by itself, before you trust it. It starts **Grouped**: look-alike faces
  guessed as the same person come as one card ("Ethan? 37 faces in 12 videos") with **Yes to all** / **No to all**
  (then name them, or "Strangers / don't know") / **Not faces** (a shadow or pattern it mistook for a face) /
  **Show them** to go one by one. **All videos** is the default.
  **Nobody we know is in this video** (on a single video) stops all guessing in it: for a yearbook,
  a school play, a stranger's wedding. Undo that in Library ("Look in these again"). Every automatic appearance gets a card
  with the face it matched (boxed in yellow, in case others are in the picture), the name it guessed, when, and how sure it was. **✓ Yes** or **✗ No**, or use
  the keyboard: **Y** / **N**, **X** for "not a face at all", and **Space** to play that moment. Anything that looks
  like something you marked "not a face" is dropped everywhere: no guesses, and not offered for naming. It opens on the video you processed last and
  shows "12 of 30 checked". Sort by video order or **least sure first**. After **✗ No** it asks **"Who is it, then?"**: type a name (it suggests existing ones;
  a new name creates the person) and press Enter, or press Esc / **Don't know**. Either way "not them" is kept.
  Answers are saved as corrections (✓ strengthens that person, ✗ teaches it otherwise),
  and faces are re-matched automatically.
- **A person's videos are guesses** (bottom of their page): each card shows the face facefind picked (boxed),
  how sure it was, and **✓ Yes / ✗ Not them** for the whole video. Sort by **Least sure first** to clean up.
  The references above (photos, named and confirmed faces) are what it guesses *from*; more and more varied
  references mean better guesses.
- **How facefind recognizes X** (on a person's page): one list of every face it learns from: photos you added,
  faces you named from videos, and faces you confirmed (✓), each labelled. It grows as you work. **+ Add photos**
  (or drop them in). If one isn't them, click its ✕: it stops counting, and a face from your videos goes back to be
  re-guessed or named (Faces to name). Confirmed faces are grouped by when you answered, with **None of these are X**
  to take back a hasty "Yes to all". Photos that don't look like the rest are outlined and not used (usually someone else). Your ✗ answers are listed there too, with Undo. Saying ✗ on a
  face also removes any earlier ✓ of that same face, and any of their reference photos that is that face.
- **When your answers take effect:** a few seconds after your last click, facefind re-matches everything using all of
  your answers (no re-scan needed: scanning only finds faces; matching decides who they are). The top of every page
  says where things stand: "⟳ applying your answers…", "✓ up to date", or "N answers not applied yet · Apply now".
- **Nothing you reject is lost.** A face you ✗ (or remove) goes back into play: if it looks like someone else
  you've named, it comes back in Review as their guess; if it looks like nobody, it appears in **Faces to name**.
- **Born** (on a person's page): facefind won't guess someone in a video filmed before they were born. That
  clears most false guesses of your kids in older footage (it uses the dates in `dates.csv`).
- **People**: everyone, sorted A–Z by first or last name, by screen time, or by number of videos. Add a
  person with the **Add a person** box. Below that is **Faces to name**: the faces that don't match anyone yet,
  from all videos, newest first (or pick one video). Look-alikes sit next to each other. Tick several cards, or click
  **select N similar** on one, and name them all in one go from the bar at the bottom.
  Type a name in one box. An existing name (it suggests them as you type) adds the face to that person, and a
  new name creates them. **Ignore** hides strangers for good. Named cards stay where they are, marked ✓. Faces are
  re-matched automatically, and any waiting face that now matches someone disappears from the list.
  Adding a face to someone you have is the best way to find Dad in footage older than his photos.
- **A person's page** (click them):
  - **By year**: screen time per year. Click a year to see only those videos.
  - **Reference photos**: drag photos in, see which face was used from each, and set aside bad ones.
    Set-aside photos are moved to a `set_aside` folder, never deleted.
  - **How strict?**: a slider. It lists the videos you'd gain or lose at each setting *before* you save,
    with play buttons, so you can check them.
  - **Videos**: every video they're in, with a ▶ for each appearance.
- **Videos**: one card per processed video, with everyone in it (click a name to jump to them).
  Filter by person (or "Nobody named yet"), year, when it was processed, and words in the name or folder.
  Sort by **Recently processed** (the default, so what you just did is on top), newest or oldest filmed,
  screen time, or name. Every list (Videos, a person's page, Library, Search) has the same sorts and filters,
  and remembers your choices in this browser.
- **Search**: see below.
- **Highlight reels**: make and watch them. Under the playing reel you see which video each clip comes from: open the
  source video, or press ✗ Not Dad when it is wrong. Reels rebuild themselves in the background after the next update.
- Long lists are split into pages: 24 videos or 100 search results per page.

### The player: fixing mistakes as you watch
- **Subtitles**: the transcript shows as subtitles once `transcribe` has run.
- **◀ Previous / Next ▶** (keys `p` / `n`) jump between appearances. The buttons beside them go straight to each one.
- **Under the video, there's a row for each person in it**, always in the same place. A row lights up while that person is
  on screen. Pause on a face and click **✓ That's Dad** or **✗ Not Dad**. If someone was missed, pause and click
  **Name the faces here…**. It looks closely at that exact frame (enlarged, with a lower bar than the scan, so it
  finds small or turned faces the scan missed) and shows every face, each with its own name box (existing names
  are suggested; a new name creates the person). Name one or all of them; each name is tied to that exact face.
- **Corrections stick by themselves.** A ✗ takes the clip off the list immediately. A few seconds after
  your last click, faces are re-matched in the background, and every list is updated.
  - ✓ makes that exact face a reference for that person.
  - ✗ tells the matcher that face is *not* them, and faces that look like it get dropped too.
  - Each click is saved to `out/corrections.csv`, a spreadsheet you can review or edit (and undo on the person's page).

Any video plays in the page. Browsers only handle a few formats (H.264 in mp4/mov, or WebM), so anything
else is converted once on Tigger into `out/playable/`: DV tapes, MPEG-2, old digital-camera clips with mu-law
sound, AVI and so on. The first play shows "Converting… N%"; after that it starts straight away. The originals are never
touched. The space used is capped by **Space for browser copies** in Settings (20 GB by default).

It only reads files from `videos` and `out/`, and nothing leaves your network.
There's no password, so only use `--host 0.0.0.0` on your home network.

## Leave it running for days
```sh
python3 facefind.py run                 # every step that still has work, in order
python3 facefind.py run --watch 24      # ...then check for new videos once a day, forever
```
Run it in `tmux` so it survives closing the terminal. It's built to be stopped and restarted:
- **Nothing is lost on a crash or Ctrl-C.** Each video's result is written to a temp file, then
  renamed. A half-finished video is simply redone next time.
- **One bad file never stops the run.** It retries a failed video (`[scan] retries`, default 2),
  then records it as `*.err` and moves on. `--retry-errors` tries those again later.
- **Hung files time out** after `[scan] timeout_hours` (default 6).
- **A crashed worker** (out of memory, codec crash) is replaced, and the run carries on.
- **Several machines can share the work.** Each video gets a `.lock` file while it's being worked on, so
  Tigger and the Mac can both run `scan` or `transcribe` against the same share without doubling up.
  Locks left by a crash expire after 12 hours.
- Everything printed is also appended to `out/facefind.log`.
- If `run` hits an unexpected error in one step, it logs it and moves on to the next.

## When something goes wrong
Click **Make a problem report** (Home or Settings), or run `python3 facefind.py report`. It writes one text
file to attach when you ask for help. It includes:
- versions of facefind, Python, OpenCV and ffmpeg, plus free disk space
- the config, with tokens, passwords and the notification address removed
- the setup check and progress counts
- every failed video's error, including the exact ffmpeg command and what's inside the file (codec, size, length)
- the full traceback of any crash, in the page or in a job
- the recent log and the output of the last jobs started from the page

Video file names and people's names are left in, because they're needed to diagnose problems.

Where things are logged, if you want to look yourself:
| File | What |
|---|---|
| `out/facefind.log` | everything every job printed, time-stamped |
| `out/errors.log` | full tracebacks, including errors in the web page and videos the browser couldn't play |
| `out/ui_logs/` | output of jobs started from the page; `history/` keeps the last 10 runs of each |
| `out/faces/**.err`, `out/transcripts/**.err` | why a particular video failed |

## Start on boot (FreeBSD)
```sh
cp contrib/rc.d/facefind /usr/local/etc/rc.d/ && chmod 555 /usr/local/etc/rc.d/facefind
sysrc facefind_enable=YES facefind_dir=/usr/src/Faces
service facefind start
```
This runs `run --watch 24` and the web page (port 8765) in the background. It starts again after
a reboot or power cut, and is restarted a minute after any crash. `service facefind stop` stops it as
tidily as Ctrl-C does. Logs go to `/var/log/facefind*.log`. Settings are listed at the top of the script.

## Notifications
Get a message on your phone (or by email) when a long job finishes, or if 5 videos in a row fail
(usually a share that went away). Messages include counts only, never names or file names.
```toml
[notify]
ntfy = "https://ntfy.sh/facefind-pick-something-unguessable"   # install the ntfy app, subscribe to it
# email_to = "you@example.com"
# smtp_host = "smtp.gmail.com"     # Gmail: use an app password
# smtp_port = 587
# smtp_user = "you@example.com"
# smtp_password = "..."
```
`python3 facefind.py notify` sends a test.

## Dates
`match` writes `dates.csv`, with when each video was shot, taken from:
1. **a date in the file or folder name** (`1998/`, `2003-07-04 lake.mov`)
2. **the video's own metadata.** This comes second because a digitized tape is stamped with the day it
   was digitized, not filmed.
3. **the file's modified time**, as a last resort. These are left off the timeline.

It's a spreadsheet, so fix any wrong dates there and set `source` to `you`; those rows are never
overwritten. The dates sort the timeline, the "Oldest first" view and highlight reels.
Recording dates stored inside DV tapes aren't read yet.

## Plex
`facefind.py plex` adds a Plex **collection** per person to each video they're in, e.g.
"Dad" and "Rory". In Plex you then pick the Dad collection and see all his videos. It keeps
collections you made yourself. Add to the config:
```toml
[plex]
url = "http://tigger:32400"
token = "..."          # https://support.plex.tv/articles/204059436
library = "Home Videos"
min_seconds = 4        # only tag someone on screen at least this long
```
`plex --dry-run` shows what it would change first. Videos are matched on the end of the file path,
so it doesn't matter that Plex sees `/data/videos/...` while you mounted `Z:/...`.
The Plex subtitles (`.en.srt` next to each video) come from `transcribe`, so the dialogue becomes
searchable in Plex too.

## The workflow
```
refs        Google Takeout -> reference photos per person         (minutes)
scan        decode every video, save every face it sees            (SLOW, once)
match       saved faces vs reference photos -> spreadsheets         (minutes, re-run any time)
transcribe  whisper.cpp -> .srt per video (+ Plex subtitles)        (SLOW, once)
index       one spreadsheet: who's on screen + what was said        (seconds)
reel        one person's clips, date order, as a single video        (minutes)
```
`scan` doesn't need to know who anyone is, so start it now and sort out the
reference photos while it runs. Adding a cousin later just means a new
`[people.x]` block and another `match` run. Nothing gets re-decoded.

`scan` and `transcribe` are independent and resumable, so you can run them
**at the same time on different machines** against the same share: faces
on Tigger, transcripts on the Mac.

## Setup

Python 3.11+ and ffmpeg on every machine. `python3 facefind.py models` downloads
the face models into `models/`. If that fails, get them by hand:
```
https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```
(about 230 KB and 38 MB. A file of only a few hundred bytes means the download failed.)

Whisper model for transcripts (about 470 MB):
`https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin`

**FreeBSD (Tigger)**
```sh
pkg install ffmpeg tmux py312-numpy
pkg search opencv          # want a py312-opencv; else `pkg install opencv` and check
                           # `pkg info -l opencv | grep cv2`, else use the "latest" pkg repo,
                           # else build graphics/py-opencv from ports
python3.12 -c "import cv2; cv2.FaceDetectorYN; print(cv2.__version__)"   # must not error
pkg install whisper.cpp || (cd /usr/ports/audio/whisper.cpp && make install clean)
```

**FreeBSD: OpenCV that can read the models.** The `py312-opencv-python-headless` package is built
without Protobuf, so it can't load the face models (`doctor` says so). Use one built with it:
```sh
pkg rquery '%Ok=%Ov' opencv             # the repo package's build options: is PYTHON=on?
#   yes -> pkg delete py312-opencv-python-headless && pkg install opencv
#   no  -> build it from ports (about an hour), with PYTHON (and PROTOBUF, if listed) ticked:
cd /usr/ports/graphics/opencv && make config && make install clean
python3.12 facefind.py doctor           # look for "ok  OpenCV can load the face models"
```
Or skip it: run `scan` on the Mac or Windows box against the share (their pip OpenCV works), and use Tigger for the rest.

**Mac (Apple Silicon)**: the best machine for transcripts, since whisper.cpp uses the GPU via Metal
```sh
brew install python ffmpeg whisper-cpp
pip3 install opencv-python-headless numpy
```

**Windows**
```
winget install Gyan.FFmpeg Python.Python.3.12
pip install opencv-python-headless numpy
```
whisper.cpp: grab a release build from github.com/ggml-org/whisper.cpp
(the CUDA build if you have an NVIDIA card) and set `whisper = "C:/path/whisper-cli.exe"`.

Over SMB/NFS: point `videos` at the mount (e.g. `/Volumes/video` or `Z:/`).
Results are keyed by path *relative to* `videos`, so the same `out` folder
works from any machine. Use wired Ethernet. Wi-Fi will be the bottleneck.

## Reference photos from Google Photos
Google's API no longer gives apps access to your library or face groups, but
**Takeout does**: every photo's JSON sidecar lists the names you've tagged.

1. takeout.google.com → deselect all → tick **Google Photos** → export.
   It's big, but you can limit it to a few "Photos from YYYY" folders under
   "All photo albums included" if you'd rather.
2. Unzip, set `[takeout] path`, and set each person's `google_name` to
   **exactly** their label in Google Photos.
3. `python3 facefind.py refs facefind.toml`

For each person, it takes photos where only they are tagged and only one
face is visible. It drops any that don't look like the rest, then keeps up to
20, spread across the years. **Look through `refs/<person>/` and delete
mistakes.** Bad references cause most false matches. You can also add your
own photos to those folders.

Faster manual route: search the person on photos.google.com, select 15–20
shots across the years, download (Shift+D), unzip into `refs/<person>/`.

**Group photos are fine.** `match` checks every face in each photo against
the person's other photos and uses the one that agrees, so a photo of Dad
holding a baby uses Dad. A photo where nobody looks like the rest (wrong
person, too blurry) is set aside, not used. You'll see it in the output,
in `refs_report.csv`, and as `NOT_USED_*.jpg` in `refs_check/<person>/`. With
fewer than 3 photos there's nothing to compare against, so the largest face is used.

## Running
```sh
python3 facefind.py scan  facefind.toml --limit 10     # test run first
python3 facefind.py match facefind.toml                # check out/thumbs/, tune thresholds
python3 facefind.py scan  facefind.toml                # the big one; run it in tmux
python3 facefind.py transcribe facefind.toml           # on the Mac, at the same time
python3 facefind.py match facefind.toml && python3 facefind.py index facefind.toml
python3 facefind.py reel dad                           # Dad's highlight reel
```

### Highlight reels
`reel <person>` cuts every appearance of that person into one 720p video at
`out/reels/<person>.mp4`, in date order (from a date in the file or folder name,
like `1998/` or `2003-07-04`, else the file's modified time). It also writes
`out/reels/<person>.csv`, which lists every clip with its source file and where it sits in the reel.

| Option | |
|---|---|
| `--pad 2` | seconds of lead-in/out around each appearance |
| `--min-length 2` | skip appearances shorter than this |
| `--max-clip 60` | cap any one clip |
| `--captions` | burn in the date and file name |
| `--dry-run` | just write the clip list, to check it first |

## Output (`out/`)
| File | What |
|---|---|
| `summary.csv` | per video, per person: time on screen, first seen, best match, thumbnail |
| `matrix.csv` | videos × people, seconds each. Sort by a column to find the best clips of someone |
| `segments.csv` | every appearance: start, end, who |
| `index.csv` | segments + every transcript line, in time order. Search "said" for "Grandpa" |
| `thumbs/<person>/` | best frame per video, face boxed. Check these for false matches |
| `refs_check/<person>/` | the face it used from each reference photo (`NOT_USED_*` = set aside) |
| `refs_report.csv` | every reference photo: faces in it, which one was used, how well it agrees |
| `reels/` | highlight reels + their clip lists |
| `corrections.csv` | your ✓/✗ clicks from the player (editable) |
| `dates.csv` | when each video was shot, and where that came from (editable) |
| `scores.csv` | each person's best score per video, even below the threshold (for the slider) |
| `others.csv`, `others/` | faces that don't match anyone, grouped (`facefind.py others`) |
| `transcripts/` | .srt per video (also copied next to videos as `.en.srt` for Plex) |

## Tuning
| Problem | Fix |
|---|---|
| A good reference photo got set aside | lower `[match] ref_agree` (default 0.30), or add more photos from that era |
| Wrong people matched as someone | raise that person's `threshold` (0.40–0.45), fix their refs |
| Missing someone in old footage | add refs from that era, lower `threshold` to ~0.30 |
| Two relatives get confused | give both good refs. Each face goes to whoever it matches best |
| Quick cameos missed | `interval = 1` (needs a re-scan) |
| Small, turned or blurry faces missed in old video | lower **Face detection sensitivity** in Settings (0.5–0.6), then **Re-scan** those videos in Library |
| Whisper writes "Thank you." over silent clips | known Whisper quirk on silence; try `extra_args = ["--no-speech-thold", "0.6"]` |

## Tests

    python3 -m unittest discover -s tests -v

Each test is a bug that really happened. One test (face boxes in moving video) also needs ffmpeg, the face
models and a photo with one face: `FACEFIND_TEST_FACE=/path/to/face.jpg python3 -m unittest discover -s tests`.

## Moving or renaming videos

Go ahead. facefind fingerprints every video, so the next scan or match notices a video that moved or was renamed
and carries everything over: its scan (no re-scan), transcript, your answers, dates, notes, "nobody we know",
Later and duplicate choices. Each move is listed in `out/moved.csv`. A video that's simply offline (its drive
isn't mounted) is left alone, and an edited video (different contents) counts as a new one.

## Using it away from home (https://faces.pacehouse.com)

Three locks: the page is only reachable on your tailnet, it asks for a password, and it's HTTPS with a real
certificate. `contrib/nginx/faces.conf` has everything, with the steps at its top:

1. `sysrc facefind_ui_host=127.0.0.1 && service facefind restart` (only nginx talks to facefind)
2. `python3.12 facefind.py password /path/to/facefind.toml` (stored as a salted hash in `facefind.auth`
   next to the config, readable only by its owner; change it later in Settings, which logs everyone out)
3. DNS: `faces.pacehouse.com` → Tigger's Tailscale address (`tailscale ip -4`, a 100.x.y.z)
4. Certificate with certbot's DNS challenge (Let's Encrypt can't reach a 100.x address), renewed by cron
5. Copy the config into nginx, `nginx -t && service nginx reload`

Logins last 30 days. Eight wrong passwords from one address lock it out for 15 minutes (shown on the console).
Downloads stream straight through nginx and arrive as files to save, on phones too.

## Running as root (don't)

facefind gives up root by itself as soon as it starts: it becomes the user in `FACEFIND_USER` (the rc.d script
sets it from `facefind_user`) or the owner of `facefind.toml`. It only needs to *read* the videos; it writes only
its config, `facefind_out/`, `refs/` and `models/`.

**Read-only media is fine.** A read-only filesystem stops everyone writing, root included, but who can *read* is
decided by the files' group and permissions, exactly as for Plex. Put facefind's user in the media's group (this
changes nothing on the media): find the group with `stat -f '%Sg %Sp' /tank/media/home-videos/*/*`, then
`pw groupmod <group> -m facefind` and restart. `facefind.py doctor` (and the console when the page starts) checks
a sample of videos and prints the exact command if it can't read them.

The page can't change folders or programs (those are set in `facefind.toml` only), can't reach files outside the
videos and `facefind_out/`, and can only start facefind's own jobs.

## Share links for family

On any video's page, **Share with family → Make a share link** gives a permanent link to just that video: whoever
has it can watch it and download the original, with no password, and can't see anything else. Every link is
listed in Settings with how often it was opened and downloaded; **Turn off** stops it at once. Links keep working
if you move or rename the video.

For family without Tailscale, give the links their own public name, `share.pacehouse.com`, which answers nothing
but share links (setup at the top of `contrib/nginx/faces.conf`: forward port 443 on the router, or use Tailscale
Funnel). Then set **Settings → Address for share links** to `https://share.pacehouse.com`.

## The wall

Inside facefind, every file it opens, lists, deletes or renames and every program it starts goes through a check:
it may **read** only the videos and its own folder (plus what Python and OpenCV need), **write** only its results,
refs, models, scratch folder and its config, and **start** only ffmpeg, ffprobe, nice and whisper.cpp. Anything else
is refused and logged on the console ("facefind's wall blocked: …"). Two more hard rules: only full paths
(no relative paths, no `..`), and no symbolic links inside facefind's folders or the videos (the top folders
themselves may be links). If some videos are symlinks, `doctor` lists them: point `videos` at the real folder.

It may **connect** only to this machine, the Plex / ntfy / SMTP addresses in your config, the model downloads
(GitHub, Hugging Face) and anything you list in `[security] allow_hosts = ["host.example"]`. Any other connection,
by name or by bare IP address, TCP or UDP, is refused ("facefind's wall blocked: connecting to …"). Your browser
reaching the page is not affected.

The wall is Python code inside facefind, so it guards against mistakes, not against facefind itself. For a
network wall the kernel enforces (ffmpeg and whisper included), use **`contrib/pf/facefind.pf`**: pf drops
anything the `facefind` user sends anywhere but the addresses you list. Check it with
`su -m facefind -c 'fetch -o /dev/null https://example.com'` (must fail) and watch `tcpdump -n -i pflog0`.

For a wall the operating system enforces (ffmpeg included, and even as root), run facefind in a FreeBSD jail where
the videos are mounted read-only and nothing else of Tigger is visible: `contrib/jail/` (setup.sh, jail.conf,
fstab.facefind). The jail kit hasn't been tried on a real FreeBSD box yet; read each step.

## Pages and helpers for family

On a person's page: **A page about Tom for family** makes one link to a page with his picture, the About notes,
his highlight reel and every video you've confirmed him in (optionally facefind's guesses too), each to watch or
download. **Ask family to help** makes a link for one relative that shows only "Is this Tom?" faces with yes / no /
not sure; their answers count like yours, and **Undo their answers** takes all of one helper's answers back.
Both work on the public `share.pacehouse.com` name (see the nginx config) and reach nothing else.
