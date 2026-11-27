# facefind

Finds who's in your home videos and transcribes what they said. Everything
is driven by `facefind.toml`
(copy `facefind.example.toml` to `facefind.toml` to start; your copy is git-ignored).

## The workflow
```
refs        Google Takeout -> reference photos per person         (minutes)
scan        decode every video, save every face it sees            (SLOW, once)
match       saved faces vs reference photos -> spreadsheets         (minutes, re-run any time)
transcribe  whisper.cpp -> .srt per video (+ Plex subtitles)        (SLOW, once)
index       one spreadsheet: who's on screen + what was said        (seconds)
```
`scan` doesn't need to know who anyone is, so start it now and sort out the
reference photos while it runs. Adding a cousin later just means a new
`[people.x]` block and another `match` run. Nothing gets re-decoded.

`scan` and `transcribe` are independent and resumable, so you can run them
**at the same time on different machines** against the same share: faces
on Tigger, transcripts on the Mac.

## Setup

Python 3.11+ and ffmpeg on every machine. Download the face models once into `models/`:
```
https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```
(about 230 KB and 38 MB. A file of only a few hundred bytes means the download failed.)

Whisper model for transcripts (about 470 MB):
`https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin`

**FreeBSD (Tigger)**
```sh
pkg install ffmpeg py311-opencv py311-numpy
python3.11 -c "import cv2; cv2.FaceDetectorYN; print(cv2.__version__)"   # must not error
pkg install whisper.cpp || (cd /usr/ports/audio/whisper.cpp && make install clean)
```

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
solo shots across the years, download, unzip into `refs/<person>/`.

## Running
```sh
python3 facefind.py scan  facefind.toml --limit 10     # test run first
python3 facefind.py match facefind.toml                # check out/thumbs/, tune thresholds
python3 facefind.py scan  facefind.toml                # the big one; run it in tmux
python3 facefind.py transcribe facefind.toml           # on the Mac, at the same time
python3 facefind.py match facefind.toml && python3 facefind.py index facefind.toml
```

## Output (`out/`)
| File | What |
|---|---|
| `summary.csv` | per video, per person: time on screen, first seen, best match, thumbnail |
| `matrix.csv` | videos × people, seconds each. Sort by a column to find the best clips of someone |
| `segments.csv` | every appearance: start, end, who |
| `index.csv` | segments + every transcript line, in time order. Search "said" for "Grandpa" |
| `thumbs/<person>/` | best frame per video, face boxed. Check these for false matches |
| `refs_check/<person>/` | the face it used from each reference photo |
| `transcripts/` | .srt per video (also copied next to videos as `.en.srt` for Plex) |

## Tuning
| Problem | Fix |
|---|---|
| Wrong people matched as someone | raise that person's `threshold` (0.40–0.45), fix their refs |
| Missing someone in old footage | add refs from that era, lower `threshold` to ~0.30 |
| Two relatives get confused | give both good refs. Each face goes to whoever it matches best |
| Quick cameos missed | `interval = 1` (needs a re-scan) |
| Whisper writes "Thank you." over silent clips | known Whisper quirk on silence; try `extra_args = ["--no-speech-thold", "0.6"]` |
