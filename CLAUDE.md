# facefind

Finds which family members appear in a few hundred hours of home videos and
transcribes them, so the library (served by Plex) is searchable. It started
as a way to find footage of Rory's late father.

## Environment
- Videos live on **Tigger** (FreeBSD, ZFS), shared over SMB/NFS to a Mac and a Windows box.
- The tool must run on all three: Python 3.11+ (uses `tomllib`), OpenCV (`FaceDetectorYN` /
  `FaceRecognizerSF`), numpy, ffmpeg on PATH, whisper.cpp CLI for transcripts.
- On FreeBSD (Python 3.12 there), OpenCV comes from `pkg`/ports, not pip; `py3xx-opencv` may be
  missing from the quarterly repo (see README). Don't add pip-only deps.
- Use the `spawn` multiprocessing context. `fork` deadlocks once OpenCV has started threads.

## Architecture (facefind.py + facefind_ui.html, the page, read fresh on each load by `ui_html()`)
- `scan`: the slow pass. ffmpeg samples frames (small video is enlarged to 960 wide first, big video shrunk to
  max_width: old 320/640 footage otherwise loses background faces), and every face's embedding is saved to
  `out/faces/<relpath>.npz`. It doesn't depend on who anyone is, so it only runs once.
  It's resumable, and writes are atomic (`.part` then rename).
  Scan progress: ETA = time left + local finish clock (`eta_str`, TestEtaClock). Face times are i*interval + interval/2 (the fps filter hands over the end of each window; .npz has `tmid`=1;
  FaceDB adds interval/2 to older .npz and rebuilt itself once, meta `tfix`). Single-frame grabs use `seek_args`
  (fast seek to t-3, then exact): a plain -ss lands on a keyframe in .mts/.ts.
- `match`: the fast pass. Compares the saved embeddings to `refs/<person>/` photos, then
  rewrites the CSVs (summary, segments, matrix, hits) and the thumbnails.
- `transcribe`: whisper.cpp writes `.srt` files to `out/transcripts/`, plus an optional
  `<video>.en.srt` Plex sidecar. Runs with `-mc 0 -bs 1` (no previous-text context stops the
  repetition loops; greedy is ~3x faster than beam search) under `nice`; if `srt_loops()` still sees one, it retries
  with `-bs 5 -et 2.8 -tp 0.4`. `process` doesn't wait for transcripts: `start_background` launches
  `transcribe --only …` as its own job (shown on Home). `models --whisper base.en` = the ~3x faster model. Existing looping .srt files
  are redone once (`.redone` marker). `parse_srt` caps how long a line is shown and hides 3rd+ repeats within 60 s.
- `[transcribe] enabled` (Settings 'Make transcripts', default on): off skips transcribe in run/process/status and stops a
  running transcribe job; ticking it on starts one (whole library, serial via `transcriber_lock`). UI GET errors on /api/ now answer 500 with the error text (they used to look like 404).
- `index`: merges segments and transcript lines into `index.csv`.
  It also writes descriptions.csv (`write_descriptions`/`describe`): folder/name (generic camera names, dates and
  empty brackets dropped) or your title, the date written out, place, confirmed people + 'probably' (score ≥0.5,
  not ✗'d), length, up to 3 transcript lines (`pick_lines`). Shown on the video page, used by For YouTube when you
  have no notes, and on the family page. No AI 'what's happening' (needs a vision model). TestDescriptions.
  Folder/file names are used only if `reasonable_title` (words, not JUNK_WORDS/generic camera names/(2)/hashes/copies).
- Transcription is serial: `transcriber_lock` (out/transcribe.running, host+pid, refreshed per video) allows one per
  library; others (Process, run, a second click) `queue_transcripts` into transcribe_queue.txt and exit; the running
  one `take_queue`s before every video (queued go first), uses 1 core by default ([transcribe] threads, a Settings field; whisper + its ffmpeg under nice 19, TestTranscribeOneCore), and runs `index` at the end
  (descriptions get the new lines). start_background queues instead of claiming 'it will get to these'. TestTranscribeQueue.
- `reel <person>`: cuts that person's segments into one date-ordered mp4, plus a clip-list CSV (reel_s = where each clip
  starts in the reel) and a `.sig` of its clips. Reels are NOT re-cut after answers (too much, too often: user): match
  calls `reels_stale` (clip lists only, no video) → out/reels/stale.json {key: {now, was}}; status `reelstale`
  (`read_reels_stale` drops reels re-made since); Reels list shows 'out of date · was → now clips', one reel says so,
  '↻ Re-make now' / '↻ Re-make all N out-of-date reels' (`reels`, run by hand) / waiting search reels 'ready: make it'.
  TestReelsMarkedStale. The Reels tab shows the clip playing (/api/reel/<key>) with 'Source video' and '✗ Not X' (marks that
  person's segments inside the clip via /api/correct_many).
- Reel cards (`make_slide`, same 1280x720/30/h264/aac48k as clips, drawtext via textfile=): `make_intro` 5 s (picture,
  name, relation, 'Home videos from Y to Y', clip count; never born–died: it read like a headstone) and `make_card`
  2.5 s before each new source video (`nice_date`, catalog title · place). No captions burned into clips (the
  cards say when), no relation line on the intro or /p/ header ('a person, not a role'); salt 'intro4'. reel_s counts the cards. clips_sig salt
  'intro2' rebuilds old reels once. The person page (/p/) also shows no born–died. TestReelIntro, TestReelCards.
- `cmd_reel` first `wait_for_match` (match.pid alive, or answers newer than segments.csv for ≤20 s); `reels` passes nowait. TestReelWaitsForAnswers.
- Reels never guess by default: `reel_clips`/`search_clips` keep only appearances with a ✓ for that person inside them
  (`confirmed`, `is_confirmed`; search: every named person confirmed within ±30 s of the moment). 'use guesses too' per
  reel: reels/<key>.opts.json or the search spec's `guesses` (/api/reel_guesses). `reels` takes down a reel with
  nothing confirmed left and rebuilds search reels from their .json once something is (status reels_waiting).
  clips_sig salt 'intro3'. TestReelsDontGuess. Video page 'For YouTube' (`ytVideo`): title/description from the
  catalog, nice date, confirmed people only, tags as hashtags, download original.
- Search Who chips cycle: once = must be there (.on), twice = one of these (.or, blue), three = not (.not, red), four = off. /api/search p/po/pn → `SearchIndex.search(anyof, without)`: 'one of' acts as one extra person (union of their times); 'not' cuts those moments out (same video: drops the video). Search reel spec keeps anyof/without; search_clips needs every must ✓ and one of the 'or' ✓. TestSearchBoolean.
- Search reels: Search → 'Make a reel of these' → /api/search_reel writes out/reels/search-<slug>.json {title, q,
  people, mode (together when 2+ names)} and starts `reel search-<slug>`. `search_clips` turns SearchIndex rows
  (each now has `end`) into padded, merged, date-ordered clips; `cut_reel` is shared with person reels (intro_fn
  differs). `reels` rebuilds them when their clips change; Reels tab = a list (`drawReels`: avatar, title, made N ago) → #reels/<key> = one reel (REELCARD + wireReels); a person menu (#rnew) makes a reel. Reels tab shows titles (status reeltitle), no ✗ buttons, a ⬇ Download link (named after the title; TestReelDownload). Reels are served no-cache and every reel link has ?v=<mtime> (a re-made reel keeps its name; the browser replayed the old one; TestReelNotStale).
- YouTube: Reels tab '▶ For YouTube' (`forYouTube`, page only): title, description with chapters from the reel's cards
  (0:00 + one per new source video, ≥10 s apart, ≥3 or none; a too-close first one joins 0:00), download, link to
  youtube.com/upload. The title is just the name, never a year range (TestReelTitleNoYears). No API upload (needs a Google Cloud OAuth client + pip libs); suggest Unlisted.
- Person pages (`person_page_link`, shares.csv file='person:<key>', note='guesses' = include unconfirmed):
  /p/<tok> (page: picture, About, reel, videos), /p/<tok>/v/<n> (by index in `person_videos`, never by name),
  /reel, /pic. Default = videos with a ✓ only. /s/ and /p/ tokens can't be swapped. Card on the person page.
- Helpers for humans: `init` (config + refs folders), `models` (download), `doctor` (checks
  with fixes; loads the face models and does a 5 s whisper test run), `status` (progress + next step). Config defaults to `./facefind.toml`.
- `ui`: stdlib `http.server` web page (HTML/JS in facefind_ui.html; LOGIN_HTML/SHARE_HTML stay inline). It reads the CSVs, streams
  videos with Range support, and starts jobs as detached subprocesses. Paths are confined to `out/` and `videos`.
- `run [--watch H]`: supervisor that runs each step with work left; a step's exception is logged and it moves on.
- `plex`: sets Plex collections (stdlib urllib). Items are matched to our relpaths on the file-path tail, and
  the full tag list is sent (existing collections + ours).
- Scan workers default 2 (`[scan] workers`), not half the cores: Tigger also runs Plex.
- Fault tolerance: `claim()`/`release()` `.lock` files (host-stamped, heartbeat, 12h stale) let
  machines share work; per-video timeouts; retries; scan rebuilds the pool on `BrokenProcessPool`;
  log tee to `out/facefind.log`.
- Player 'Name the faces here': `faces_in_frame` grabs the exact frame, enlarges it, and detects at 0.45; each face is
  saved as crop + .npy in out/crops/live/, and /api/name_face copies both into refs/<person>/ (from_player_*).
- `--rescan` (scan/process with --only) deletes those videos' .npz first; Library has a Re-scan button.
- Player ✗ has two forms: "✗ Not X here" = up to 5 moments spread over the appearance around now; "✗ Not anywhere in this
  video" = the same for each of their appearances in it (both via /api/correct_many).
- Corrections: player ✓/✗ → `out/corrections.csv` (file, seconds, person, verdict, box). `box` is set when the user
  picked an exact face (player 'Name the faces here' via /api/faces_at); then that face is used, not a guess. In `match`,
  `correction_faces` resolves each to the nearest face embedding: ✓ is added to refs, and ✗ vetoes faces
  closer to it than to any ref.
- `others`: leader-clusters unmatched faces (≥48px; a sample per video for a big library, all of them
  for --only/few videos) and saves example crops to `out/others/`. Rows in others.csv have stable ids, and each
  has `<id>.npy` (centroid) and `files`. A --only run replaces only rows from those videos. `match` prunes rows that
  now match someone (`prune_others`). The UI shows all videos by default, newest first; /api/others_similar groups look-alike groups
  (centroid sim ≥ 0.42) into families that sit together, with checkboxes / 'select similar' to name many at once.
  Each example crop has a `.npy` fingerprint (its embedding) that travels with it into refs/; `load_refs` uses
  that directly instead of re-detecting a face in a small, soft crop. Old crops without one get a looser,
  centre-biased detection. `load_refs` prints a short summary; details are in refs_report.csv.
- 'Later' (was Ignore) on a Faces-to-name group: `ignore_group` copies its row, crops and centroid into
  out/others/later/ (later.csv, <id>.npy) and drops it from others.csv; `later_faces` (+ old ignored.npy) keeps
  others from asking again. The shelf ('Set aside for later', /api/later) brings groups back (`bring_back` deletes the
  shelf entry, then runs others, which finds them again). Nothing is lost.
- Review 'Later': review_later.csv (file, person, seconds) = not answered, just out of the way; review_groups skips
  segments containing one (later=1 shows only those, with Bring back). Not a ✓ or ✗; match ignores it.
- Review is grouped by default: `review_groups` takes unchecked segments, gets each peak face's embedding from
  the .npz, and leader-clusters (0.5) them per guessed person; /api/correct_many answers a group at once.
- A ✗'d face isn't dropped: match vetoes that person for it (per[:, j] = -1) so it falls to the next-best person or
  to nobody; `others` uses the same rules (`known()`), and always offers a group containing a ✗'d face. The UI's
  automatic re-match runs `match --then-others`; `then_others` skips it unless `others_needed` (a dated ✗/noface, a refs/*/removed change or FaceDB meta newer than out/others.stamp, written at the start of cmd_others; a ✓ can't free a face). TestOthersOnlyWhenNeeded.
- ✗ beats ✓ (`drop_rejected`): in match and others, a person's refs (photos and ✓ faces) with sim ≥ 0.9 to any of their ✗ faces are dropped.
  /api/teach/<key> lists a person's corrections with crop parameters (from the correction box, the segment it was
  given on, or the biggest face then); /api/uncorrect_many removes some (✗ faces: a folded picture grid, filled on open (NOTFACES), ↶ = take back; the person page shows ✓ faces as one grid, by video then time, duplicates once; click = play there).
- Scoring (`person_score`): a face's score for a person = mean of its 3 closest refs of theirs (not the max): with many
  refs, strangers hit one by chance. On LFW (10 known x 20 refs, 3000 strangers) strangers named: 9.8% → 4.6% at 0.36,
  1.0% at 0.40; true matches 100% either way.
- Bad tags are expected (`drop_outliers`, match and others): with ≥6 refs, a ref (photo, named or ✓) whose top-3
  similarity to the person's other refs is < ref_agree is set aside (unless that's most of them); ✓ ones go to
  unused_refs.csv and are outlined on the person page. A box-less ✓ where no face looks like them (< threshold−0.08) is ignored.
- Non-faces: `facelike()` = min_face px, detector score ≥ [match] min_score (0.8; others ≥0.85), box aspect 0.5–1.5.
- Verdict `noface` (Review: X / 'Not faces'): `correction_faces.junk` holds those embeddings; match drops faces
  with sim ≥ 0.5 to any of them, and others skips them.
- `expected.csv` (file, person; video page 'Someone who's in it somewhere…' → /api/expect, `set_expected`): match lowers that person's threshold by EXPECT_EASE (0.06) in that video only (`tv`), so weak faces become guesses to check; setting one un-excludes the video. Backed up, follows moves. TestWebPage.test_expect_someone_in_a_video.
- `excluded.csv` ("nobody we know is in here"): match and others skip those videos. Library, Review, the video page and the
  player (`nobodyHere`) set it. The player shows guesses as one chip per person (×count; click = next appearance).
- `[people.x] born = YYYY`: match won't assign that person in videos dated (not by file time) before it.
- Review tab: segments.csv has peak_at/box/frame_wh for each appearance; /api/crop cuts and caches that face
  (out/crops/). An appearance is 'checked' when corrections.csv has a ✓/✗ for that person inside it.
- `scores.csv`: per person per video best score even below the threshold; drives the UI threshold slider.
- `dates.csv` (`update_dates`): source order is you > name > metadata > file time. File-time dates are
  kept off the timeline.
  `plausible_date`: never after today, never a clock reset (1904/1970/1980-01-01) except from you; an implausible
  date falls to the next source, saved name/metadata dates are re-checked; /api/date refuses future dates;
  `video_date` and the page's guessDate ignore future years too. TestDates.
- Library folder lines add up: every video is in one bucket (`bucket`: scanned, failed, duplicate (other copy used), being scanned, not scanned yet — orange when no scan job is running). TestLibraryCountsAddUp.
- Library 'Select all' (#lall) ticks every video the filters show; `libPicked` expands ticked folders, `libOnly` sends a folder whose videos are all ticked as the folder (short --only list; >1500 asks). TestLibrarySelectAll.
- UI tabs: Home (Activity table: one row per job of the last 24 h with "finished N ago", one fixed-height log viewer; Stop via killpg; pid files in out/ui_logs survive a UI restart), People, Library
  (/api/library tree, actions run jobs with --only), Videos, Search, Reels, Settings (`config_set` on a
  whitelist of keys). `ui` with no config creates one from the example, minus the people.
- Playback: /api/playable/<rel> → `browser_can_play` (ffprobe codecs) ? direct : convert once with
  `make_playable` (thread, ffmpeg H.264/AAC faststart, progress) into out/playable/, LRU-capped by
  [ui] play_cache_gb.
- Header while match runs: "applying your answers… N min" + the job log's last line (status jobs[n].started/last via
  `job_info`), link to its log on Home. FaceDB.sync prints progress on big (re)builds even when quiet.
- Header shows whether answers are applied: status `pending` = corrections/ref files newer than segments.csv
  (match writes it last); 'Apply now' runs match --then-others.
- Nothing moves under the mouse: a finished job never redraws People/Videos/Search; `offerUpdate` shows a floating
  '↻ Updated: show the latest' (#upd). Answered person cards keep their height (.pcb min-height, short text);
  ✕'d faces stay in place dimmed (`gone()`, .tf.gone), never removed. The header is one line (ellipsis), so its
  changing text can't grow the sticky header and push the page. TestPageDoesntMove.
- Review grouped view has a sort menu (#rgs, `rgSort`, RGSORT: size, certainty, person, when processed, video (neutral labels: ⇅ flips each); ⇅ pref r.gsort.rev); one-by-one adds Person A–Z. TestSortReverse.
- Review 'Show them' (one by one) has 'Yes to all / No to all / Not faces' for the faces still open there (`rvAll`,
  faces answered one by one keep their answer; Undo via `rvAllUndo`).
- Answers can be taken back where they were given: person 'Is this X?' cards show '✓ Confirmed · Undo · Change to ✗'
  (`pvUndo`/`pvChange`, PC[idx].sent), Review group cards an Undo (`rgUndo`, g.undo restores the buttons).
  `undoAnswers` → /api/uncorrect_many, which matches file + person + seconds within 0.06 s (times are rounded on save).
- One sort vocabulary: `sortMenu(id,key,def,keys,rk)` = 'Sort: <SORTL[k]>' + ⇅ (never 'Least sure first'/'Newest first'); `sortPref` migrates old saved values (oldest → date + rev, unsure → certainty, big → size). Used by Videos, person check, Library, Review (both views), People, Faces to name (looks/size/recent), Search. TestSortReverse.test_one_vocabulary_everywhere.
- Every sort menu has ⇅ (`sortSel` adds it, `revBtn` for other selects; pref <key>.rev; `sortRows(rows,how,id)`; Search sends rev=1 to the server). TestSortReverse.
- Header + tabs are one sticky #top (html scroll-padding-top keeps scrolled-to things clear of it). `pager()`:
  « First ‹ Prev 1 … p±2 … n Next › Last » + a page-number box; changing page scrolls to the top of that section.
- UI status/library are cheap: the video list is cached (`video_names`, refreshed in a background thread every
  2 min, reset on config change) and results are found with one os.walk of out/ (`results`). The page never sits
  blank: getStatus has a 60 s timeout and shows a banner on slowness/failure; status checks never overlap. Server side, /api/status is one shared worker (`status_now`): callers get the latest
  answer at once and a fresh one is computed behind them (≥2 s apart). Page reads of inputs use `$o('#x').value`. TestStatusIsQuick. Load review (Dec 2026): status = cheap part (jobs, pending: corrections counted only when the file changes) + `status_heavy` (walks, people, reels) cached 30 s, redone at once after any POST or when the running-jobs set changes; every status has a `tag` (over all but jobs/pending/tz), the page sends ?since=tag and gets {same:true, jobs, pending, tz} only. Page polls 5 s only while a job runs or within 60 s of an answer, else 30 s, never while hidden (`poll`, visibilitychange). rematchSoon waits 20 s of quiet (whole-library match). TestLessServerLoad, TestWebPage.test_status_unchanged_is_tiny.
- UI edits the config text in place (`config_add_person`, `config_set_person`, validated with tomllib) and
  reloads it when its mtime changes. Uploads go into refs/<key>/; ✕ on a reference means 'not them': a photo/named
  crop is moved (with its .npy) to refs/<key>/removed/; those fingerprints then act as ✗ for that person
  (`removed_as_not`, in match and others), so look-alikes aren't guessed as them again. Naming the same face as
  them later deletes the matching removed fingerprint (`forget_not`: newer answer wins).
  a ✓ face becomes a ✗ (/api/uncorrect_many reject=true). With no refs left, match clears its outputs and still
  runs --then-others instead of exiting. `[people.x] picture` (★ on any face on the person page, /api/picture) is their
  picture; else first ref face; else best match thumbnail. The person page has two views: #people/<key> (About, faces, then 'Videos with X' via `pVideos`, folded <details> (pref p.vids): newest first, 20 then
  Show all, 'confirmed'/'guess' words (not ✓/?; TestPersonVideosFolded), ✓ = confirmed there, links to the video page, ▶ plays their best moment; + their faces) and #people/<key>/check ('Is this X?': by-year,
  How strict, guessed videos with ✓/✗; videos with any ✓/✗ for them are hidden unless 'show ones you've answered', TestCheckHidesAnswered). Tab says 'N videos to check' (unanswered); the count line says 'X of Y shown' and what hides the rest (answered, search, year) with 'show all'; the search box isn't remembered (TestCheckCountsAddUp). Cards have a 3rd answer 'Someone else…' (`pvOther` asks inline with name completion, never a pop-up; `pvOtherSave`: resolveName, ✗ guessed person on all the card's appearances + ✓ the named one on the pictured face; Undo takes back both; TestCheckSomeoneElse). Faces facefind isn't using (set-aside photos, unused_refs ✓) go first in a red 'Not used' box (.nubox, 'not used' badge;
  the old faint outline was invisible in dark mode). It shows photos + named + ✓ faces as one unlabeled grid ('N faces of X'); the user sees no difference between them.
- Typed names never quietly make a new person: the page's `resolveName` takes an exact name or 'also called' name,
  else asks 'did you mean X?' (`likelyPeople`: name/word prefixes, aka, key), else 'Make a NEW person called …?'. Used by
  Add a person, Faces to name (once for 'Save to all'), Review 'who are they', the player's 'Name the faces here'.
  Server side, /api/person, /api/others/<g>/name and /api/name_face only create when sent new:true (`person_by_name`,
  `new_person_ok`); otherwise 400 'did you mean …'.
- `people.csv` (`read_about`/`save_about`, /api/about/<key>): aka, relation, died, notes per person, edited in the
  person page's About card (saves on change); status sends it as `about`. Name/born stay in the config.
- Runs as root on Tigger, so: `drop_root()` (first thing in main) becomes FACEFIND_USER or the config file's owner
  (stays root, with a warning, only if that's root); rc.d exports FACEFIND_USER and binds the ui to 127.0.0.1.
  The page can't set folders or programs (videos/out/models/tmp/more_videos, transcribe whisper/model): config file
  only, shown disabled in Settings. /api/stop only for existing job names; --only=VALUE; uploads images only; bodies
  ≤60 MB. `write_csv` refuses paths outside WRITABLE (out, config dir, refs, tmp). An unreadable/broken facefind.auth
  locks the page (never fails open). TestSafety / TestDropsRoot cover these.
  Media is read-only but group-readable (like Plex's): facefind's user joins that group (`pw groupmod G -m facefind`);
  `unreadable_videos` (doctor + ui start) samples videos and prints that command. TestMediaGroup covers it.
- The wall (`install_wall`, in main after Cfg; `[security] wall = false` turns it off): a sys.addaudithook that allows
  reads only under READABLE (videos roots, config dir), WRITABLE, Python/system lib+share dirs and a few /etc files;
  writes only under WRITABLE (out, models, refs, scratch) + WRITE_FILES (config, auth, their .part) + /dev/null;
  programs only ffmpeg/ffprobe/nice/whisper/python; os.system/exec/fork refused. shutil.rmtree checks its root once,
  then allows the dir_fd-relative unlinks inside it. Scratch is a private <tmp>/facefind-<uid> (never all of /tmp).
  Network too (`_wall_net`): socket.getaddrinfo/connect/sendto/sendmsg only to loopback, `net_hosts(cfg)` (Plex url, ntfy,
  smtp_host, proxy env, [security] allow_hosts; ui reload refreshes it) and MODEL_HOSTS; IPs are learned from the
  allowed names' lookups; unix sockets refused. contrib/pf/facefind.pf = kernel-enforced version (pf 'user facefind').
  ffmpeg subprocesses are outside it: the OS-level wall is the jail (contrib/jail: videos nullfs ro). TestWall.
  Two hard rules in `_wall_path`: full paths only (relative or any '..' refused; config path made absolute in main),
  and no symbolic links INSIDE facefind's areas (USER_ROOTS: videos roots, out, refs, models, config dir, scratch;
  the roots themselves may be links). Only exception: bare names inside a shutil.rmtree the wall approved
  (_RMTREE, cleared by the next full path outside it). doctor names symlinked videos.
- Login (`gate()` on every GET/POST when facefind.auth exists next to the config: PBKDF2-SHA256 600k, 0600, with a
  session secret; `password` command or Settings → /api/password, which rotates the secret = everyone logged out).
  Cookie ff_session = expiry.HMAC, 30 days, HttpOnly, SameSite=Lax, Secure behind https (X-Forwarded-Proto).
  POSTs with an Origin/Referer from another host → 403. 8 wrong passwords per IP (X-Forwarded-For trusted only from
  127.0.0.1) in 15 min → 429. /login and /api/login are the only open paths. Unauthenticated: 302 /login, API 401.
  Every answer: nosniff, DENY framing, same-origin referrer, no-store (images: private 1 h). TestLogin covers it.
- Share links: shares.csv (token, file, created, note, off, views, downloads, last_used); `share_link` (144-bit
  token, one live link per video, reused), `share_lookup` (compare_digest; counts). /s/<token> (page) and /s/<token>/v
  (Range; ?dl=1 = attachment) are the ONLY paths `gate()` opens without login (GET, exact regex). /api/share,
  /api/unshare (off, kept listed), /api/shares need login. Video page 'Share with family'; Settings lists all links.
  [ui] public_url = start of links. follow_moves rewrites shares.csv. nginx: share.pacehouse.com serves only that
  regex (GET/HEAD, 30 r/min burst 60, Cookie stripped, everything else 404); faces.* stays tailnet-only.
- Helper links (`help_link`, shares.csv file='help:<key>', note = who): /h/<tok> shows up to 30 of `help_items` (that
  person's unchecked guesses, surest first; id = sha1(file|peak_at|box)[:12]); /h/<tok>/f/<id> its face; POST
  /h/<tok>/answer {id, yes|no} → add_correction + helpers.csv log (token, file, seconds, person, verdict, when);
  `rematch_later` debounces one match. `help_undo` removes all of one helper's answers. Count = shares 'downloads'.
  nginx share host allows GET /h/... and POST only to /h/<tok>/answer (2 KB).
- Family page: family.csv (kind video|reel, id, added; `set_family`, `family_items`); one live shares.csv row
  file='family' (/api/family {link:true}); /f/<tok> (`family_page_html`: [ui] family_title, reels, videos by year,
  names = confirmed ✓ only), /f/<tok>/v/<n>, /f/<tok>/r/<n> by index. Ticked on the video page, Reels tab, and
  Search ('Add these N videos', /api/search?files=1). follow_moves + backups include family.csv. TestLogin covers it.
- Remote: contrib/nginx/faces.conf (tailnet-only allow 100.64.0.0/10, TLS 1.2+, HSTS, proxy_buffering off, 1 h
  timeouts, 200 MB uploads, certbot DNS-01 + cron renew with deploy hook in its header), tested with nginx 1.24.
  /video/<rel>?dl=1 sends Content-Disposition: attachment. `ui` warns when bound beyond localhost without a password.
- Backups (`make_backup`/`restore_backup`/`list_backups`, `backup` command, Settings card): out/ answer files
  (BACKUP_OUT), every refs/<key>, the config and facefind.auth → <[backup] dir, default config dir/backups>/<date>/
  (atomic .part, 0700, skipped if nothing changed, keep 30). The ui makes one daily (thread). Restore backs up the
  current state first ('before-restore') and re-matches. [backup] dir is the only folder the page may set:
  `check_backup_dir` (full path, not SYSTEM_DIRS, not inside videos, not a link) then it joins WRITABLE. TestBackups.
- On this day (`on_this_day`, /api/onthisday, Home: a folded <details> #hdayd, closed by default, open state in pref h.otd): dates.csv rows (not 'file time', earlier years) on
  today's month-day, else within 3 days ('this week'); Feb 29 shows on the 28th; excluded/duplicate copies skipped.
- Local time everywhere: `[ui] timezone` (Settings, `check_timezone`: zoneinfo names only) → `use_timezone` sets TZ in main (jobs inherit; the ui applies a change at once); status `tz` shows the zone. Jobs not on a tty wrap stdout/stderr in `Stamp` (HH:MM:SS on every line); job_info/jobSummary strip it. TestLocalTime.
- `notify`: ntfy and/or SMTP, counts only. `contrib/rc.d/facefind` = daemon(8) for `run --watch` + `ui`.
  SIGTERM is turned into KeyboardInterrupt, so a stop is graceful.
- Reference selection (`choose_ref_faces`): in each photo, it picks the face that agrees best with the person's
  other photos, where agreement = mean of its top-3 similarities (not the median, so baby photos of a
  0–26-year-old survive). Photos below `ref_agree` are set aside (`refs_report.csv`).
- `refs`: harvests reference photos from Google Takeout. The user won't do a full Takeout, so
  the main path is reference photos downloaded by hand (Shift+D from Google Photos).
- `process --only X`: the UI's one button: scan (retrying) → match → others → transcribe if set up → index.
  An explicit --only always retries .err videos.
- `--only PATH` (scan/transcribe/others/run/process) → `cfg.only` prefixes, applied by `list_videos`/`wanted`.
  `match` always uses the whole library (`list_videos(everything=True)`).
- Paths in outputs are relative to `videos`, so different machines can share one `out/`. Extra folders
  (`more_videos`, cfg.roots) are named `<basename>/...`; always go name→file with `vpath()`/`inside_video()` and
  file→name with `rel()`. `list_videos` skips Live Photo companion clips (a still with the same stem beside it).

## Catalog
- Videos tab '📁 By folder' (#vv, pref v.view/v.dir): breadcrumb #vcrumb, sub-folder cards #vdirs (count + first thumbnail, filters apply), then that folder's own videos. TestVideosByFolder.
- The pop-up player edits title/date/place/notes inline (#pmeta, `playerMeta`: /api/video + /api/date), so who's in it and what you know sit together; 'full page ›' goes to the video page. TestPlayerEditsVideo.
- Names are links: `VL(file,text)` → #videos/<file>, `PLK(name)` → #people/<key> (stopPropagation so rows don't also fire). Use them for any new place a video or person is named. TestNamesAreLinks.
- Video page 'Who's in it': each person has '✗ Not in this video' (`vpNot`: ✗ on every appearance's boxed face + up to 5 moments across it, /api/correct_many; Undo via `vpNotUndo`). TestVideoPageNotHere.
- The video page has its own player (#vpv, `vpLoad`: /api/playable, converts once like the pop-up); its people chips and
  transcript lines `vseek` it. 'Tag faces…' opens the pop-up player (✓/✗, naming) at the current time. TestVideoPagePlayer.
- Stars: one ☆ (`starBtn(f)`/`toggleStar`, FAV set from catalog favorite, all copies on the page update) on video cards, Library rows, the player (#pm_star) and the video page; '★ Starred' in the Videos who-menu and the Library filter. TestStars.
- catalog.csv (file, fp, title, place, tags, notes, favorite, updated): what the user knows about a video; the drive
  is read-only. `read_catalog(cfg, names)` re-attaches entries whose file moved, by fingerprint. The video page
  (#videos/<encoded file>, `loadVideoPage`) edits it via /api/video; dates still go to dates.csv (source 'you').
  Next likely ask: sharing videos (a 'home YouTube') on top of this.

## Security review (Dec 2026), and the rules it left
- Page JS: any value inside an on…="…" handler string must be `esc(q1(x))` (q1 escapes quotes/backslashes for JS,
  esc for HTML); plain `esc(x)` there let a file name like Bob's party.mov break out. 15 places fixed.
- /api/config never sends `token`/`smtp_password` (sends "__saved__"; /api/setting ignores "__saved__").
- /out/ serves only thumbs/, refs_check/, others/, crops/, reels/, playable/ and problem-report-*.txt (not the CSVs,
  logs, shares/helpers tokens or facedb). /api/log/<name> only for existing job names. send_file 404s on folders and
  answers 416 to bad byte ranges. Content-Length < 0 refused. drawtext uses expansion=none.
- Public links (/s/ /p/ /f/ /h/): errors become a plain message (no paths, no exception text); their lists are
  cached by `memo` (keyed on the answer CSVs' mtimes) so a playing video doesn't re-read CSVs per range request.
- Page code that sets things on an element (`.onX=`, `.innerHTML=`, `.value=` …) uses `$o('#id')`, which returns a
  stand-in when the element is gone (you moved to another page while it loaded on a slow Tigger). S.setup may be
  missing before the first status. AbortError (status took >60 s) isn't logged as a page error; the banner says it,
  and the server logs '/api/status took Ns (load, running jobs)' when status is slow.
- 'Log out everywhere' (/api/logout_all) rotates the session secret. The login-failure table forgets old IPs.
- The wall ignores '<unknown>'-style pseudo file names (traceback formatting).

## Duplicates
- Moves/renames (`find_moves`/`follow_moves`, inside `fingerprints()`, so scan and match both see them): an old name whose
  file is gone (its root is mounted) + a new name with the same fingerprint, one-to-one → .npz/.err and transcripts are
  moved, and every CSV's file column is rewritten (corrections, dates, excluded, review_later, catalog, dup_choices a/b,
  others/later files+examples, results). Logged in moved.csv. fingerprints.csv keeps every video ever seen.
- `find_dupes` (start of match): identical files by `file_fingerprint` (size + 3×256 KB samples; cached in
  fingerprints.csv); same footage by faces moment-by-moment (`same_footage`, both directions, durations within 1%).
  Keeps the main-folder or bigger copy, or the one you chose (dup_choices.csv: use / notdup); writes duplicates.csv.
  match and others skip the other copies; scan never scans an identical copy; a chosen copy that wasn't scanned
  gets its identical twin's .npz.

## Scale (thousands of videos, millions of faces): heavy work up front, never per click
- `FaceDB` (out/facedb/: meta.json + memory-mapped emb/t/box/score .bin): every scanned face in flat arrays.
  `FaceDB.sync(cfg)` folds new/changed .npz in (append; re-scans supersede; deleted ones drop; compaction to a
  new generation when <60% live; a `.lock` keeps one writer; readers see old or new meta, never half). The .npz
  files stay the source of truth. match / others / corrections / faces_at read `db.get(r)`, never np.load.
- FaceDB integrity (the 'no picture' + 'matching non-faces' bug): meta.n is written only at the end, so an interrupted
  update used to leave extra bytes that the next append ('ab') kept, pairing fingerprints with other faces' boxes.
  Now each .bin is truncated to n*width before appending, a video's arrays are all read and length-checked before
  any write, and `consistent()` (first/last face of ≤300 videos vs their .npz, and file sizes) runs once (meta
  checked=2); out of step → full rebuild. Settings 'Your answers, by day' (/api/answers_by_day, /api/undo_day,
  backup first) takes back answers given on wrong pictures. TestFaceDB.
- `score_cache` (out/facedb/scores/<key hex>.bin, float16 (n,2): person_score, max sim to their ✗; '\x00junk' = not-a-face): match reads scores from it; meta.json keeps gen/n and a sha1 per person of refs/✗, so a re-match recomputes only changed people (gen/n change = all). TestScoreCache.
- match clusters every appearance's peak face per person (`review_clusters`) into segments.csv `rgroup`, so
  `review_groups` is a cheap filter (30k appearances in ~0.1 s). After match, `thumbs` runs in the background and
  pre-cuts every Review picture (`crop_path`, same key as /api/crop), biggest groups first.
- Search runs on Tigger (`SearchIndex`: index.csv in memory, reloaded on mtime) and returns 100 rows a page.
- /api/csv/segments?person=A|B or ?file=X sends only those rows (indexed per mtime, `csv_rows`); the page's `segsOf` uses it on the person page, player, video page and reels (cached as cache['seg:…']). Only Review still loads all of it (its video picker counts everything); its verdict lookup is indexed by file. TestWebPage.test_segments_for_one_person_or_video.
- The UI server caches CSVs as JSON+gzip per mtime, gzips any big answer, caches review groups and the
  video list. Anything new that would read many files per request must be precomputed or cached the same way.

## Diagnostics
- When the user reports a problem, ask for the problem report (`facefind.py report` / the UI button).
  `make_report` collects versions, the redacted config, doctor+status output, .err files, errors.log, and
  facefind.log/job log tails. `log_error()` writes tracebacks to out/errors.log. It also prints one line to the console
  (`console()`: same message at most once a minute, with a repeat count); so do browser errors (/api/clientlog) and
  UI-started jobs that exit with an error. The page sends JS errors
  and video playback errors (with ffprobe info) to /api/clientlog. Keep new code paths logging that way.

## Conventions
- UI consistency: ask for a name inline in the card (input + datalist of people + Save/Cancel), never window.prompt. TestSomeoneElseInline.
- Tests: `python3 -m unittest discover -s tests` (stdlib only). Every bug the user hits gets a regression test in
  tests/test_facefind.py before it's called fixed. TestWebPage runs the real `ui` on a temp library; TestScanTimes
  needs ffmpeg + models + FACEFIND_TEST_FACE=<photo with one face> (skips otherwise). Run them before every push.
- Always commit and push to `main` (the user's standing instruction). No feature branches.
- The outputs are spreadsheets (CSV). The user loves a spreadsheet.
- Never commit personal data: refs, outputs, the real config. See .gitignore.

## Untested
- Real whisper.cpp (only tested with a stub), the FreeBSD OpenCV build, and real footage.

- `reel`, reference selection, corrections, `others` and the UI were tested on synthetic clips only.
  The rc.d script was only syntax-checked (`sh -n`). `plex` was tested against a
  stub server, not real Plex.

## Next up
1. Google Sheets export (needs a decision: Google API libs are pip-only).
