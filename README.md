# noa

Fatigue monitoring from side-on video (MediaPipe Pose), a Polar H10 chest strap
and an fNIRS headband, with recordings stored in AWS S3.

## Layout

```
pose/        video -> joint kinematics -> Fatigue Index
  profiles.py    cycling settings: cycle signal, range of motion, fatigue weights
  analyzer.py    cycles, baseline, fatigue components (shared by all activities)
  features.py    per-frame angles, velocities, posture, head/torso turn
  signal.py      filters, cadence estimate, cycle detection
  estimator.py   MediaPipe wrapper      output.py   overlay, plots, CSV/JSON
sensors/     device recorders; stop -> upload to S3 -> delete verified local copy
  polar.py       Polar H10: HR, RR, raw ECG, accelerometer (Bluetooth)
  headband.py    ESP32 fNIRS headband: Bluetooth LE (battery) or USB serial
  fnirs.py       live / saved headband readings: heart rate, dHbO, dHbR, dHbT
  fnirs_steps.py step-by-step signal test (Enter between steps, PASS/WARN/FAIL each)
  fnirs_check.py cycling recording: fit check, seated baseline, raw ride data + typed event marks
  fnirs_clean.py session clean-up: phases from Polar, motion correction, Hb, HR check -> processed/
  recording.py   shared: session, CSV logs, timed stop, auto-upload
tasks/       cognitive tasks run during recordings
  pvt.py         3-min reaction-time test (PVT-B), before/after work, with comparison
cloud/       S3 session storage
  sessions.py    new / upload / list / pull / share
  template.yaml  AWS resources (bucket, uploader and read-only reviewer policies, SageMaker role)
app/         phone app: live fatigue cues, desk mode, session summary, daily readiness
  detector.py    rule-based brain / muscle / cardiac cues (personal reference, 30 s minimum, cooldown, quality gate)
  signals.py     sources: tails the recorders' files live, loads finished sessions, optional webcam pose
  monitor.py     10 s windows -> detector; history for the app; offline summaries
  server.py      laptop server: web app + WebSocket (/ws) + JSON API (standard library only)
  readiness.py   daily readiness from the PVT before each desk session
  evaluate.py    replay recorded sessions: cue times vs change-points, early cues, compute time
  web/           the app itself (installable web app: live, desk, summary, readiness)
firmware/    headband firmware: fnirs_log/fnirs_log.ino (upload with the Arduino IDE);
             streams CSV over USB and Bluetooth LE (Nordic UART, name "NOA-Headband")
```

## Setup

```bash
/usr/bin/python3 -m pip install --user -r requirements.txt
aws configure set region eu-west-2 && aws login     # only for recording and S3 access
```

Run every command from this folder.

## Quick start for reviewers (no hardware, no AWS)

Download [`noa-data-v1.zip`](https://github.com/vaibhav-dot/noa/releases/tag/data-v1), unzip it,
and move its `sessions/` folder into this folder. Then:

```bash
/usr/bin/python3 -m sensors.fnirs_clean sessions/20261204-105719_P03_cycling   # raw light -> haemoglobin (rewrites processed/)
/usr/bin/python3 -m app.evaluate                                               # replay every session through the cue rules
/usr/bin/python3 -m app --replay sessions/20261204-105719_P03_cycling --speed 10   # open the printed address
```

Re-running the clean-up on the released raw files reproduces the released `processed/` files exactly.

## Testing the headband

```bash
/usr/bin/python3 -m sensors.fnirs                   # live: HR, oxygenation, blood volume, signal quality
/usr/bin/python3 -m sensors.fnirs --file <csv>      # analyse a saved recording + plot
/usr/bin/python3 -m sensors.fnirs_steps             # step by step: connection, light, heartbeat, press, breath-hold
/usr/bin/python3 -m sensors.fnirs_check --subject P01   # cycling: fit check, 60 s baseline, raw data until Ctrl-C
```

## Wireless headband (battery + Bluetooth)

The headband runs on a LiPo on the XIAO's battery pads and advertises as
`NOA-Headband`. Every tool that reads the headband uses USB if a board is
plugged in, otherwise Bluetooth; force one with `--port ble` or `--port /dev/cu.usbmodem...`.
Each row carries a frame counter (`seq`); `sensors.fnirs_clean` reports lost
frames and arrival jitter under `link` in `processed/report.json`.

## Recording a session

```bash
# Polar strap only: creates the session, records until Ctrl-C (or --minutes), uploads
/usr/bin/python3 -m sensors.polar --subject S01 --activity cycling

# Several sensors in one session: create it first, then point each recorder at it
/usr/bin/python3 -m cloud new --subject S01 --activity cycling
/usr/bin/python3 -m sensors.polar    --session sessions/<id>
/usr/bin/python3 -m sensors.headband --session sessions/<id>
```

Desk session (cognitive load without exercise), headband over USB:

```bash
/usr/bin/python3 -m cloud new --subject S01 --activity desk --notes "sleep, caffeine, time of day"
SESSION=$(ls -td sessions/*_S01_desk | head -1)
/usr/bin/python3 -m tasks.pvt --session $SESSION --when pre     # 3-min reaction-time test
/usr/bin/python3 -m sensors.fnirs_check --session $SESSION      # fit check, 60 s baseline, work until Ctrl-C;
                                                                # type "kss 4" + Enter every 5 min
/usr/bin/python3 -m tasks.pvt --session $SESSION --when post
/usr/bin/python3 -m sensors.fnirs_clean $SESSION
/usr/bin/python3 -m cloud upload $SESSION
```

Recorders upload only their own files plus `meta.json`, then delete each local
file once S3 holds an identical copy (`--keep-local` to keep it, `--no-upload`
to stay offline). If the upload fails, files stay on disk and the retry command
is printed. Do 3 stomps on camera at the start to sync video and sensors.

## Phone app (live fatigue cues)

Run it next to the recorders; it reads the files they write, so it never takes the USB port or
the Bluetooth link from them. Open the printed address on a phone on the same Wi-Fi.

```bash
/usr/bin/python3 -m app --session $SESSION                 # live: follows headband.csv, events, polar_hr.csv
/usr/bin/python3 -m app --session $SESSION --camera 0      # + webcam pose for muscle cues
/usr/bin/python3 -m app --replay sessions/<id> --speed 10  # replay a finished session as if live
/usr/bin/python3 -m app                                    # summaries and readiness only
/usr/bin/python3 -m app.evaluate --onsets ../noa_analysis/outputs/changepoint_summary.json
```

Cues start after the recorder's "ride start" mark plus a personal reference period (cycling
60-180 s, desk 60-240 s). Tap "Enable sound, voice and vibration" once on the phone (browsers
only play sound after a tap; iPhones do not vibrate from web pages). KSS taps and pauses from the
phone go to `app_events.json`, cues to `app_cues.json`, both in the session folder (uploaded with
the session). To install it as an app, open it on the laptop at localhost and use the browser's
install option; on a phone, Share > Add to Home Screen.

## Video analysis

```bash
/usr/bin/python3 -m pose cycling --source bike.mp4 --save-video --no-display
/usr/bin/python3 -m pose cycling --session sessions/<id>   # uses <id>/video.mp4, writes <id>/pose/
/usr/bin/python3 -m cloud upload sessions/<id> --delete-local
```

## Sessions in S3

All recordings live only in S3 (`s3://noa-data-<account>-eu-west-2`, encrypted, private, versioned).
Nothing under `sessions/` is committed: `.gitignore` excludes it and any CSV or video file.
Pull a session to work on it, and delete the local copy afterwards.

```bash
/usr/bin/python3 -m cloud list
/usr/bin/python3 -m cloud pull <id> [--no-video]
```

```
raw/sessions/<id>/          as recorded (headband.csv, polar_*.csv, pvt_*.csv, video, meta.json); never modified
derived/processed/<id>/     sensors.fnirs_clean output (headband_clean.csv, report.json)
derived/pose/<id>/          pose output (frames.csv, cycles.csv, summary.json)
```

## Data access for reviewers

**Dataset download:** [`noa-data-v1.zip`](https://github.com/vaibhav-dot/noa/releases/tag/data-v1)
(13 MB, GitHub release `data-v1`). It holds all six sessions used in the report: raw headband,
Polar and reaction-time files, the processed haemoglobin and the pose output, with a data dictionary.
Unzip it and copy `sessions/` into the repository root to run the code on it.

Subjects are pseudonymised (S01, P01-P03); the code-to-name key is never stored in S3 or in the
release. Videos show participants, so they are excluded from the release and kept only in S3.
The release is an export: AWS S3 remains the system's storage, written by the recorders and read
by the analysis and the app (see `cloud/`).

The options below give access to the live S3 copy instead.

**Download links (no AWS account needed).** Time-limited HTTPS links to every file,
without videos unless `--video` is given:

```bash
/usr/bin/python3 -m cloud share --days 7 --out links.txt
```

Links stop working after `--days` (at most 7), or earlier if the credentials that signed
them expire: links signed from an `aws login` session last only as long as that session.

**Read-only AWS access (longer review).** The stack's `noa-reader` policy allows listing and
downloading, never changing or deleting. Create an IAM user (or role) for the reviewer,
attach `noa-reader`, and send its access key privately. The reviewer then runs:

```bash
aws configure                                   # the key, region eu-west-2
NOA_BUCKET=<bucket> python3 -m cloud list
NOA_BUCKET=<bucket> python3 -m cloud pull <id> --no-video
```

Delete the reviewer's key or user when the review is over.
