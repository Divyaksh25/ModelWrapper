# Hero booth (offline)

People step up to a webcam at the demo PC. A few seconds later the big screen shows their photo next to them drawn as the hero from `assets/hero_sheet.jpg`: same costume, visor and painting style, with their face, beard, skin tone and hair.

It runs a local image model on the demo PC; nothing goes to the internet.

Needs: Windows 10/11, NVIDIA RTX GPU with 8 GB, Python 3.11, a webcam, about 3 GB free disk (plus 7 GB if demo2 is not on the same PC). All settings are in `config.toml`.

## Setup (once, with internet)

1. Install Python 3.11 from python.org (tick "Add python.exe to PATH").
2. Update the NVIDIA driver (580 or newer).
3. Double-click `setup.bat`. It creates `.venv`, installs PyTorch and the packages, and downloads the models.
   - The SDXL image model is shared with demo2: `sdxl_dir = "../demo2/models"` in `config.toml`. If demo2 is not next to this folder, set `sdxl_dir = "models"` first and setup downloads it (~7 GB).
   - Face models (~1.3 GB) go into `models\`.
4. When it prints "Setup done" you can disconnect from the internet.

In `config.toml` change `admin_key`.

## Run

1. Close demo2 first if it is running: both need the whole GPU.
2. Double-click `run.bat`. After about a minute the booth (`http://localhost:8766/`) and the screen (`http://localhost:8766/screen`) open in the browser.
3. Drag the screen window to the projector and press F11.
4. On the booth page, allow the camera. Pick another camera from the list if there are several.

## At the booth

- Frame the person's face inside the dashed oval, good light on the face, nothing covering it.
- Press **Take photo** or Space: 3-2-1, flash, done. If no face is found, the booth says so straight away; take it again.
- **person / man / woman** changes one word in the prompt. "person" works for everyone; the other two can help with hair.
- The screen shows the photo at once and the hero about 4 seconds later. Several people can be queued.

## Photos and privacy

The photos are of real people. Tell people before you take their photo that it goes on the big screen.

- **Hide** takes a result off the screen and keeps it.
- **Delete** removes the photo and the hero image from the PC.
- **Delete all photos** at the end of the event empties `outputs\demo3.db`.
- `keep_photos = false` in `config.toml` keeps everything in memory only: nothing is written to disk, and everything is gone when `run.bat` is closed.

## Tuning the look

In `config.toml`:

- `[generation] strength`: 0.75 (default) repaints the face in the hero's style. Lower (0.5) looks more like the photo but less like a drawing. Strength steps are coarse with this model: 0.5, 0.75 and 1.0 differ; values in between round down.
- `[generation] face_scale`: identity strength, 0.6–1.5.
- `[hero] visor`: 0 = the person's own eyes, 1 = the hero's solid visor.
- `[hero] box`: which part of the sheet is the base portrait. The default is the neutral bust, bottom left. Another expression bust works the same way; check with `python -m server.hero some_photo.jpg`, which writes `outputs\hero_base.png` and `outputs\composite.png`.
- `[hero] prompt`: the description of the hero.

## Troubleshooting

- "Camera not available": another app (Teams, Zoom, Camera) holds the webcam; close it and reload. The camera only works on the PC itself (`localhost`), not from another device.
- "No face found": face the camera, more light, step closer.
- Very slow (over 20 s per hero): something else is using the GPU (demo2, a game, a browser with many tabs). Close it and restart `run.bat`.
- "CUDA not available": update the NVIDIA driver, reboot.
- "models missing": run `setup.bat` with internet, or fix `sdxl_dir`.

## Test checklist

1. `setup.bat` completes; with the network off, `run.bat` starts and opens both pages.
2. The booth shows the webcam; Take photo puts the person on the screen in under 6 seconds.
3. A photo with no face (point the camera at the wall) is refused with a message.
4. Three photos in a row arrive in order.
5. Hide and Delete work; Delete all photos empties the list.
6. A restart keeps earlier results (unless `keep_photos = false`).
