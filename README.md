# GlitchCam — Linux Mint

Desktop webcam/video glitch studio.

## Features
- Live webcam preview with glitch effects
- Record the processed webcam **with microphone sound** to MP4 (H.264 + AAC)
- Import a video and prepare a square Telegram video message (**keeps the audio**; videos without sound are rejected)
- Send directly from your personal Telegram account (Telethon). **You log in only once** — the session is saved

## Install
```bash
sudo apt update
sudo apt install ffmpeg pulseaudio-utils python3-venv python3-pip libgl1 libglib2.0-0 libxcb-cursor0 -y
cd GlitchCam
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Telegram setup
1. Create an API application at https://my.telegram.org and copy `api_id` and `api_hash`.
2. Enter them in the Telegram tab with the destination (`@username`, chat ID, or `me` for Saved Messages) and press Save.
3. Press **Log in to Telegram** once. Enter your phone number, the code and (if enabled) your 2FA password in the dialogs.
4. The session is stored in `~/.config/GlitchCam/personal_account.session` (folder mode 700, file mode 600). From now on sending needs no login.
   - Treat that file like a password. Never share it or upload it to GitHub.
   - If you change `api_id`, or terminate the session in Telegram → Settings → Devices, log in again.

## Recording with sound
Tick **Record microphone** and choose the input (`default` is the system default). After you stop, the app muxes video and audio and selects the file in the Video Converter tab, ready for "Prepare Round Video" and sending.

## Limits
Video messages are max 60 s, 640×640, H.264 + AAC mono.

## Effects (136 in the Effect drop-down)
- 6 classic + 30 original effects (`glitchcam/effects.py`)
- **Pack 1 - Scary / noisy / glitchy (50)** - `glitchcam/horror_effects.py`
  Static Storm, Tile Scramble, Void Noise, Drip Smear, Edge Ghost, Datamosh Smear, Bitcrush Color, Cursed Mosaic, Scan Tear,
  Row/Column Scramble, Channel Chaos, Hex Dump, Dead Channel, Analog Horror, Tracking Error, Dread Fog, Depth Void,
  Threshold Static, Rorschach, Watching Eyes, Vein Crawl, Stretch Streaks, Pixel Rain, Bloom Burn, Inverted Dread, Frame Stutter,
  Slitscan Horror, Scream Zoom, Feedback Tunnel, Fractured Mirror, Dither Dread, Glyph Corrupt, Hallucination, Burnt Film,
  CCTV Death, Blackout Strobe, Fluted Glass, Shatter Cells, Pixel Rot, Lens Rot, Radial Smear, Entropy Decay, Cursed Palette,
  Null Signal, Spectral Blotch, Infrared Corruption, Subliminal Words, Inverted Ghost, JPEG Death
- **Pack 2 - Surreal / abstract (50)** - `glitchcam/surreal_effects.py`
  Polar Warp, Log-Polar Tunnel, Mandala, Mirror Tiles, Tiny Planet, Crystallize, Stained Glass, Oil Paint, Pencil Ghost, Comic Ink,
  Halftone Dots, Gradient Rainbow, Emboss Void, Heat Haze, Ripple Pond, Black Hole, Bulge Chaos, Glass Orbs, Rubber Sheet, Row Melt,
  RGB Time Split, Motion Neon, Spectral Motion, Movement Only, Long Exposure, Droste Tunnel, Video Wall Chaos, Slot Machine,
  Sorted Skyline, Watercolor Bleed, Topo Lines, Psy Hue Spin, Duotone Drift, Inferno Flow, Frostbite, Sumi-e Ink, Gameboy Dither,
  Teletext, Radar Sweep, Sonar Rings, Barcode Reveal, Blinds Shift, Dust Disintegrate, Zoom Echo Rainbow, Solar Flare,
  Scribble Edges, Photo Finish, Lego Bricks, Game Of Life, Flow Field Paint

The **Intensity** slider changes how destructive each effect is. Some effects are time-based (Entropy Decay, Dust Disintegrate,
Radar Sweep...) or motion-based (Motion Neon, Movement Only, Spectral Motion) - move in front of the camera to see them work.
Adding your own: write `fx(frame_bgr, strength) -> frame_bgr` and register it in a pack's dictionary.
