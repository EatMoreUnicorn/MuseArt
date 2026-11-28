# MuseArt

**Turn any song into a piece of generative art.** Paste a YouTube link, and MuseArt
downloads the audio, analyzes it with [librosa](https://librosa.org), and paints a
1400×700 image from the song's features: layered shapes, lines and color driven by
the music.

Built by Connor Brooks and Layda for the Kappa Theta Pi Nu Chapter (Fall 2025).

![Caravan](examples/caravan.jpg)

| | |
|---|---|
| ![Tame Impala – Loser](examples/tame-impala-loser.jpg) | ![Fall Out Boy – Immortals](examples/fall-out-boy-immortals.jpg) |

## Features
- YouTube link in, PNG out
- Audio analysis with librosa (tempo, energy, frequency content and more)
- Layered artwork: turn each layer on or off and give it its own palette
- 12 color palettes, from Warm and Ocean to Vaporwave and EVIL WOODS!!!
- Live preview in a Tkinter desktop app

![Color palettes](docs/palettes.png)

## Keyboard shortcuts
| Keys | Action |
|---|---|
| Ctrl+S | Save the image as PNG |
| Ctrl+R | Randomize every layer's palette |
| Ctrl+E | Randomize which layers are on |
| Ctrl+1 … Ctrl+= | Set every layer to one palette |

## Running it
1. Install Python 3.10+ and the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Install **ffmpeg** (needed to convert the audio). Either put it on your PATH,
   put the ffmpeg download folder (e.g. `ffmpeg-8.0-full_build`) next to `MUZEART.py`, or set the
   `FFMPEG_DIR` environment variable to that folder.
3. Run:
   ```
   python MUZEART.py
   ```
4. Paste a YouTube link, adjust layers and palettes with the ⚙ button, and press Ctrl+S to save.

## Files
- `MUZEART.py`: the desktop app (UI, download and audio conversion)
- `generated_image_layers.py`: audio feature extraction, palettes and the drawing layers
- `gear_icon.png`: the settings button icon
