import yt_dlp
import librosa
import os
import random
import numpy as np
import tkinter as tk

from pathlib import Path
from pydub import AudioSegment
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from generated_image_layers import (data_collector, get_funky, layer_config, color_palettes)

#Save keybind (Ctrl+S)
#Randomize palettes (Ctrl+R)
#Randomize layer enables (Ctrl+E)
#Palette setters (Ctrl+1 through Ctrl+=)

current_dir = os.path.dirname(os.path.abspath(__file__))

#Funny haha library needs to be routed cause of errros :(
#pydub needs ffmpeg. Looks in FFMPEG_DIR (env var), then ./ffmpeg/bin or an
#./ffmpeg-*/bin folder next to this script, and otherwise uses ffmpeg on your PATH.
import glob
ffmpeg_candidates = [os.environ.get("FFMPEG_DIR", ""), os.path.join(current_dir, "ffmpeg", "bin")]
ffmpeg_candidates += sorted(glob.glob(os.path.join(current_dir, "ffmpeg-*", "bin")))  # e.g. ffmpeg-8.0-full_build/bin
ffmpeg_dir = next((d for d in ffmpeg_candidates if d and os.path.isdir(d)), "")
if ffmpeg_dir:
    exe = ".exe" if os.name == "nt" else ""
    AudioSegment.converter = os.path.join(ffmpeg_dir, "ffmpeg" + exe)
    AudioSegment.ffprobe = os.path.join(ffmpeg_dir, "ffprobe" + exe)
    os.environ["PATH"] += os.pathsep + ffmpeg_dir
gear_path = os.path.join(current_dir, "gear_icon.png")

palette_order = [
    "Warm", "Cool", "Black", "White",
    "Sunset", "Ocean", "Aurora", "Inferno",
    "Vaporwave", "EVIL WOODS!!!", "Hallow", "Deep Dark"
]

class MUZEART_Program:
    def __init__(self, root):
        self.root = root
        self.root.title("MUZEART")
        self.root.geometry("800x600")
        self.gear_tk = ImageTk.PhotoImage(Image.open(gear_path).resize((20, 20)))

        #logo
        self.logo = tk.Label(root, text="MUZEART", font=("Jokerman", 28))
        self.logo.pack(pady=10)

        #YouTube link row & settings gear
        link_block = tk.Frame(self.root)
        link_block.pack(pady=(10, 20), anchor="center")

        self.root.grid_columnconfigure(0, weight=1)  #center the frame itself

        #label
        tk.Label(link_block, text="YouTube Link:").grid(row=0, column=0, columnspan=2, pady=(0, 4))

        #entry
        self.link_entry = tk.Entry(link_block, width=60) #fixed size
        self.link_entry.grid(row=1, column=0)

        gear_btn = tk.Button(link_block, image=self.gear_tk, command=self.open_settings, borderwidth=0, highlightthickness=0)
        gear_btn.grid(row=1, column=1, padx=(6, 0))

        #center the whole two-column block within link_block
        link_block.grid_columnconfigure(0, weight=1)
        link_block.grid_columnconfigure(1, weight=1)

        gear_btn = tk.Button(
            link_block,
            image=self.gear_tk,
            command=self.open_settings,
            borderwidth=0,
            highlightthickness=0
        )
        gear_btn.grid(row=1, column=1, padx=(6, 0))

        #center our ui horizontally
        link_block.grid_columnconfigure(0, weight=1)
        link_block.grid_columnconfigure(1, weight=0)
        link_block.grid_columnconfigure(2, weight=1)

        #Get Funky button
        self.commence_btn = tk.Button(root, text="Get Funky", command=self.process_link)
        self.commence_btn.pack(pady=10)

        #Save keybind (Ctrl+S)
        self.root.bind("<Control-s>", self.save_png)
        #Randomize palettes (Ctrl+R)
        self.root.bind("<Control-r>", self.randomize_palettes)
        #Randomize layer enables (Ctrl+E)
        self.root.bind("<Control-e>", self.randomize_enables)
        #Palette setters (Ctrl+1 through Ctrl+=)
        self.root.bind("<Control-Key-1>", lambda e: self.set_all_palettes("Warm"))
        self.root.bind("<Control-Key-2>", lambda e: self.set_all_palettes("Cool"))
        self.root.bind("<Control-Key-3>", lambda e: self.set_all_palettes("Black"))
        self.root.bind("<Control-Key-4>", lambda e: self.set_all_palettes("White"))
        self.root.bind("<Control-Key-5>", lambda e: self.set_all_palettes("Sunset"))
        self.root.bind("<Control-Key-6>", lambda e: self.set_all_palettes("Ocean"))
        self.root.bind("<Control-Key-7>", lambda e: self.set_all_palettes("Aurora"))
        self.root.bind("<Control-Key-8>", lambda e: self.set_all_palettes("Inferno"))
        self.root.bind("<Control-Key-9>", lambda e: self.set_all_palettes("Vaporwave"))
        self.root.bind("<Control-Key-0>", lambda e: self.set_all_palettes("EVIL WOODS!!!"))
        self.root.bind("<Control-Key-minus>", lambda e: self.set_all_palettes("Hallow"))
        self.root.bind("<Control-Key-equal>", lambda e: self.set_all_palettes("Deep Dark"))

        #Image generation placeholders
        self.generated_image = None
        self.output_wav = None
        self.song_title = None
        self.song_duration = None

        #layer control panel
        self.layer_names = [
            ("background", "Background"),
            ("bass_swells", "Bass Swells"),
            ("waveline", "Waveline"),
            ("blobs", "Blobs"),
            ("streaks", "Paint Streaks"),
            ("spirals", "Spirals"),
            ("sparks", "Sparks"),
            ("timeline", "Timeline"),
            ("text", "Song Name"),
        ]

        palette_names = list(color_palettes.keys())      # or list(color_palettes.keys())
        self.layer_enabled = {k: tk.BooleanVar(value=True) for k, _ in self.layer_names}
        self.layer_palette = {k: tk.StringVar(value=palette_names[0]) for k, _ in self.layer_names}

    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Layer & Palette Settings")
        win.geometry("440x420")

        ctl = tk.LabelFrame(win, text="Layer and Palette Settings", padx=8, pady=8)
        ctl.pack(fill="both", expand=True, padx=10, pady=10)

        palette_names = list(color_palettes.keys())

        for key, label in self.layer_names:
            row = tk.Frame(ctl)
            row.pack(fill="x", pady=4)

            #checkbox
            tk.Checkbutton(row, text=label, variable=self.layer_enabled[key]).pack(side="left")

            #palette dropdown
            tk.Label(row, text="Palette:").pack(side="left", padx=8)
            om = tk.OptionMenu(row, self.layer_palette[key], *palette_names)
            om.pack(side="left")
    
    def process_link(self):
        yt_link = self.link_entry.get().strip()

        if not yt_link:
            messagebox.showerror("ERROR", "Please provide a YouTube link.")
            return
        
        try:
            #Download the audio mp3 from the video link
            ydl_opts = {
                "format": "ba[ext=m4a]/bestaudio/best",
                "outtmpl": "downloaded_song.%(ext)s",
                "restrictfilenames": True,
                "windowsfilenames": True,
                "noplaylist": True,
                "postprocessors": [{"key":"FFmpegExtractAudio","preferredcodec":"mp3","preferredquality":"192"}],
                "quiet": True, "no_warnings": True,
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(yt_link, download=True)
                self.song_title = info.get("title", "Unkown Song")
                self.song_duration = info.get("duration", 0) #This is stored as seconds

            download_base = "downloaded_song"
            mp3_file = f"{download_base}.mp3"
            wav_file = f"{download_base}.wav"

            #if postprocessor didn’t produce an MP3 somehow
            if not os.path.exists(mp3_file):
                try:
                    mp3_file = str(Path(ydl.prepare_filename(info)).with_suffix(".mp3"))
                except Exception:
                    for ext in ("m4a", "webm", "opus"):
                        cand = f"{download_base}.{ext}"
                        if os.path.exists(cand):
                            mp3_file = cand
                            break

            sound = AudioSegment.from_file(mp3_file)   #handles mp3/m4a/webm/opus
            sound.export(wav_file, format="wav")
            self.output_wav = wav_file

            deets = data_collector(self.output_wav, librosa)

            #Build layer options
            layer_options = {}
            for key, _ in self.layer_names:
                layer_options[key] = layer_config(
                    enabled=self.layer_enabled[key].get(),
                    palette_name=self.layer_palette[key].get()
                )
            
            img_size = (1400,700)
            metadata = {"title": self.song_title, "duration": int(self.song_duration or 0)}
            final_img = get_funky(img_size, deets, metadata, layer_options)

            self.generated_image = final_img
            preview = final_img.resize((840, 420))
            preview_tk = ImageTk.PhotoImage(preview)
            panel = tk.Label(self.root, image=preview_tk)
            panel.image = preview_tk
            panel.pack(pady=8)

            messagebox.showinfo("SUCCESS", f"Generated artwork for:\n{self.song_title}")
        except Exception as e:
            messagebox.showerror("ERROR", f"Failed to process link:\n{str(e)}")

    def save_png(self, event = None):
        if self.generated_image is None:
            messagebox.showerror("ERROR", "No image generated yet.")
            return
            
        file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")], initialfile=f"{self.song_title}.png")
        if file_path:
            self.generated_image.save(file_path)
            messagebox.showinfo("Saved", f"Image saved as {file_path}")

    def randomize_palettes(self, event=None):
        names = list(color_palettes.keys())
        for key in self.layer_palette:
            self.layer_palette[key].set(random.choice(names))

    def randomize_enables(self, event=None):
        for key in self.layer_enabled:
            #70% chance ON, 30% OFF
            self.layer_enabled[key].set(random.random() < 0.7)

    def set_all_palettes(self, name: str):
        """Set every layer's palette to the given name."""
        try:
            _ = color_palettes[name]   #validate name early
        except KeyError:
            print(f"[WARN] Unknown palette name: {name}")
            return
        for key in self.layer_palette:
            self.layer_palette[key].set(name)

if __name__ == "__main__":
    root = tk.Tk()
    app = MUZEART_Program(root)
    root.mainloop()