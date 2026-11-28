import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List
from PIL import Image, ImageDraw, ImageFilter

color_palettes: Dict[str, Tuple[Tuple[int,int,int], Tuple[int,int,int]]] = {
    "Warm": ("#FFE000", "#FF512F"),
    "Cool": ("#5DADE2", "#154360"),
    "Black": ("#232526", "#414345"),
    "White": ("#C9D6CF", "#FAF3E0"),
    "Sunset": ("#CC5FFF", "#FEB47B"),
    "Ocean": ("#2E3192", "#1BFFFF"),
    "Aurora": ("#6EE7B7", "#A78BFA"),
    "Inferno": ("#FF512F", "#1F0000"),
    "Vaporwave": ("#FF00CC", "#3333FF"),
    "EVIL WOODS!!!": ("#6A9113", "#141517"),
    "Hallow": ("#E0C3FC", "#8EC5FC"),
    "Deep Dark": ("#000000", "#0F9B8E")
}

def norm(x):
    x = np.asarray(x, dtype=float)
    return (x - np.min(x)) / (np.ptp(x) + 1e-6)

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def blend_colors(a, b, t: float):
    if isinstance(a, str):
        a = hex_to_rgb(a)
    if isinstance(b, str):
        b = hex_to_rgb(b)
    a = np.array(a, float); b = np.array(b, float)
    t = float(np.clip(t, 0.0, 1.0))
    c = a*(1-t) + b*t
    return (int(c[0]), int(c[1]), int(c[2]))

def lerp(a, b, t):
    return a + (b - a) * t

def smooth1d(v, window=9):
    v = np.asarray(v, float)
    window = max(3, int(window) | 1)
    k = np.ones(window) / window
    return np.convolve(v, k, mode="same")

def bezier_quad(p0, p1, p2, t):
    u = 1 - t
    return (
        u*u*p0[0] + 2*u*t*p1[0] + t*t*p2[0],
        u*u*p0[1] + 2*u*t*p1[1] + t*t*p2[1]
    )

def stroke_path_tapered(draw: ImageDraw.ImageDraw, pts, w0, w1, color, alpha=180):
    if len(pts) < 2: 
        return
    for i in range(len(pts)-1):
        t = i / (len(pts)-2 + 1e-6)
        w = lerp(w0, w1, t)
        x, y = pts[i]
        r = max(1, int(w/2))
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(color[0], color[1], color[2], alpha))

def data_collector(wav_path, librosa):
    y, sr = librosa.load(wav_path, sr=None)
    hop = 512

    #HPSS
    y_h, y_p = librosa.effects.hpss(y)

    #Tempo and Beat grid
    temp, beats = librosa.beat.beat_track(y=y_p, sr=sr, trim=False)

    if len(beats) < 4:
        beats = np.arange(0, len(y)//hop) #dummy grid
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)

    #Onsets -> marking starts of major notes
    onset_env = librosa.onset.onset_strength(y=y_p, sr=sr)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)

    #Frame-wise features
    rms_h = librosa.feature.rms(y=y_h, frame_length=2048, hop_length=hop)[0]
    rms_p = librosa.feature.rms(y=y_p, frame_length=2048, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y_h, sr=sr, hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_h, sr=sr, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y_h, hop_length=hop)[0]
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr)

    #low end
    S = np.abs(librosa.stft(y_h, n_fft=2048, hop_length=hop))**2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=64, fmax=8000)
    low_band = mel[0:4].sum(axis=0)

    def beat_sync(feat):
        f = np.asarray(feat)
        if f.ndim == 1: f = f[np.newaxis, :]
        agg = librosa.util.sync(f, beat_frames, aggregate=np.median)
        return agg.squeeze()
    
    #Sync to beats
    rH  = norm(beat_sync(rms_h))
    rP  = norm(beat_sync(rms_p))
    C   = norm(beat_sync(centroid))
    BW  = norm(beat_sync(bandwidth))
    FL  = norm(beat_sync(flatness))
    LOW = norm(beat_sync(low_band))
    CH  = beat_sync(chroma) #shape (12, n_beats)

    dom_pitch = np.argmax(CH, axis=0)

    return {
        "sr":sr,
        "hop":hop,
        "beat_times": beat_times,
        "onset_times": onset_times,
        "rH":rH,
        "rP":rP,
        "C":C,
        "BW":BW,
        "FL":FL,
        "LOW":LOW,
        "CH":CH,
        "dom_pitch":dom_pitch
    }

@dataclass
class layer_config:
    enabled: bool = True
    palette_name: str = "Warm"

def get_funky(img_size: Tuple[int,int], features: Dict, metadata: Dict, layer_options: Dict[str,layer_config]):
    """Return final PIL.Image based on enabled layers and per-layer palettes.
       img_size = (width, height); metadata={'title':str, 'duration': int seconds}
    """
    width, height = img_size
    img = Image.new("RGBA", img_size, (10,8,7,255))
    draw = ImageDraw.Draw(img)

    # shorthand
    rH = features["rH"]; rP = features["rP"]; C = features["C"]; BW = features["BW"]
    FL = features["FL"]; LOW = features["LOW"]; dom_pitch = features["dom_pitch"]
    beat_times = features["beat_times"]; onset_times = features["onset_times"]

    L, R = 40, width - 40
    def x_at_beat(k): 
        return int(L + (R - L) * (k / max(1, len(rH)-1)))

    #layers
    if layer_options.get("background", layer_config()).enabled:
        img = _layer_background(img, rH, C, FL, layer_options.get("background", layer_config()).palette_name)

    if layer_options.get("bass_swells", layer_config()).enabled:
        img = _layer_bass_swells(img, LOW, C, x_at_beat, layer_options.get("bass_swells", layer_config()).palette_name)

    if layer_options.get("waveline", layer_config()).enabled:
        img = _layer_waveline(img, rH, rP, C, x_at_beat)

    if layer_options.get("streaks", layer_config()).enabled:
        img = _layer_streaks_painterly(img, rH, C, BW, x_at_beat, layer_options.get("streaks", layer_config()).palette_name)

    if layer_options.get("blobs", layer_config()).enabled:
        img = _layer_blobs(img, rH, C, x_at_beat, layer_options.get("blobs", layer_config()).palette_name)

    if layer_options.get("spirals", layer_config()).enabled:
        img = _layer_spirals(img, rH, BW, C, dom_pitch, x_at_beat, layer_options.get("spirals", layer_config()).palette_name)

    if layer_options.get("sparks", layer_config()).enabled:
        img = _layer_sparks(img, rP, C, onset_times, beat_times, x_at_beat)

    if layer_options.get("timeline", layer_config()).enabled:
        img = _layer_timeline(img, metadata.get("duration", 0))

    if layer_options.get("text", layer_config()).enabled:
        img = _layer_text(img, metadata.get("title",""), metadata.get("duration",0))

    return img

def _get_palette(name: str):
    return color_palettes.get(name, color_palettes["Warm"])

def _layer_background(img, rH, C, FL, palette_name: str):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)
    d = ImageDraw.Draw(LAYER)

    #Base gradient = selected palette
    base_a, base_b = _get_palette(palette_name)

    #Secondary gradient used to cool/warm by flatness.
    #EX: if they picked Cool, blend in Warm; otherwise blend in Cool.
    secondary_name = "Warm" if palette_name == "Cool" else "Cool"
    sec_a, sec_b = _get_palette(secondary_name)

    n = len(C)
    for x in range(width):
        t = x / (width - 1)
        kf = t * (n - 1)
        k0 = int(np.floor(kf)); k1 = min(n - 1, k0 + 1); a = kf - k0

        c_val = (1 - a) * C[k0]  + a * C[k1]      #brightness along time
        f_val = (1 - a) * FL[k0] + a * FL[k1]     #noisiness along time

        base_col = blend_colors(base_a, base_b, c_val)
        sec_col  = blend_colors(sec_a,  sec_b,  c_val)

        #Use flatness to mix in some of the secondary hue
        mix  = 0.35 * f_val
        col  = blend_colors(base_col, sec_col, mix)

        d.line([(x, 0), (x, height)], fill=(col[0], col[1], col[2], 255))

    return Image.alpha_composite(img, LAYER.filter(ImageFilter.GaussianBlur(6)))

def _layer_bass_swells(img, LOW, C, x_at_beat, palette_name: str):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)
    d = ImageDraw.Draw(LAYER)

    a, b = _get_palette(palette_name)

    for k, lv in enumerate(LOW):
        x = x_at_beat(k)
        size  = int(80 + lv * 260)
        alpha = int(60 + lv * 120)
        y = int(height * 0.62)

        #Tint by spectral brightness so low end can shift color subtly
        #(darker songs stay toward 'a', brighter toward 'b')
        t   = 0.4 + 0.6 * np.clip(C[k], 0, 1)
        col = blend_colors(a, b, t) + (alpha,)

        d.ellipse((x - size, y - size, x + size, y + size), fill=col)

    return Image.alpha_composite(img, LAYER.filter(ImageFilter.GaussianBlur(4)))

def _layer_waveline(img, rH, rP, C, x_at_beat):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)

    d = ImageDraw.Draw(LAYER)
    base_y = int(height*0.12); amp_y = int(height*0.06)
    r_s = smooth1d(rH,7); c_s = smooth1d(C,7)

    pts=[]
    for k in range(len(r_s)):
        x = x_at_beat(k)
        y = base_y + int(amp_y*(0.5*r_s[k] + 0.35*c_s[k] - 0.3)) + int((np.random.rand()-0.5)*6)

        pts.append((x,y))

    for i in range(len(pts)-1):
        thick = int(6 + 10 * (0.6*rP[min(i,len(rP)-1)] + 0.4*rH[min(i,len(rH)-1)]))
        col = blend_colors((243,156,18), (52,152,219), 0.25 + 0.35*C[min(i,len(C)-1)])
        d.line([pts[i], pts[i+1]], fill=(col[0],col[1],col[2],180), width=thick)
        
    return Image.alpha_composite(img, LAYER.filter(ImageFilter.GaussianBlur(1.5)))

def _layer_blobs(img, rH, C, x_at_beat, palette_name: str):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)

    d = ImageDraw.Draw(LAYER)
    a,b = _get_palette(palette_name)

    for k, v in enumerate(rH):
        x = x_at_beat(k)
        y = int((1.0 - C[k]) * (height*0.55) + height*0.20)

        size = int(18 + v * 120)
        col = blend_colors(a, b, C[k])
        d.ellipse((x-size,y-size,x+size,y+size), fill=(col[0], col[1], col[2], int(90+v*120)))

    return Image.alpha_composite(img, LAYER.filter(ImageFilter.GaussianBlur(2)))

def _layer_streaks_painterly(img, rH, C, BW, x_at_beat, palette_name: str):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)

    d = ImageDraw.Draw(LAYER)
    a,b = _get_palette(palette_name)

    arc_scale = height*0.18
    stride = max(2, len(rH)//70)

    for k in range(0, len(rH), stride):
        x0 = x_at_beat(k)

        jitter_x = int((np.random.rand()-0.5)*(width)*0.02)
        jitter_y = int((np.random.rand()-0.5)*(height)*0.10)

        y0 = int((1.0 - C[k])*(height*0.60) + height*0.15) + jitter_y
        x0 = int(np.clip(x0 + jitter_x, 40, width-40))

        length = int(120 + rH[k] * (width*0.25))

        x2 = int(np.clip(x0 + length, 40, width-40))
        j = min(len(C)-1, k+stride)
        tilt = (C[j] - C[k]) * arc_scale
        y2 = int(np.clip(y0 + tilt, 0, height-1))

        bend_dir = 1 if np.random.rand()>0.5 else -1
        bump = bend_dir*(0.35 + 0.45*np.random.rand())*arc_scale

        xm = lerp(x0, x2, 0.5); ym = lerp(y0, y2, 0.5) - bump
        steps = 80

        pts = [bezier_quad((x0,y0),(xm,ym),(x2,y2), t/steps) for t in range(steps+1)]
        col = blend_colors(a, b, BW[k])
        w0 = 4 + int(10*rH[k]); w1 = max(1, int(2 + 5*(1-rH[k])))

        stroke_path_tapered(d, pts, w0, w1, col, alpha=175)
        
    return Image.alpha_composite(img, LAYER)

def _layer_spirals(img, rH, BW, C, dom_pitch, x_at_beat, palette_name: str):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)
    d = ImageDraw.Draw(LAYER)
    a,b = _get_palette(palette_name)

    def spawn_prob(k): 
        return 0.15 + 0.45*(0.6*rH[k] + 0.4*BW[k])
    
    for k in range(len(dom_pitch)):
        if np.random.rand() > spawn_prob(k): 
            continue

        cx = x_at_beat(k) + int((np.random.rand()-0.5)*(width)*0.04)
        cy = int((1.0 - C[k])*(height*0.55) + height*0.20 + (np.random.rand()-0.5)*height*0.15)
        cx = int(np.clip(cx, 40, width-40)); cy = int(np.clip(cy, int(height*0.10), int(height*0.90)))

        turns = 1.25 + 1.75*np.random.rand()
        base_r = 12 + 130*rH[k]; growth = 0.65 + 0.6*np.random.rand()
        steps = 120; dirr = 1 if (dom_pitch[k] % 2 == 0) else -1

        pts=[]
        for t in range(steps):
            s=t/(steps-1)
            ang = dirr*(2*math.pi*turns*s)
            r   = base_r*(1 + growth*s)
            x   = cx + r*math.cos(ang); y = cy + r*math.sin(ang)
            pts.append((int(x),int(y)))

        col = blend_colors(a, b, C[k])
        w0 = 6 + int(10*BW[k]); w1 = 1 + int(4*(1-rH[k]))
        stroke_path_tapered(d, pts, w0, w1, col, alpha=140)

    return Image.alpha_composite(img, LAYER.filter(ImageFilter.GaussianBlur(0.5)))

def _layer_sparks(img, rP, C, onset_times, beat_times, x_at_beat):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)

    d = ImageDraw.Draw(LAYER)

    for t in onset_times:
        k = np.searchsorted(beat_times, t)
        k = np.clip(k, 0, len(rP)-1)
        x = x_at_beat(k)
        y = int(height*0.12 + (1.0 - C[k])*40)

        size = int(3 + 8*rP[k])
        col = (255,230,180, 200) if C[k] < 0.5 else (255,150,150, 220)
        d.ellipse((x-size,y-size,x+size,y+size), fill=col)

    return Image.alpha_composite(img, LAYER)

def _layer_timeline(img, duration_s: int):
    width, height = img.size
    LAYER = Image.new("RGBA", (width, height), 0)
    d = ImageDraw.Draw(LAYER)
    L, R = 40, width-40; top = 24

    d.line([(L, top), (R, top)], fill=(255,255,255,180), width=2)
    total = max(0, int(duration_s))

    for s in range(0, total+1, 10):
        t = s / max(1, total)
        x = int(L + t*(R-L))

        h = 8 if s % 30 else 14
        d.line([(x, top-h//2),(x, top+h//2)], fill=(255,255,255,160), width=2)

        if s % 30 == 0:
            label = f"{s//60}:{s%60:02d}"
            d.text((x+4, top+6), label, fill=(255,255,255,200))

    return Image.alpha_composite(img, LAYER)

def _layer_text(img, title: str, duration_s: int):
    width, height = img.size
    d = ImageDraw.Draw(img)
    runtime = f"{duration_s//60}:{duration_s%60:02d}"
    d.text((10, height-22), f"{title} ({runtime})", fill=(255,255,255,230))
    
    return img