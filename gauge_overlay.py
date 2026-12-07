#!/usr/bin/env python3
"""Burn a motorcycle G-meter + lean-angle gauge + speed into a video, from GoPro telemetry.

  gauge_overlay.py GS010219_123.mp4 -ss 14:14 -to 16:22 -o out.mp4 [ffmpeg output options...]
  gauge_overlay.py GS010219_123.mp4 -ss 14:14 --frame 15:02     # one PNG still to check the look
  gauge_overlay.py GS010219.mp4 -ss 3:00 -t 40 -o part.mp4      # section of a full-length export

Times are ffmpeg-style ([[hh:]mm:]ss[.frac]) and always mean a position in the ORIGINAL
recording, i.e. what GoPro Player shows while trimming:
  trimmed export     -ss = where the clip starts (-to is only checked against its length)
  full-length export -ss/-to/-t = the section to render
Telemetry: --telemetry, else the recording next to the video (GS010219_123.mp4 -> GS010219.360/.LRV;
the .LRV carries identical telemetry), else the export's own GPMF track, which GoPro Player
mis-times in trimmed exports (corrected for when -ss is given, see embedded_start).
Everything after -o OUT is passed to ffmpeg as output options, e.g.
  -o out.mp4 -vf "lut3d=GoPro_Flat.cube" -c:v libx265 -crf 22 -tag:v hvc1
-vf/-filter:v grades the footage only (applied before the gauges are drawn on).
Several videos can be given at once (no -o/-ss); each gets <name>_gauges.mp4.
"""
import argparse, json, os, re, shlex, subprocess, sys, time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpmf import read_gpmf          # noqa: E402
from motion import Motion           # noqa: E402

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FONT_REG = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
FONT_MONO_REG = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
WHITE = (255, 255, 255)
SHIFT = 4                     # cv2 sub-pixel precision bits
SUB = 1 << SHIFT


# ----------------------------------------------------------------- drawing kit
# Images are premultiplied RGBA uint8 (cv2 anti-aliasing on a transparent layer
# yields exactly premultiplied pixels); converted to straight alpha for ffmpeg.

def P(x, y):
    return (int(round(x * SUB)), int(round(y * SUB)))


def over(dst, layer, opacity=1.0):
    """Composite premultiplied `layer` over `dst` (same shape) in place."""
    if opacity != 1.0:
        layer = cv2.multiply(layer, (opacity,) * 4)
    inv = cv2.merge([255 - layer[..., 3]] * 4)
    dst[:] = cv2.add(layer, cv2.multiply(dst, inv, scale=1 / 255.0))


def col(rgb, a=1.0):
    return (rgb[0], rgb[1], rgb[2], 255) if a == 1.0 else tuple(int(c * a) for c in rgb) + (int(255 * a),)


@lru_cache(maxsize=64)
def font_for(px, bold=True, mono=False):
    return ImageFont.truetype((FONT_MONO if bold else FONT_MONO_REG) if mono else (FONT if bold else FONT_REG), px)


def mono_width(n, px):
    """pixel width of an n-character readout in the monospaced font"""
    return int(np.ceil(font_for(px, True, True).getlength('0' * n))) + 4


@lru_cache(maxsize=4096)
def text_patch(s, px, rgb=WHITE, bold=True, mono=False):
    font = font_for(px, bold, mono)
    if mono:
        # fixed cell: width from advances (leading spaces count), height from a fixed glyph set,
        # so a readout of a fixed-width format never shifts as its digits change
        _, t, _, b = font.getbbox('0123456789g°-')
        l, r = 0, int(np.ceil(font.getlength(s)))
    else:
        l, t, r, b = font.getbbox(s)
    m = Image.new('L', (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(m).text((2 - l, 2 - t), s, font=font, fill=255)
    a = np.asarray(m, np.float32) / 255.0
    out = np.zeros(a.shape + (4,), np.uint8)
    for i in range(3):
        out[..., i] = (a * rgb[i]).astype(np.uint8)
    out[..., 3] = (a * 255).astype(np.uint8)
    return out


def blit_text(dst, s, px, cx, cy, rgb=WHITE, bold=True, anchor='c', mono=False):
    p = text_patch(s, px, rgb, bold, mono)
    h, w = p.shape[:2]
    x0 = int(round(cx - (w / 2 if anchor == 'c' else (w if anchor == 'r' else 0))))
    y0 = int(round(cy - h / 2))
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + w, dst.shape[1]), min(y0 + h, dst.shape[0])
    if x2 > x1 and y2 > y1:
        over(dst[y1:y2, x1:x2], p[y1 - y0:y2 - y0, x1 - x0:x2 - x0])


def rounded_rect(img, x0, y0, x1, y1, r, color):
    r = int(r); x1 -= 1; y1 -= 1          # cv2 end coordinates are inclusive
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def g_color(g):
    """green -> yellow -> red as |g| grows (0.6 g and up is red)."""
    stops = [(0.0, (90, 230, 120)), (0.35, (255, 215, 50)), (0.6, (255, 70, 55))]
    for (g0, c0), (g1, c1) in zip(stops, stops[1:]):
        if g <= g1:
            f = max(0.0, (g - g0) / (g1 - g0))
            return tuple(int(c0[i] + f * (c1[i] - c0[i])) for i in range(3))
    return stops[-1][1]


def lean_color(d):
    """green up to ~15 deg, yellow at 30, red from 45."""
    d = abs(d)
    return g_color(0.35 * d / 30 if d <= 30 else 0.35 + 0.25 * min(1.0, (d - 30) / 15))


# ----------------------------------------------------------------- the overlay
class Overlay:
    def __init__(self, W, H, fps, gmax=1.0, felt=False, scale=1.0, trail_s=1.0, opacity=0.5):
        s = H / 1080.0 * scale
        self.s, self.W, self.H, self.fps = s, W, H, fps
        self.gmax, self.felt = gmax, felt
        self.trail = max(2, int(round(trail_s * fps)))
        m = int(36 * s)                                   # margin from frame edge
        # G-meter geometry: circle fills the box; readout sits in the box's bottom-right corner,
        # outside the ring (box is widened just enough for that)
        self.R = 150 * s
        gpad = 24 * s
        self.gfs = int(46 * s)                            # G readout font size
        tw = mono_width(5, self.gfs); th = text_patch('0.00g', self.gfs, mono=True).shape[0]
        cm = 10 * s                                       # readout margin from box edge
        side = 2 * (self.R + gpad)
        dx = side - cm - tw - (self.R + gpad); dy = side - cm - th - (self.R + gpad)
        need = self.R + 8 * s                             # clearance of the readout from the centre
        extra = max(0.0, np.sqrt(max(need ** 2 - dy ** 2, 0)) - dx) if dy < need else 0.0
        gw = int(np.ceil(side + extra)); gh = int(np.ceil(side))
        self.gread = (gw - cm, gh - cm - th / 2)          # right edge / v-centre of readout, box coords
        # lean geometry
        # lean geometry: same plate height as the G-meter; arc on top, readouts below the baseline
        self.RL = 190 * s
        ltop = 24 * s
        lw = int(2 * (self.RL + 24 * s)); lh = gh
        self.lfs = int(52 * s)                            # lean / speed readout font size
        self.lread = (ltop + self.RL + gh) / 2            # readout v-centre (box coords): middle of the space below
        # compact canvas: [G-meter box | lean box], bottom-aligned; ffmpeg crops it
        # apart and places each box in its corner (keeps per-frame work small)
        gw += gw % 2; lw += lw % 2
        ch = max(gh, lh); ch += ch % 2
        self.cw, self.ch, self.gw, self.lw = gw + lw, ch, gw, lw
        self.gbox = (0, ch - gh, gw, ch)
        self.lbox = (gw, ch - lh, gw + lw, ch)
        self.gpos = (m, H - m - ch)              # screen position of each box's crop
        self.lpos = (W - m - lw, H - m - ch)
        self.gc = (self.gbox[0] + self.R + gpad, self.gbox[1] + self.R + gpad)
        self.lp = (self.lbox[0] + lw / 2, self.lbox[1] + ltop + self.RL)
        self.lread += self.lbox[1]
        self.hist = []
        self.lean_lo = self.lean_hi = None               # observed lean range so far (deg, +left)
        self.static = self._static(opacity)

    def _static(self, opacity):
        s = self.s
        img = np.zeros((self.ch, self.cw, 4), np.uint8)
        # backdrops
        bg = np.zeros_like(img)
        for (x0, y0, x1, y1) in (self.gbox, self.lbox):
            rounded_rect(bg, x0, y0, x1, y1, 26 * s, (0, 0, 0, 255))
        over(img, bg, opacity)
        lay = np.zeros_like(img)
        cx, cy = self.gc; R = self.R
        # G rings: outer = gmax, one inner at gmax/2
        cv2.circle(lay, P(cx, cy), int(R * SUB), col(WHITE), max(1, int(round(2.5 * s))), cv2.LINE_AA, SHIFT)
        cv2.circle(lay, P(cx, cy), int(R / 2 * SUB), col(WHITE, 0.5), max(1, int(round(1.5 * s))), cv2.LINE_AA, SHIFT)
        for a, b in (((cx - R, cy), (cx + R, cy)), ((cx, cy - R), (cx, cy + R))):
            cv2.line(lay, P(*a), P(*b), col(WHITE, 0.3), max(1, int(s)), cv2.LINE_AA, SHIFT)
        over(img, lay)

        # lean semicircle
        px, py = self.lp; RL = self.RL
        lay = np.zeros_like(img)
        cv2.ellipse(lay, P(px, py), P(RL, RL), 0, 180, 360, col(WHITE), max(1, int(round(2.5 * s))), cv2.LINE_AA, SHIFT)
        # coloured zone band just inside the arc (same color scale as the needle)
        for d in range(-60, 60):
            c = lean_color(abs(d + 0.5))
            a0, a1 = 270 - d - 1, 270 - d
            cv2.ellipse(lay, P(px, py), P(RL - 9 * s, RL - 9 * s), 0, a0, a1, col(c, 0.75),
                        max(1, int(round(7 * s))), cv2.LINE_AA, SHIFT)
        cv2.line(lay, P(px - RL - 6 * s, py), P(px + RL + 6 * s, py), col(WHITE, 0.6), max(1, int(2 * s)), cv2.LINE_AA, SHIFT)
        for d in range(-80, 81, 10):
            r0 = RL - (30 if d % 30 == 0 else 20) * s
            if abs(d) > 60:
                r0 = RL - 12 * s
            a = np.radians(d)
            cv2.line(lay, P(px - r0 * np.sin(a), py - r0 * np.cos(a)), P(px - RL * np.sin(a), py - RL * np.cos(a)),
                     col(WHITE, 0.9 if d % 30 == 0 else 0.55), max(1, int(round((2 if d % 30 == 0 else 1.3) * s))),
                     cv2.LINE_AA, SHIFT)
        over(img, lay)
        return img

    def render(self, v):
        """v: dict of scalar lat_g, lon_g, lean (deg), speed (m/s); NaN = no data."""
        s = self.s
        img = self.static.copy()
        nan = lambda x: x is None or not np.isfinite(x)
        # ---------- G-meter
        cx, cy = self.gc; R = self.R
        lat = 0.0 if nan(v['lat_g']) else v['lat_g']
        lon = 0.0 if nan(v['lon_g']) else v['lon_g']
        sign = -1 if self.felt else 1
        x, y = -lat * sign, lon * sign            # +x right on screen, +y up on screen
        mag = float(np.hypot(lat, lon))
        k = R / self.gmax
        lim = 1.08 * R
        dx, dy = x * k, y * k
        rr = np.hypot(dx, dy)
        if rr > lim:
            dx, dy = dx * lim / rr, dy * lim / rr
        self.hist.append((cx + dx, cy - dy, mag))
        self.hist = self.hist[-self.trail:]
        x0, y0, x1, y1 = self.gbox
        roi = img[y0:y1, x0:x1]
        lay = np.zeros_like(roi)
        n = len(self.hist)
        for i in range(1, n):
            (ax, ay, _), (bx, by, gm) = self.hist[i - 1], self.hist[i]
            f = i / n
            cv2.line(lay, P(ax - x0, ay - y0), P(bx - x0, by - y0), col(g_color(gm), 0.85 * f ** 1.5),
                     max(1, int(round((2 + 6 * f) * s))), cv2.LINE_AA, SHIFT)
        over(roi, lay)
        lay = np.zeros_like(roi)
        c = g_color(mag)
        cv2.circle(lay, P(cx + dx - x0, cy - dy - y0), int(11 * s * SUB), col((0, 0, 0)), -1, cv2.LINE_AA, SHIFT)
        cv2.circle(lay, P(cx + dx - x0, cy - dy - y0), int(9 * s * SUB), col(c), -1, cv2.LINE_AA, SHIFT)
        over(roi, lay)
        blit_text(img, f'{min(mag, 9.99):4.2f}g', self.gfs, x0 + self.gread[0], y0 + self.gread[1],
                  anchor='r', mono=True)

        # ---------- lean needle
        px, py = self.lp; RL = self.RL
        x0, y0, x1, y1 = self.lbox
        roi = img[y0:y1, x0:x1]
        lay = np.zeros_like(roi)
        ln = None if nan(v['lean']) else float(np.clip(v['lean'], -90, 90))
        if ln is not None:
            self.lean_lo = ln if self.lean_lo is None else min(self.lean_lo, ln)
            self.lean_hi = ln if self.lean_hi is None else max(self.lean_hi, ln)
        if self.lean_lo is not None and self.lean_hi - self.lean_lo > 0.2:
            # semitransparent sector spanning the lean range seen so far (inside the colour band)
            sec = np.zeros_like(roi)
            rs = RL - 13 * s
            cv2.ellipse(sec, P(px - x0, py - y0), P(rs, rs), 0, 270 - self.lean_hi, 270 - self.lean_lo,
                        col((40, 40, 40)), -1, cv2.LINE_AA, SHIFT)
            over(roi, sec, 0.75)
            # light edges at the two extremes: the dark fill alone vanishes over dark footage
            edge = np.zeros_like(roi)
            for d in (self.lean_lo, self.lean_hi):
                a = np.radians(d)
                cv2.line(edge, P(px - x0, py - y0), P(px - x0 - rs * np.sin(a), py - y0 - rs * np.cos(a)),
                         col((200, 200, 200)), max(1, int(round(1.5 * s))), cv2.LINE_AA, SHIFT)
            over(roi, edge, 0.8)
        if ln is not None:
            a = np.radians(ln)
            ux, uy = -np.sin(a), -np.cos(a)       # needle direction (screen)
            # baton: constant width, round ends, dark outline so it reads on any background
            tip = P(px + ux * (RL - 10 * s) - x0, py + uy * (RL - 10 * s) - y0)
            piv = P(px - x0, py - y0)
            cv2.line(lay, piv, tip, col((0, 0, 0), 0.8), max(2, int(round(14 * s))), cv2.LINE_AA, SHIFT)
            cv2.line(lay, piv, tip, col(lean_color(ln)), max(1, int(round(9 * s))), cv2.LINE_AA, SHIFT)
        cv2.circle(lay, P(px - x0, py - y0), int(11 * s * SUB), col((235, 235, 235)), -1, cv2.LINE_AA, SHIFT)
        over(roi, lay)
        lv = int(round(-ln)) if ln is not None else None      # negative = left lean
        txt = '  --' if lv is None else f'{lv:3d}°'
        blit_text(img, txt, self.lfs, x0 + 24 * s, self.lread, anchor='l', mono=True)
        # speed under the baseline, right half
        sp = v['speed']
        txt = (' --' if nan(sp) else f'{min(sp * 2.23694, 999):3.0f}') + ' mph'
        blit_text(img, txt, self.lfs, x1 - 24 * s, self.lread, anchor='r', mono=True)
        return img


_UNPM = np.zeros((256, 256), np.uint8)       # [alpha, premultiplied value] -> straight value
for _a in range(1, 256):
    _UNPM[_a] = np.clip(np.arange(256) * 255.0 / _a + 0.5, 0, 255).astype(np.uint8)


def unpremultiply(img):
    out = img.copy()
    a = img[..., 3]
    for i in range(3):
        out[..., i] = _UNPM[a, img[..., i]]
    return out


def ffmpeg_overlay_graph(ov, eof='pass', vf=None):
    """Overlay the gauge band on input 0; `vf` (e.g. a LUT) grades the footage first, not the gauges."""
    gx, gy = ov.gpos; lx, ly = ov.lpos
    base = '[0:v]'
    pre = ''
    if vf:
        pre, base = f'[0:v]{vf}[base];', '[base]'
    return (f'{pre}[1:v]split[ga][la];[ga]crop={ov.gw}:{ov.ch}:0:0[g];[la]crop={ov.lw}:{ov.ch}:{ov.gw}:0[l];'
            f'{base}[g]overlay={gx}:{gy}:eof_action={eof}[t];[t][l]overlay={lx}:{ly}:eof_action={eof}[v]')


# ----------------------------------------------------------------- plumbing
def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', path],
                         capture_output=True, check=True).stdout
    j = json.loads(out)
    v = next(s for s in j['streams'] if s['codec_type'] == 'video')
    # GoPro Player exports can carry a wrong video-stream duration (seen: 0.5 s short), which also
    # skews avg_frame_rate. Trust the nominal rate and the frame count; derive duration from them.
    fps_str = v.get('r_frame_rate') or v['avg_frame_rate']
    num, den = map(int, fps_str.split('/'))
    if not num or not den or not 1 <= num / den <= 240:
        fps_str = v['avg_frame_rate']
        num, den = map(int, fps_str.split('/'))
    fps = num / den
    dur = float(v.get('duration') or j['format']['duration'])
    n = int(v['nb_frames']) if v.get('nb_frames', '0') not in ('0', None) else int(round(dur * fps))
    dur = max(dur, n / fps)
    rot = 0
    for sd in v.get('side_data_list', []):
        rot = int(sd.get('rotation', 0))
    W, H = int(v['width']), int(v['height'])
    if abs(rot) in (90, 270):
        W, H = H, W
    has_gpmf = any(s.get('codec_tag_string') == 'gpmd' for s in j['streams'])
    return dict(W=W, H=H, fps=fps, fps_str=fps_str, n=n, dur=dur, gpmf=has_gpmf)


def parse_time(s):
    """ffmpeg-style duration: [-][[hh:]mm:]ss[.frac], e.g. 14:14, 1:02:03.5, 854.2"""
    neg = s.startswith('-')
    parts = s.lstrip('-').split(':')
    if not 1 <= len(parts) <= 3:
        raise argparse.ArgumentTypeError(f'bad time {s!r}; use [[hh:]mm:]ss[.frac]')
    try:
        v = 0.0
        for x in parts:
            v = v * 60 + float(x)
    except ValueError:
        raise argparse.ArgumentTypeError(f'bad time {s!r}; use [[hh:]mm:]ss[.frac]')
    return -v if neg else v


def hms(t):
    m, sec = divmod(abs(t), 60)
    return f'{"-" if t < 0 else ""}{int(m)}:{sec:06.3f}'


def recording_stem(video):
    """GS010219_1796595645716.mp4 (GoPro Player export name) -> .../GS010219"""
    stem = os.path.splitext(video)[0]
    d, b = os.path.split(stem)
    b = re.sub(r'_\d{6,}$', '', b)
    return os.path.join(d, b)


def find_telemetry(video, info, explicit):
    """Original recording first (its timestamps are right); the export's own GPMF track last,
    because GoPro Player mis-times it in trimmed exports (see embedded_start)."""
    if explicit:
        return explicit
    stems = dict.fromkeys([os.path.splitext(video)[0], recording_stem(video)])
    for stem in stems:
        for ext in ('.360', '.LRV', '.MP4', '.mp4'):
            cand = stem + ext
            if os.path.abspath(cand) != os.path.abspath(video) and os.path.exists(cand):
                return cand
    if info['gpmf']:
        return video
    raise SystemExit(f'{video}: no GPMF telemetry in it and no {os.path.basename(recording_stem(video))}'
                     f'.360/.LRV next to it; use --telemetry')


def tele_end(tele):
    return max(float(v[-1, 0]) for k, v in tele.items() if hasattr(v, 'shape') and v.ndim == 2 and len(v))


def locate_segment(seg, full):
    """Recording time where the export's embedded telemetry starts, by exact gyro sample match."""
    a, b = full.get('GYRO'), seg.get('GYRO')
    if a is None or b is None or len(b) < 200:
        return None
    hits = np.where((a[:, 1:] == b[100, 1:]).all(1))[0]
    for h in hits:
        j = h - 100
        if j >= 0 and j + len(b) <= len(a) and np.array_equal(a[j:j + len(b), 1:], b[:, 1:]):
            return float(a[j, 0] - b[0, 0])
    return None


def embedded_start(ss):
    """GoPro Player bug: a clip trimmed at recording time ss gets the telemetry of GPMF payload
    N = floor(ss) relabelled as t=0, but payloads are 1.001 s long, so it really starts at N*1.001 s
    (854 s in -> 0.854 s late). Returns the recording time of the embedded track's t=0."""
    return np.floor(ss) * 1.001


def process(video, args, extra):
    info = probe(video)
    tele_path = find_telemetry(video, info, args.telemetry)
    print(f'[{os.path.basename(video)}] {info["W"]}x{info["H"]} @ {info["fps"]:.3f} fps, {hms(info["dur"])}; '
          f'telemetry: {tele_path}')
    tele = read_gpmf(tele_path)
    fps, vdur = info['fps'], info['dur']
    embedded = os.path.abspath(tele_path) == os.path.abspath(video)

    # All user times (-ss/-to/-t/--frame) are positions in the original recording.
    # clip0 = recording time of the video's first frame; toff = telemetry time minus recording time.
    toff = 0.0
    if not embedded:   # telemetry is the whole recording: compare lengths
        full_length = vdur >= tele_end(tele) - 2.0
    elif args.ss is None:   # export's own track, no -ss: can only assume it starts at its own t=0
        full_length = True
    else:   # export's own track + -ss: a trimmed clip, unless -to/-t pick a section clearly inside it
        want = args.to - args.ss if args.to is not None else args.t
        full_length = want is not None and vdur - want > 2.0
    if full_length:
        clip0 = 0.0
        rec0 = args.ss or 0.0
        rec1 = args.to if args.to is not None else (rec0 + args.t if args.t is not None else vdur)
        if embedded and args.ss is None:
            print('note: using telemetry embedded in the video. If this is a TRIMMED export, give -ss '
                  '(clip start in the recording), or keep the .LRV/.360 next to it.')
    else:   # trimmed export: the video starts at -ss in the recording
        if args.ss is None:
            ss = None
            if info['gpmf'] and not embedded:   # find where the export's own telemetry sits in the recording
                seg = locate_segment(read_gpmf(video), tele)
                if seg is not None:
                    n = round(seg / 1.001)
                    ss = float(n)
                    print(f'clip start: export telemetry is payload {n} of the recording -> clip starts at '
                          f'~{hms(ss)} (within 1 s; give -ss for exact)')
            if ss is None:
                raise SystemExit(f'{video} is {hms(vdur)} long but the telemetry covers {hms(tele_end(tele))}: '
                                 f'a trimmed clip. Give its start in the recording with -ss mm:ss')
        else:
            ss = args.ss
        clip0 = ss
        if embedded:
            toff = -embedded_start(ss)
            print(f'note: only the export\'s own telemetry is available; correcting GoPro Player\'s offset '
                  f'by {embedded_start(ss) - np.floor(ss):+.3f} s. Keep the .LRV next to it for an exact match.')
        if args.to is not None and abs(ss + vdur - args.to) > 1.5:
            print(f'WARNING: -ss {hms(ss)} + video length {hms(vdur)} ends at {hms(ss + vdur)}, '
                  f'not -to {hms(args.to)}; check -ss')
        rec0, rec1 = ss, ss + vdur
        if args.t is not None:
            rec1 = min(rec1, rec0 + args.t)

    rec1 = min(rec1, clip0 + vdur)
    if rec0 < clip0 or rec0 >= rec1:
        raise SystemExit(f'nothing to render: section {hms(rec0)}-{hms(rec1)}, '
                         f'video covers {hms(clip0)}-{hms(clip0 + vdur)} of the recording')
    print(f'recording {hms(rec0)} - {hms(rec1)}' + (f' (video starts at {hms(clip0)})' if clip0 else ''))

    vf = None
    for i, a in enumerate(extra):
        if a in ('-vf', '-filter:v', '-filter:v:0') and i + 1 < len(extra):
            vf = extra[i + 1]
    extra = [a for i, a in enumerate(extra)
             if not (a in ('-vf', '-filter:v', '-filter:v:0') or
                     (i and extra[i - 1] in ('-vf', '-filter:v', '-filter:v:0')))]

    motion = Motion(tele, smooth_hz=args.smooth)
    if args.frame is not None:
        rec0, nframes = args.frame, 1
    else:
        nframes = int(round((rec1 - rec0) * fps))
    vstart = rec0 - clip0                    # seek position inside the video file
    times = rec0 + toff + np.arange(nframes) / fps
    vals = motion.at(times)
    ov = Overlay(info['W'], info['H'], fps, gmax=args.gmax, felt=args.felt, scale=args.scale,
                 trail_s=args.trail, opacity=args.backdrop)
    size = f'{ov.cw}x{ov.ch}'

    if args.frame is not None:   # single still for checking the look
        # lean range observed from the section start (-ss, else the video start) up to this frame
        t_from = (args.ss if args.ss is not None else clip0) + toff
        if times[0] > t_from:
            lr = motion.at(np.arange(t_from, times[0], 1 / fps))['lean']
            lr = lr[np.isfinite(lr)]
            if len(lr):
                ov.lean_lo, ov.lean_hi = float(np.clip(lr.min(), -90, 90)), float(np.clip(lr.max(), -90, 90))
        # replay a bit of history so the trail shows
        for tt in np.arange(times[0] - args.trail, times[0], 1 / fps):
            ov.render({k: x[0] for k, x in motion.at(np.array([tt])).items()})
        band = unpremultiply(ov.render({k: x[0] for k, x in vals.items()}))
        out = args.output or recording_stem(video) + f'_gauges_{hms(args.frame).replace(":", "m")}.png'
        cmd = ['ffmpeg', '-v', 'error', '-y', '-ss', f'{vstart:.3f}', '-i', video,
               '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', size, '-i', '-',
               '-filter_complex', ffmpeg_overlay_graph(ov, 'repeat', vf), '-map', '[v]', '-frames:v', '1', out]
        subprocess.run(cmd, input=band.tobytes(), check=True)
        print('wrote', out)
        return

    out = args.output or os.path.splitext(video)[0] + '_gauges.mp4'
    vcodec = ['-c:v', args.codec, '-preset', args.preset, '-crf', str(args.crf), '-pix_fmt', 'yuv420p']
    if args.codec == 'libx265':
        vcodec += ['-tag:v', 'hvc1']
    acodec = ['-c:a', 'copy']
    if any(a in ('-af', '-filter:a', '-filter:a:0') for a in extra):
        acodec = ['-c:a', 'aac', '-b:a', '256k']     # filtering needs re-encode; a later -c:a in extra wins
    cmd = ['ffmpeg', '-v', 'error', '-stats', '-y']
    if vstart > 0:
        cmd += ['-ss', f'{vstart:.3f}']
    cmd += ['-i', video, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', size, '-framerate', info['fps_str'],
            '-i', '-', '-filter_complex', ffmpeg_overlay_graph(ov, vf=vf),
            '-map', '[v]', '-map', '0:a:0?', *acodec, *vcodec, '-t', f'{nframes / fps:.3f}',
            '-movflags', '+faststart', *extra, out]
    print(' '.join(shlex.quote(c) for c in cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for i in range(nframes):
            band = ov.render({k: x[i] for k, x in vals.items()})
            proc.stdin.write(unpremultiply(band).tobytes())
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    rc = proc.wait()
    if rc:
        raise SystemExit(f'ffmpeg failed ({rc})')
    print(f'wrote {out} in {time.time() - t0:.0f}s')


def split_passthrough(argv):
    """Everything after `-o OUT` (or after a bare `--`) goes to ffmpeg as output options."""
    for i, a in enumerate(argv):
        if a == '--':
            return argv[:i], argv[i + 1:]
        if a in ('-o', '--output') and i + 1 < len(argv):
            return argv[:i + 2], argv[i + 2:]
        if a.startswith('--output='):
            return argv[:i + 1], argv[i + 1:]
    return argv, []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+', help='exported flat video(s)')
    ap.add_argument('--telemetry', help='GoPro file with GPMF telemetry (.360/.LRV/.MP4); default: the '
                                        'recording next to the video (GS010219_123.mp4 -> GS010219.LRV/.360)')
    ap.add_argument('-o', '--output', help='output file (single video only). Anything after it is passed to '
                                           'ffmpeg as output options; -vf (e.g. a LUT) grades the footage only')
    ap.add_argument('-ss', type=parse_time, metavar='TIME',
                    help='start, as a position in the ORIGINAL recording ([[hh:]mm:]ss[.frac], e.g. 14:14). '
                         'Full-length export: render from here. Trimmed export: where the clip starts')
    ap.add_argument('-to', type=parse_time, metavar='TIME', help='end, as a position in the recording')
    ap.add_argument('-t', type=parse_time, metavar='DUR', help='render only this long')
    ap.add_argument('--frame', type=parse_time, metavar='TIME',
                    help='write a single PNG still at this recording time, to check the look')
    ap.add_argument('--gmax', type=float, default=1.0, help='g value of the outer ring (default 1.0)')
    ap.add_argument('--felt', action='store_true',
                    help='dot moves the way the rider is pushed (braking=up, left turn=right) '
                         'instead of the acceleration direction')
    ap.add_argument('--scale', type=float, default=1.0, help='gauge size multiplier')
    ap.add_argument('--trail', type=float, default=1.0, help='G-dot trail length (s)')
    ap.add_argument('--smooth', type=float, default=2.0, help='G low-pass cutoff (Hz)')
    ap.add_argument('--backdrop', type=float, default=0.5, help='gauge background opacity 0-1')
    ap.add_argument('--codec', default='libx264', choices=['libx264', 'libx265'])
    ap.add_argument('--crf', type=int, default=18)
    ap.add_argument('--preset', default='medium')
    own, extra = split_passthrough(sys.argv[1:])
    args = ap.parse_args(own)
    if len(args.videos) > 1 and (args.output or args.ss is not None or args.to is not None or args.frame is not None):
        ap.error('-o, -ss, -to and --frame work with a single video only')
    if args.to is not None and args.t is not None:
        ap.error('give -to or -t, not both')
    for v in args.videos:
        process(v, args, extra)


if __name__ == '__main__':
    main()
