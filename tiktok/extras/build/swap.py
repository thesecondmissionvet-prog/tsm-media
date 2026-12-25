#!/usr/bin/env python3
"""Turns a finished December main Reel into its TikTok version: the old app card becomes the current app (same place, same
timing), the small label under the captions comes off (D215), and the "Comment VRE" ending becomes the bio link end card.
His voice, his captions and the rest of the picture stay as posted. HDR in, HDR out.

  swap.py look <day> <frame> ...     stills to look at
  swap.py render <day> <out.mp4>
"""
import json, os, pickle, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw
ROOT = os.environ.get('TSM_OPS', '/tmp/tt/main'); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT + '/content/2026-W50/premium-reels/build', HERE]
import premium as PR
import fill
from cfg import V, CAPS, LABELS
W, H, FPS, CARD = 1080, 1920, 30, 66
FR = os.environ.get('APP_FRAMES', '/tmp/tt/newframes')
SRC = '/tmp/tt/reels/2026-12-%s.mp4'
cv2.setNumThreads(2)
# capture: folder, frame of the typed answer, tap frames, note frames; crops (x0, y0, x1, y1) in capture pixels
APP = {'review': dict(d='SmartReview', typed=163, tap=(164, 175), note=176, spot=(177, 183),
                      A=(0, 525, 1290, 1856), T=(0, 525, 1290, 2200), N=(20, 330, 1270, 1625), topA=356),
       'practice': dict(d='Practice', typed=45, tap=(46, 57), note=58, spot=(59, 65),
                        A=(0, 640, 1290, 1845), T=(0, 640, 1290, 2200), N=(52, 384, 1232, 1690), topA=400)}
TOP, BOT, LEAD = 252, 1321, 22
REST = {'review': 4, 'practice': 9}   # the old card sat this much higher before the tap
_cap, _card = {}, {}


def cap(s, i):
    k = (s, i)
    if k not in _cap:
        steps = json.load(open(f"{FR}/{APP[s]['d']}/seq.json"))['steps']
        _cap[k] = Image.open(f"{FR}/{APP[s]['d']}/{steps[min(i, len(steps) - 1)]['file']}").convert('RGB')
    return _cap[k]


def card(s, i, crop, w, fill=None, lead=0):
    """The app screen as a rounded card w wide; fill = a height to reach by repeating the page color above and below."""
    k = (s, i, crop, w, fill, lead)
    if k in _card: return _card[k]
    im = cap(s, i).crop(tuple(int(round(v)) for v in crop))
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    if lead: fill = im.height + lead
    if fill and fill > im.height:
        A = np.asarray(im); need = fill - im.height; t = lead or max(14, need // 3)
        A = np.concatenate([np.repeat(np.median(A[1:4], 0, keepdims=True).astype(np.uint8), t, 0), A,
                            np.repeat(np.median(A[-4:-1], 0, keepdims=True).astype(np.uint8), need - t, 0)], 0)
        im = Image.fromarray(A)
    im = im.convert('RGBA'); w, hh = im.size
    m = Image.new('L', (w * 2, hh * 2), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 2 - 1, hh * 2 - 1), 44, fill=255)
    a = m.resize((w, hh), Image.LANCZOS)
    o = Image.new('RGBA', im.size, (0, 0, 0, 0)); ImageDraw.Draw(o).rounded_rectangle((1, 1, w - 2, hh - 2), 22, outline=(15, 27, 45, 150), width=3)
    im = Image.alpha_composite(im, o); im.putalpha(a)
    _card[k] = im
    if len(_card) > 60: _card.pop(next(iter(_card)))
    return im


def blank(im):
    """The same card with nothing on it yet, so nothing old shows beside the smaller one during the change."""
    k = ('blank', id(im))
    if k not in _card: o = Image.new('RGBA', im.size, im.getpixel((im.width // 2, 12))); o.putalpha(im.getchannel('A')); _card[k] = o
    return _card[k]


def layers(pop, n):
    s, a, k, b = pop; g = APP[s]; ease = lambda p: p * p * (3 - 2 * p)
    wT = min(860, round((BOT - TOP - LEAD) * 1290 / (g['T'][3] - g['T'][1])))
    hT = round((g['T'][3] - g['T'][1]) * wT / 1290) + LEAD; topT = BOT - hT
    if n < k:
        i = g['typed'] if n < k - 19 else min(g['tap'][1], g['tap'][0] + round((n - (k - 19)) * 0.64))
        e = ease(min(1, max(0, (n - (k - 31)) / 5)))
        crop = tuple(p + (q - p) * e for p, q in zip(g['A'], g['T']))
        w = round(860 + (wT - 860) * ease(min(1, max(0, (n - (k - 25)) / 6)))); top = round(g['topA'] + (topT - g['topA']) * e)
        hA = round((g['A'][3] - g['A'][1]) * 860 / 1290) + LEAD; hh = round(hA + (hT - hA) * e)   # taller first, narrower after: the old card did it later
        pad = 7 if k - 31 < n < k - 18 else 0 if n <= k - 31 else REST[s]; crop = (0, g['A'][1], 1290, g['A'][1] + (hh - LEAD + pad) * 1290 / w)   # a hair bigger than the old card while it moves
        return [(card(s, i, crop, w, lead=LEAD + pad), ((W - w) // 2, top - pad))]
    d = n - k
    i = g['note'] if d < 12 else min(g['spot'][1], g['spot'][0] + d - 12)
    new = card(s, i, g['N'], 860, BOT - TOP)
    out = [(new, ((W - 860) // 2, TOP))]
    if d < 4:
        c = new.copy(); c.putalpha(c.getchannel('A').point(lambda v: int(v * (d + 1) / 5)))
        out = [(blank(new), out[0][1]), (card(s, g['tap'][1], g['T'][:3] + (g['T'][3] + REST[s] * 1290 / wT,), wT, lead=LEAD + REST[s]), ((W - wT) // 2, topT - REST[s])), (c, out[0][1])]
    return out


def two_line(text):
    """The same caption the renderer drew, to go back over the new card where its top line touches it."""
    words = text.split()
    for sz in (84, 78, 72):
        f = PR.font(PR.CAPFONT, sz); L = PR.balance(words, f, 840)
        if L: break
    lh = round(sz * 1.12)
    im, bb = PR.outlined(L, f, round(PR.CAP_CY - 18 - len(L) * lh / 2), lh, 8)
    return im.crop(bb), bb[:2]


def label_mask(day, ref):
    """Pixels of the small label, from one frame that shows it: thin bright strokes in the label's rows."""
    g = np.load(f'{HERE}/s{day}.npy', mmap_mode='r')[ref, 226:282].copy()
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    return th


def labels(day):
    """[(first frame, last frame + 1, mask)] of the small labels to take off."""
    S = np.load(f'{HERE}/s{day}.npy', mmap_mode='r'); out = []
    for ref in LABELS[day]:
        ths = label_mask(day, ref); cols = np.abs(np.arange(860) - 430) < 330
        m = (ths > 60) & cols[None, :]
        def on(n):
            t = cv2.morphologyEx(np.asarray(S[n, 226:282]), cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
            return t[m].mean() > 0.55 * ths[m].mean()
        a = ref
        while a > 0 and on(a - 1): a -= 1
        b = ref + 1
        while b < len(S) and on(b): b += 1
        if any(x[0] == a for x in out): continue
        out.append((a, b, cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))))
    return out


class Patch:
    def __init__(s, day):
        s.day = day; s.v = V[day]; s.lab = [(a, b, fill.mask_strip(m)) for a, b, m in labels(day)]; s.clean(day); s.caps = [(a, b) + two_line(t) for a, b, t in CAPS.get(day, [])]; s.hlg = {}

    def clean(s, day):
        """The clean frames that fill in where the small label was (fill.py picked and lined them up)."""
        s.plans = pickle.load(open(f'{HERE}/fill{day}.pkl', 'rb')); s.refs = {}
        need = sorted({c for p in s.plans.values() for c, _, _ in p}, key=lambda c: (c < 0, c)); vin = IN if PR.is_hdr(SRC % day) else IN.replace('bt2020', 'bt709')
        for c in need:
            b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, abs(c) - .4) / FPS:.4f}', '-i', SRC % day, '-frames:v', '1', '-vf', vin, '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
            s.refs[c] = np.frombuffer(b, np.uint16).reshape(H, W, 3)[fill.Y0:fill.Y0 + fill.SH, fill.X0:fill.X0 + fill.SW].copy()
            if c >= 0: fill.no_tails(s.refs[c])
            if c < 0: fill.patch(s.refs[c], -c, next(m for a, b_, m in s.lab if a <= -c < b_), s.plans, s.refs)   # a neighbor, its own label off first

    def lay(s, F, im, xy):
        k = id(im)
        if k not in s.hlg:
            C = PR.to_hlg(im); s.hlg[k] = (im, C[..., :3] * C[..., 3:] * 65535, 1 - C[..., 3:])
            if len(s.hlg) > 40: s.hlg.pop(next(iter(s.hlg)))
        _, rgb, inv = s.hlg[k]; x, y = xy; h, w = inv.shape[:2]
        F[y:y + h, x:x + w] = np.clip(rgb + F[y:y + h, x:x + w] * inv + .5, 0, 65535).astype(np.uint16)

    def __call__(s, F, n):
        for a, b, m in s.lab:
            if a <= n < b:
                fill.patch(F[fill.Y0:fill.Y0 + fill.SH, fill.X0:fill.X0 + fill.SW], n, m, s.plans, s.refs)
                fill.stem(F[fill.Y0:fill.Y0 + fill.SH, fill.X0:fill.X0 + fill.SW], n, m, s.day)
        pop = next((p for p in s.v['pops'] if p[1] <= n < p[3]), None)
        if pop:
            for im, xy in layers(pop, n): s.lay(F, im, xy)
            for a, b, im, xy in s.caps:
                if a <= n < b: s.lay(F, im, xy)
        return F


IN = 'scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le'


def sdr():
    PR.to_hlg = lambda im: np.asarray(im.convert('RGBA')).astype(np.float32) / 255


def look(day, ns):
    hdr = PR.is_hdr(SRC % day)
    if not hdr: sdr()
    P = Patch(day); print(day, 'labels', [(a, b) for a, b, _ in P.lab])
    out = []
    for n in ns:
        b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, n - .4) / FPS:.4f}', '-i', SRC % day, '-frames:v', '1', '-vf', IN if hdr else IN.replace('bt2020', 'bt709'), '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
        F = np.frombuffer(b, np.uint16).reshape(H, W, 3).copy(); P(F, n)
        g = np.clip(F / 65535 / 0.78, 0, 1) ** 1.15 if hdr else F / 65535
        out.append(Image.fromarray((g * 255).astype(np.uint8)))
    return out


def render(day, dest):
    v = V[day]; P = Patch(day); src = SRC % day; hdr = PR.is_hdr(src); assert hdr or day in ('18', '20')
    total = (v['P'] + CARD) / FPS; q = v['Q'] / FPS
    mats = 'bt2020' if hdr else 'bt709'
    vin = IN if hdr else IN.replace('bt2020', 'bt709')
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-map', '0:v', '-frames:v', str(v['P']), '-vf', vin, '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    px = 'yuv420p10le' if hdr else 'yuv420p'
    if hdr:
        enc = ['-c:v', 'libx265', '-preset', 'medium', '-crf', '17', '-tag:v', 'hvc1', '-x265-params',
               'open-gop=0:keyint=60:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:log-level=error',
               '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc']
    else:
        enc = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-profile:v', 'high', '-g', '60', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709']
    out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', src,
        '-filter_complex', f'[0:v]scale=in_range=pc:out_range=tv:out_color_matrix={mats}:flags=accurate_rnd+full_chroma_int,format={px},setsar=1[v];'
        f'[1:a]atrim=end={q:.5f},afade=t=out:st={q - 0.03:.5f}:d=0.03,apad,atrim=end={total:.5f}[a]', '-map', '[v]', '-map', '[a]', *enc, '-color_range', 'tv',
        '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', dest], stdin=subprocess.PIPE)
    size = W * H * 6
    if not hdr: sdr()
    for n in range(v['P']):
        b = dec.stdout.read(size); assert len(b) == size, n
        out.stdin.write(P(np.frombuffer(b, np.uint16).reshape(H, W, 3).copy(), n).tobytes())
    e = Image.open(ROOT + '/tools/tiktok/end-card.png').convert('RGBA').resize((W, H), Image.LANCZOS)
    e = (np.clip(PR.to_hlg(e)[..., :3], 0, 1) * 65535 + .5).astype(np.uint16).tobytes()
    for _ in range(CARD): out.stdin.write(e)
    out.stdin.close(); assert out.wait() == 0; dec.wait()
    print(day, dest, f'{total:.2f} s', 'hdr' if hdr else 'sdr', round(os.path.getsize(dest) / 1e6, 1), 'MB')


if __name__ == '__main__':
    if sys.argv[1] == 'render': render(sys.argv[2], sys.argv[3])
    else:
        ims = look(sys.argv[2], [int(x) for x in sys.argv[3:]])
        S = Image.new('RGB', (540 * len(ims), 960))
        for i, im in enumerate(ims): S.paste(im.resize((540, 960), Image.LANCZOS), (540 * i, 0))
        S.save(f'{HERE}/look_{sys.argv[2]}.jpg', quality=88)
        Image.fromarray(np.concatenate([np.asarray(i.crop((90, 1440, 990, 1660))) for i in ims[:6]], 0)).save(f'{HERE}/lab_{sys.argv[2]}.jpg', quality=92)
