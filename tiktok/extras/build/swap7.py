#!/usr/bin/env python3
"""The December 7 Reel ("Have a VA rating? Can VR&E still say no?") for TikTok. Its old practice screen came during the
"Comment VRE" ask, so that part goes: the new Smart Practice plays from "Don't go into your evaluation blind.", the follow up
opens on the Reel's own navy, "It's free to start." closes it, then the bio link end card.   swap7.py look | render <out.mp4>"""
import subprocess, sys, numpy as np
from PIL import Image
import swap
from swap import W, H, FPS, CARD, SRC, IN, PR, ROOT
S = SRC % '07'; A, K, B = 412, 478, 568; C0, C1 = 497, 545; A1, B0, B1 = 16.34, 20.26, 21.42   # frames; seconds in the Reel
POP = ('practice', A, K, B)


def frame(n):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, n - .4) / FPS:.4f}', '-i', S, '-frames:v', '1', '-vf', IN, '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint16).reshape(H, W, 3).copy()


class P7(swap.Patch):
    def __init__(s):
        s.hlg = {}; c = frame(618); s.navy = np.empty_like(c); s.navy[:] = np.median(c[1640:1800].reshape(-1, 3), 0).astype(np.uint16); s.said = s.navy.copy(); s.said[1322:1580] = c[1322:1580]

    def __call__(s, F, n):
        if n >= K: F = (s.said if C0 <= n < C1 else s.navy).copy()
        if n >= A:
            for im, xy in swap.layers(POP, n): s.lay(F, im, xy)
        return F


def main(dest):
    p = P7(); size = W * H * 6; total = (B + CARD) / FPS
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', S, '-map', '0:v', '-frames:v', str(K), '-vf', IN, '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', S, '-filter_complex',
        f'[0:v]scale=in_range=pc:out_range=tv:out_color_matrix=bt2020:flags=accurate_rnd+full_chroma_int,format=yuv420p10le,setsar=1[v];[1:a]asplit[x][y];'
        f'[x]atrim=end={A1}[p];[y]atrim={B0}:{B1},asetpts=PTS-STARTPTS,afade=t=out:st={B1 - B0 - .04}:d=0.04[q];[p][q]acrossfade=d=0.02:c1=tri:c2=tri,apad,atrim=end={total:.5f}[a]',
        '-map', '[v]', '-map', '[a]', '-c:v', 'libx265', '-preset', 'medium', '-crf', '17', '-tag:v', 'hvc1', '-x265-params',
        'open-gop=0:keyint=60:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:log-level=error', '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67',
        '-colorspace', 'bt2020nc', '-color_range', 'tv', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', dest], stdin=subprocess.PIPE)
    for n in range(B):
        F = np.frombuffer(dec.stdout.read(size), np.uint16).reshape(H, W, 3).copy() if n < K else None
        out.stdin.write(p(F, n).tobytes())
    e = Image.open(ROOT + '/tools/tiktok/end-card.png').convert('RGBA').resize((W, H), Image.LANCZOS); e = (np.clip(PR.to_hlg(e)[..., :3], 0, 1) * 65535 + .5).astype(np.uint16).tobytes()
    for _ in range(CARD): out.stdin.write(e)
    out.stdin.close(); assert out.wait() == 0; dec.wait(); print(dest, f'{total:.2f} s')


if __name__ == '__main__':
    if sys.argv[1] == 'render': main(sys.argv[2])
    else:
        p = P7(); ns = [400, 411, 415, 440, 455, 470, 477, 480, 500, 540, 567]; T = Image.new('RGB', (360 * len(ns), 640))
        for i, n in enumerate(ns):
            F = p(frame(n), n); T.paste(Image.fromarray((np.clip(F / 65535 / .78, 0, 1) ** 1.15 * 255).astype(np.uint8)).resize((360, 640), Image.LANCZOS), (360 * i, 0))
        T.resize((1980, 320), Image.LANCZOS).save('look_07.jpg', quality=90); T.save('look_07b.jpg', quality=88)
