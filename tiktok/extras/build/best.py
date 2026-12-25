"""One look at every frame under a small label: several clean frames, two ways to line them up, keep the one that fits best.
Never fills from the rows where the big caption's tails show (the top of the strip)."""
import sys, pickle, numpy as np, cv2
import fill, swap, smooth
from fill import near, small, score, align, XX, YY, SW, SH, HERE
TOPR = 12


class Clean:
    """The strips with the big caption's tails taken off their top rows."""
    def __init__(s, U): s.U, s.d = U, {}
    def __getitem__(s, i):
        i = int(i)
        if i not in s.d: s.d[i] = np.asarray(s.U[i]).copy(); fill.no_tails(s.d[i])
        if len(s.d) > 60: s.d.pop(next(iter(s.d)))
        return s.d[i]


def edge(f, ref, M, a):
    """Once more, led by edges: they know where things moved, flat skin and shirt don't."""
    m = cv2.resize(a.astype(np.float32), (SW, SH)); ax, ay = m[..., 0].copy(), m[..., 1].copy(); f = np.asarray(f); ref = np.asarray(ref)
    v = (1 - cv2.dilate(M, np.ones((5, 5), np.uint8))).astype(np.float32); v[:TOPR] = 0
    gb = cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.float32); tw = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)) / 8
    tw = v * (np.minimum(tw, 12) ** 1.5 / 12 + .01)
    for s in (9, 6):
        W = cv2.remap(ref, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = near(f.astype(np.float32) - W, v, tau=14); g = np.where(v > 0, f, np.clip(W + o, 0, 255)).astype(np.uint8)
        fl = fill.DIS.calc(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.GaussianBlur(W, (0, 0), 1.5), None)
        fl = np.dstack([near(fl[..., c], tw, s) for c in (0, 1)]); ax += fl[..., 0]; ay += fl[..., 1]
    return np.dstack([ax, ay])[::2, ::2].astype(np.float16)


def run(day, part=0, parts=1):
    allf = [n for a, b, _ in fill.spans(day) for n in range(a, b)]; mine = set(np.array_split(np.array(allf), parts)[part].tolist())
    U = np.load(f'{HERE}/u{day}.npy', mmap_mode='r'); pl = pickle.load(open(f'{HERE}/fill{day}.pkl', 'rb')); dirty = np.zeros(len(U), bool)
    for a, b, _ in swap.labels(day): dirty[max(0, a - 1):b + 1] = True
    clean = np.array([i for i in range(2, swap.V[day]['P']) if not dirty[i]]); C, _ = small(np.asarray(U[clean]), np.zeros((SH, SW), np.uint8)); r = 6; out = {}; K = Clean(U)
    for a, b, M in fill.spans(day):
        a, b = max(a, min(mine)), min(b, max(mine) + 1)
        if a >= b: continue
        v = 1 - cv2.dilate(M, np.ones((5, 5), np.uint8)); ring = (cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0) & (v > 0); Mt = M.copy(); Mt[:TOPR] = 1; prev = None; log = []

        def sc(n, c, mp):
            up = cv2.resize(mp[..., 1].astype(np.float32), (SW, SH))[M > 0]; return score(K, n, c, mp, M, v, ring) + 3 * float((up < -6).mean())
        old = {n: max(sc(n, c, mp) if c >= 0 else 9. for c, _, mp in pl[n]) for n in range(a, b)}
        A, va = small(np.asarray(U[a:b]), Mt); w = va[r:-r, r:-r]; A = A[:, r:-r, r:-r][:, w]; Q = np.full((b - a, len(clean)), 1e9, np.float32); SH2 = np.zeros((b - a, len(clean), 2)); a2 = (A ** 2).sum(1)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                Cc = C[:, r + dy:C.shape[1] - r + dy, r + dx:C.shape[2] - r + dx][:, w]; e = a2[:, None] + (Cc ** 2).sum(1)[None] - 2 * A @ Cc.T; k = e < Q; Q[k] = e[k]; SH2[k] = (dx, dy)
        for n in range(a, b):
            q, sh = Q[n - a], SH2[n - a]
            js = [int(j) for j in fill.spread(q, clean, 4)]
            if prev is not None and prev not in js: js = [prev] + js
            best = None
            for j in js:
                for bend in ((40, 28), ()):
                    mp = smooth.lineup(U[n], K[clean[j]], M, sh[j] * 8., bend)
                    s = sc(n, int(clean[j]), mp); t = s * (.85 if j == prev else 1)
                    if best is None or t < best[0]: best = (t, s, j, mp)
            out[n] = [(int(clean[best[2]]), 1., best[3])]; prev = best[2]; log.append(best[1])
        o = np.array([old[n] for n in range(a, b)]); l = np.array(log); W = [(a + int(i), round(float(l[i]), 1)) for i in np.argsort(-l)[:8]]
        print(day, (a, b), 'before median %.1f worst %.1f' % (np.median(o), o.max()), 'now %.1f %.1f' % (np.median(l), l.max()), 'worst', W, flush=True)
    pickle.dump(out, open(f'{HERE}/fill{day}.best{part}', 'wb'))


if __name__ == '__main__': run(sys.argv[1], *map(int, sys.argv[2:]))
