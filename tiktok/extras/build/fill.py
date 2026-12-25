"""Where a small label sat: line up a clean frame of the same shot (one without the label) and take the picture from it.
plan(day) -> {frame: [(clean frame, weight, map x, map y)]} in the strip's pixels (strip = x 40 to 1040, y 1480 to 1780)."""
import os, sys, pickle, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); X0, Y0, SW, SH = 40, 1480, 1000, 300
cv2.setNumThreads(1)


def mask_strip(m):
    M = np.zeros((SH, SW), np.uint8); M[1516 - Y0:1572 - Y0, 110 - X0:970 - X0] = m; return M


def spans(day):
    import swap
    return [(a, min(b, swap.V[day]['P']), mask_strip(m)) for a, b, m in swap.labels(day)]


def no_tails(R, top=12):
    """The top rows can hold the tails of the big caption's letters: put what is right under them there instead."""
    g = R.astype(np.float32) if R.ndim == 2 else R[..., 1].astype(np.float32) / 257
    u = np.median(g[top + 1:top + 4], 0); t = (g[:top] < .72 * u) & (u > 40)   # dark with skin right under it: a tail. The collar is the other way around
    t = cv2.dilate(t.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; t &= u > 40
    R[:top] = np.where(t if R.ndim == 2 else t[..., None], R[top + 1:top + 2], R[:top])


def small(a, M, k=8):
    v = cv2.resize((1 - M).astype(np.float32), (SW // k, SH // k), interpolation=cv2.INTER_AREA)
    return np.stack([cv2.resize(f * (1 - M), (SW // k, SH // k), interpolation=cv2.INTER_AREA) / np.maximum(v, .02) for f in a.astype(np.float32)]), (v > .5)


def plan(day):
    U = np.load(f'{HERE}/u{day}.npy', mmap_mode='r'); S = spans(day); out = {}
    dirty = np.zeros(len(U), bool)
    import swap
    for a, b, _ in swap.labels(day): dirty[max(0, a - 1):b + 1] = True
    P = swap.V[day]['P']
    clean = np.array([i for i in range(2, P) if not dirty[i]][::3])
    for a, b, M in S:
        ns = np.arange(a, b); A, va = small(np.asarray(U[a:b]), M); C, _ = small(np.asarray(U[clean]), np.zeros_like(M))
        best = np.full((len(ns), len(clean)), 1e9, np.float32); sh = np.zeros((len(ns), len(clean), 2), np.int8); r = 3
        va2 = va[r:-r, r:-r].astype(np.float32); W = va2 / va2.sum()
        Ac = A[:, r:-r, r:-r].reshape(len(ns), -1) * np.sqrt(W).ravel(); a2 = (Ac ** 2).sum(1)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                Cc = C[:, r + dy:C.shape[1] - r + dy, r + dx:C.shape[2] - r + dx].reshape(len(clean), -1) * np.sqrt(W).ravel()
                d = a2[:, None] + (Cc ** 2).sum(1)[None] - 2 * Ac @ Cc.T
                k = d < best; best[k] = d[k]; sh[k] = (dx, dy)
        cost = np.sqrt(np.maximum(best, 0)); sw = 12.
        D = cost[0].copy(); back = []
        for i in range(1, len(ns)):
            j = int(D.argmin()); stay = D <= D[j] + sw; back.append(np.where(stay, np.arange(len(clean)), j)); D = np.where(stay, D, D[j] + sw) + cost[i]
        p = [int(D.argmin())]
        for bk in back[::-1]: p.append(int(bk[p[-1]]))
        p = p[::-1]; segs = []
        for i, j in enumerate(p):
            if segs and segs[-1][2] == j: segs[-1][1] = i + 1
            else: segs.append([i, i + 1, j])
        res = []; X = 5
        for q, (s, e, j) in enumerate(segs):
            for i in range(max(0, s - (X if q else 0)), e):
                w = 1. if i >= s or q == 0 else (i - (s - X) + 1) / (X + 1)
                mp, rr = align(U[ns[i]], U[clean[j]], M, sh[i, j] * 8.)
                res.append(rr); out.setdefault(int(ns[i]), []).append((int(clean[j]), w, mp))
        print(day, (a, b), 'clean frames', len(segs), 'miss median %.1f worst %.1f' % (np.median(res), max(res)), flush=True)
    pickle.dump(out, open(f'{HERE}/fill{day}.pkl', 'wb'))


YY, XX = np.mgrid[0:SH, 0:SW].astype(np.float32)


def align(f, ref, M, s, ecc=True):
    v = 1 - cv2.dilate(M, np.ones((5, 5), np.uint8)); f = np.asarray(f); ref = np.asarray(ref)
    h = lambda z: cv2.resize(z, (SW // 2, SH // 2), interpolation=cv2.INTER_AREA)
    T = np.float32([[1, 0, s[0] / 2], [0, 1, s[1] / 2]])
    if ecc:
      try: _, T = cv2.findTransformECC(h(f), h(ref), T, cv2.MOTION_AFFINE, (3, 50, 1e-4), h(v * 255) // 255, 5)
      except cv2.error: pass
      if abs(T - np.float32([[1, 0, s[0] / 2], [0, 1, s[1] / 2]])).max() > 60 or abs(T[:, :2] - np.eye(2)).max() > .25: T = np.float32([[1, 0, s[0] / 2], [0, 1, s[1] / 2]])   # it ran away
    T = T.copy(); T[:, 2] *= 2
    ax = T[0, 0] * XX + T[0, 1] * YY + T[0, 2]; ay = T[1, 0] * XX + T[1, 1] * YY + T[1, 2]
    for _ in range(2):
        W = cv2.remap(ref, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = near(f.astype(np.float32) - W, v, tau=14); g = np.where(v > 0, f, np.clip(W + o, 0, 255)).astype(np.uint8)
        fl = DIS.calc(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.GaussianBlur(W, (0, 0), 1.5), None)
        fl = np.dstack([near(fl[..., c], v, 10) for c in (0, 1)])
        ax = ax + fl[..., 0]; ay = ay + fl[..., 1]
    W = cv2.remap(ref, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    ring = (cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0) & (v > 0)
    return np.dstack([ax, ay])[::2, ::2].astype(np.float16), float(np.abs(f - W - near(f - W, v))[ring].mean())


def near(d, v, s=9, tau=None):
    """d where it's known, spread smoothly into the part that isn't."""
    v = v.astype(np.float32); d = d.astype(np.float32)
    if tau: v = v * np.exp(-(d / tau) ** 2)   # a badly lined up edge says nothing about the light
    def bl(z):
        h = cv2.resize(z, (SW // 2, SH // 2), interpolation=cv2.INTER_AREA); q = cv2.resize(h, (SW // 10, SH // 10), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(h, (0, 0), s / 2) + 1e-4 * cv2.resize(cv2.GaussianBlur(q, (0, 0), 4), (SW // 2, SH // 2)), (SW, SH))
    return bl(d * v) / (bl(v) + 1e-9)


DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def patch(R, n, M, plans, refs):
    """R = strip of the frame, 16 bit color, changed in place."""
    v = 1 - M; tot = np.zeros(R.shape, np.float32); left = 1.
    for c, w, mp in plans[n][::-1]:
        m = cv2.resize(mp.astype(np.float32), (SW, SH), interpolation=cv2.INTER_LINEAR)
        W = cv2.remap(refs[c], m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        o = np.dstack([near(R[..., k].astype(np.float32) - W[..., k], v, tau=14 * 257) for k in range(3)])
        k = left * w; left -= k; tot += k * (W + o)
        if left <= 0: break
    al = cv2.GaussianBlur(cv2.dilate(M, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)[..., None]; al = np.maximum(al, M[..., None])
    R[:] = np.clip(R * (1 - al) + tot * al + .5, 0, 65535).astype(np.uint16)


BAND = {'23': (588, 591)}   # a blurred hand moving through: no clean frame has it, so join above to below all the way across
STEM = {'23': (582, 730, 486, 586)}   # frames and columns where his cross hangs through the label


def stem(R, n, M, day):
    """The cross hangs straight down: in its columns join what shows right above the label to what shows right below it."""
    if day not in STEM or not STEM[day][0] <= n < STEM[day][1]: return
    _, _, x0, x1 = STEM[day]; band = BAND[day][0] <= n < BAND[day][1]
    if band: c = np.flatnonzero(M.any(0)); x0, x1 = c[0] - 14, c[-1] + 15
    rows = np.flatnonzero(M[:, x0:x1].any(1)); a, b = rows[0] - 2, rows[-1] + 3; S = R[:, x0:x1].astype(np.float32); S = S.reshape(SH, x1 - x0, -1)
    top = S[a - 4:a].mean(0); bot = S[b:b + 4].mean(0); g = lambda z: z.mean(1)
    if not band and np.percentile(g(bot), 85) > 1.7 * np.median(g(top)): return   # a hand is there
    t = ((np.arange(a, b) - a + 1) / (b - a + 1))[:, None, None]; L = top[None] * (1 - t) + bot[None] * t
    if band: L = cv2.GaussianBlur(L, (0, 0), sigmaX=11, sigmaY=.1).reshape(L.shape)
    w = np.clip(np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1]) / 14, 0, 1)[None, :, None]; O = S[a:b] * (1 - w) + L * w
    R[a:b, x0:x1] = np.clip(O + .5, 0, 65535).reshape(R[a:b, x0:x1].shape).astype(R.dtype)


def score(U, n, c, mp, M, v, ring):
    m = cv2.resize(mp.astype(np.float32), (SW, SH)); W = cv2.remap(U[c], m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    f = U[n].astype(np.float32); e = np.abs(f - W - near(f - W, v, tau=14))[ring]; return float(e.mean() + np.percentile(e, 99) / 12)


def spread(q, clean, k=10):
    """The best few, at least three frames apart, so one bad moment doesn't fill the list."""
    out = []
    for j in np.argsort(q):
        if all(abs(clean[j] - clean[i]) > 2 for i in out): out.append(j)
        if len(out) == k: return out
    return out


def mend(day):
    """Second look: any frame whose clean picture doesn't line up gets the best of many others, checked on what can be seen."""
    import swap
    U = np.load(f'{HERE}/u{day}.npy', mmap_mode='r'); pl = pickle.load(open(f'{HERE}/fill{day}.v1', 'rb')); dirty = np.zeros(len(U), bool)
    for a, b, _ in swap.labels(day): dirty[a:b] = True
    clean = np.array([i for i in range(2, swap.V[day]['P']) if not dirty[i]][::1]); C, _ = small(np.asarray(U[clean]), np.zeros((SH, SW), np.uint8)); r = 6
    for a, b, M in spans(day):
        v = 1 - cv2.dilate(M, np.ones((5, 5), np.uint8)); ring = (cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0) & (v > 0); done = 0; worst = 0
        sc = {n: [score(U, n, c, mp, M, v, ring) for c, _, mp in pl[n]] for n in range(a, b)}; med = np.median([x[-1] for x in sc.values()])
        for n in range(a, b):
            lim = 1.35 * med
            if max(sc[n]) <= lim: continue
            keep = [(s, p) for s, p in zip(sc[n], pl[n])]; best = min(keep, key=lambda x: x[0]); best = (best[0], best[1][0], best[1][2])
            A, va = small(np.asarray(U[n:n + 1]), M); w = va[r:-r, r:-r]; q = np.full(len(clean), 1e9); sh = np.zeros((len(clean), 2))
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    e = ((C[:, r + dy:C.shape[1] - r + dy, r + dx:C.shape[2] - r + dx] - A[:, r:-r, r:-r]) ** 2)[:, w].mean(1); k = e < q; q[k] = e[k]; sh[k] = (dx, dy)
            for j in spread(q, clean):
                for ecc in (True, False):
                    mp, _ = align(U[n], U[clean[j]], M, sh[j] * 8., ecc); s = score(U, n, clean[j], mp, M, v, ring)
                    if s < best[0]: best = (s, int(clean[j]), mp)
                if best[0] < med: break
            pl[n] = [(best[1], 1., best[2])]; done += 1; worst = max(worst, best[0])
        print(day, (a, b), 'median %.1f' % med, 'mended', done, 'worst was %.1f now %.1f' % (max(max(x) for x in sc.values()), worst), flush=True)
    pickle.dump(pl, open(f'{HERE}/fill{day}.pkl', 'wb'))


def filled(U, n, M, pl):
    """The gray strip of frame n with its label already taken off."""
    R = np.repeat(np.asarray(U[n]).astype(np.uint16)[..., None] * 257, 3, 2); patch(R, n, M, pl, {c: np.repeat(np.asarray(U[c]).astype(np.uint16)[..., None] * 257, 3, 2) for c, _, _ in pl[n]})
    return (R[..., 0] / 257).astype(np.uint8)


def next_door(day):
    """What's left: a couple of frames between two cuts that no clean frame matches. Their neighbors, already mended, do."""
    U = np.load(f'{HERE}/u{day}.npy', mmap_mode='r'); pl = pickle.load(open(f'{HERE}/fill{day}.pkl', 'rb')); r = 10
    for a, b, M in spans(day):
        v = 1 - cv2.dilate(M, np.ones((5, 5), np.uint8)); ring = (cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0) & (v > 0)
        sc = {n: max(score(U, n, c, mp, M, v, ring) for c, _, mp in pl[n]) for n in range(a, b)}; med = np.median(list(sc.values())); bad = [n for n in sc if sc[n] > 2.2 * med]
        for n in bad:
            best = (sc[n], None); near_by = [c for c in range(max(a, n - 8), min(b, n + 9)) if c not in bad]
            for c in near_by:
                F = filled(U, c, M, pl); q = (1e9, 0, 0); A, va = small(np.asarray(U[n:n + 1]), M); C, _ = small(F[None], np.zeros_like(M)); w = va[r:-r, r:-r]
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        e = ((C[0, r + dy:C.shape[1] - r + dy, r + dx:C.shape[2] - r + dx] - A[0, r:-r, r:-r]) ** 2)[w].mean(); q = min(q, (e, dx, dy))
                for ecc in (True, False):
                    mp, _ = align(U[n], F, M, np.array(q[1:]) * 8., ecc); s = score({n: U[n], c: F}, n, c, mp, M, v, ring)
                    if s < best[0]: best = (s, c, mp)
            if best[1] is not None: pl[n] = [(-best[1], 1., best[2])]   # a minus: take that frame after its own label is off
            print(day, n, 'was %.1f now %.1f from' % (sc[n], best[0]), best[1], flush=True)
    pickle.dump(pl, open(f'{HERE}/fill{day}.pkl', 'wb'))


if __name__ == '__main__' and sys.argv[1] == 'mend': [(mend(d), next_door(d)) for d in sys.argv[2:]]
elif __name__ == '__main__' and sys.argv[1] == 'next': [next_door(d) for d in sys.argv[2:]]
elif __name__ == '__main__': [plan(d) for d in sys.argv[1:]]
