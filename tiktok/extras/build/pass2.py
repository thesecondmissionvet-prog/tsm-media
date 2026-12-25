"""Frames where he sits lower than in any clean frame: the collar there was behind the big caption. Frames next door, already
filled in, show it. A minus on the frame number means: use that frame with its own label taken off first."""
import sys, pickle, numpy as np, cv2
import fill, swap, smooth
from fill import small, score, SW, SH, HERE
from best import Clean


def run(day, part=0, parts=1, lim=None):
    U = np.load(f'{HERE}/u{day}.npy', mmap_mode='r'); K = Clean(U); pl = pickle.load(open(f'{HERE}/fill{day}.pkl', 'rb')); out = {}; r = 6
    for a, b, M in fill.spans(day):
        v = 1 - cv2.dilate(M, np.ones((5, 5), np.uint8)); ring = (cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0) & (v > 0); Mt = M.copy(); Mt[:14] = 1
        cols = M[:, :640] > 0   # right of the chain the shirt is plain

        def sc(T, n, c, mp):
            up = cv2.resize(mp[..., 1].astype(np.float32), (SW, SH))[:, :640][cols]; return score(T, n, c, mp, M, v, ring), float((up < 2).mean())
        now = {n: sc(K, n, pl[n][0][0], pl[n][0][2]) for n in range(a, b)}; med = np.median([s for s, _ in now.values()])
        good = [n for n in now if now[n][1] < .002 and now[n][0] < (lim or 1.6 * med)]; bad = [n for n in now if n not in good]
        if not good or not bad: print(day, (a, b), 'nothing to do, bad', len(bad)); continue
        good = good[::max(1, len(good) // 60)]; F = {-g: fill.filled(K, g, M, pl) for g in good}; T = dict(F); G = np.stack([F[-g] for g in good]); C, _ = small(G, np.zeros_like(M))
        mine = np.array_split(np.array(bad), parts)[part].tolist(); prev = None; log = []
        for n in mine:
            A, va = small(np.asarray(U[n:n + 1]), Mt); w = va[r:-r, r:-r]; Aw = A[0, r:-r, r:-r][w]; q = np.full(len(good), 1e9); sh = np.zeros((len(good), 2))
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    e = ((C[:, r + dy:C.shape[1] - r + dy, r + dx:C.shape[2] - r + dx][:, w] - Aw) ** 2).mean(1); k = e < q; q[k] = e[k]; sh[k] = (dx, dy)
            js = [int(j) for j in np.argsort(q)[:5]]; js = ([prev] if prev is not None and prev not in js else []) + js
            best = (now[n][0] + 12 * now[n][1], None, None); T[n] = np.asarray(U[n])
            for j in js:
                mp = smooth.lineup(U[n], G[j], M, sh[j] * 8.); s, u = sc(T, n, -good[j], mp); t = (s + 12 * u) * (.85 if j == prev else 1)
                if t < best[0]: best = (t, j, mp)
            if best[1] is not None: out[n] = [(-good[best[1]], 1., best[2])]; prev = best[1]
            log.append(best[0])
        l = np.array(log)
        if len(l): print(day, (a, b), 'good', len(good), 'bad', len(bad), 'took', len([n for n in out if a <= n < b]), 'now %.1f %.1f' % (np.median(l), l.max()), [(mine[int(i)], round(float(l[i]), 1)) for i in np.argsort(-l)[:6]], flush=True)
    pickle.dump(out, open(f'{HERE}/fill{day}.best{part + 5}', 'wb'))


if __name__ == '__main__': run(sys.argv[1], *map(int, sys.argv[2:]))
