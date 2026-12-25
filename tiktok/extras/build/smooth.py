"""Line a clean frame up as one piece: shift, turn and stretch first, then only wide, gentle bends. No local wiggles, so the collar stays one smooth line."""
import numpy as np, cv2, fill
from fill import near, XX, YY, SW, SH
TOPR = 14


def lineup(f, ref, M, s0, bend=(40, 28)):
    f = np.asarray(f); v = (1 - cv2.dilate(M, np.ones((5, 5), np.uint8))).astype(np.uint8); v[:TOPR] = 0
    h = lambda z: cv2.resize(z, (SW // 2, SH // 2), interpolation=cv2.INTER_AREA); T0 = np.float32([[1, 0, s0[0] / 2], [0, 1, s0[1] / 2]]); T = T0.copy()
    g = lambda z: cv2.GaussianBlur(cv2.min(z, 90), (0, 0), 1.5)   # the skin's own light doesn't matter, the collar does
    try: _, T = cv2.findTransformECC(h(g(f)), h(g(ref)), T, cv2.MOTION_AFFINE, (3, 60, 1e-4), h(v * 255) // 255, 5)
    except cv2.error: pass
    if abs(T - T0)[:, 2].max() > 60 or abs(T[:, :2] - np.eye(2)).max() > .25: T = T0
    T = T.copy(); T[:, 2] *= 2; ax = T[0, 0] * XX + T[0, 1] * YY + T[0, 2]; ay = T[1, 0] * XX + T[1, 1] * YY + T[1, 2]
    gb = cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.float32); tw = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)) / 8
    tw = v * (np.minimum(tw, 12) ** 1.5 / 12 + .003); tw = tw * (cv2.dilate(M, np.ones((61, 61), np.uint8)) * .9 + .1)
    for s in bend:
        W = cv2.remap(ref, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = near(f.astype(np.float32) - W, v, tau=14); q = np.where(v > 0, f, np.clip(W + o, 0, 255)).astype(np.uint8)
        fl = fill.DIS.calc(cv2.GaussianBlur(q, (0, 0), 1.5), cv2.GaussianBlur(W, (0, 0), 1.5), None); fl = np.clip(fl, -14, 14)
        fl = np.dstack([near(fl[..., c], tw, s) for c in (0, 1)]); ax = ax + fl[..., 0]; ay = ay + fl[..., 1]
    return np.dstack([ax, ay])[::2, ::2].astype(np.float16)
