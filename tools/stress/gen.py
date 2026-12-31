import numpy as np, cv2
W = 360

def make(n, thick=8, pitch=40, tilt=0.0, tilt_var=0.0, bright=235, seam=6, noise=6,
         holes=0, glare=False, faces=False, seed=0, jitter=0, curve=0.0, pad=120, ragged=2,
         slope_noise=0.0, pores=0.0, grain=False, crack=False, vblur=0, gradient=False, endface=False, tilt_ramp=0.0):
    """Synthetic panorama of n rims. Returns (bgr, n). Rims are bright textured bands,
    separated by dark seams of `seam` px (0 = rims touch)."""
    rng = np.random.default_rng(seed)
    pitch_list = [max(thick + seam, pitch + (rng.integers(-jitter, jitter + 1) if jitter else 0)) for _ in range(n)]
    centers = pad + np.cumsum([0] + pitch_list[:-1])
    H = int(centers[-1] + pad + 40)
    img = rng.integers(0, 14, (H, W)).astype(np.float32)
    xs = np.arange(W)
    for k, c in enumerate(centers):
        slope = tilt + tilt_ramp * (k / max(1, n - 1) - .5) + tilt_var * np.sin(k / 2.5 + seed) + slope_noise * rng.uniform(-1, 1)
        top_edge = c + slope * (xs - W / 2) + curve * ((xs - W / 2) / (W / 2)) ** 2 * 10
        for x in xs:
            t0 = top_edge[x] - thick / 2 + (rng.integers(-ragged, ragged + 1) if ragged else 0)
            y0, y1 = int(round(t0)), int(round(t0 + thick))
            lo, hi = max(0, y0), min(H, y1)
            if hi > lo:
                img[lo:hi, x] = bright * (0.85 + 0.15 * rng.random(hi - lo))
        if pores:
            m = rng.random((thick + 6, W)) < pores
            for x in xs:
                ys = np.flatnonzero(m[:, x])
                for yy in ys:
                    yy = int(top_edge[x] - thick / 2 - 3 + yy)
                    if 0 <= yy < H: img[yy, x] *= .3
        if crack:
            for x in xs:
                if (x // 40) % 2 == 0:
                    yy = int(top_edge[x]); img[yy, x] = 40
        if holes:
            for _ in range(holes):
                hx = rng.integers(0, W - 20)
                hy = int(c + slope * (hx - W / 2))
                img[max(0, hy - thick):hy + thick, hx:hx + rng.integers(6, 18)] *= .25
        if faces:  # dim plate face (wood grain) below each rim
            for x in xs:
                fy = int(top_edge[x] + thick / 2 + 1)
                img[fy:fy + max(0, pitch_list[k] - thick - seam), x] = np.maximum(
                    img[fy:fy + max(0, pitch_list[k] - thick - seam), x], 55 + 20 * rng.random())
    if grain:
        for k, c in enumerate(centers):
            for _ in range(5):
                x0 = rng.integers(0, W - 120); y0 = int(c + thick + 4 + rng.integers(0, max(1, pitch - thick - 10)))
                if y0 + 2 < H: img[y0:y0 + 2, x0:x0 + rng.integers(40, 120)] = rng.integers(110, 170)
    if endface:
        for x in xs:
            s0 = tilt * (x - W / 2)
            t0 = int(centers[0] + s0 - 90); t1 = int(centers[0] + s0 + thick // 2)
            b0 = int(centers[-1] + s0 - thick // 2); b1 = int(centers[-1] + s0 + 90)
            img[max(0, t0):max(0, t1), x] = np.maximum(img[max(0, t0):max(0, t1), x], 215)
            img[max(0, b0):min(H, b1), x] = np.maximum(img[max(0, b0):min(H, b1), x], 205)
    if gradient:
        img *= np.linspace(.55, 1.0, H)[:, None]
    if glare:
        gy = int(centers[len(centers) // 2] + pitch / 2)
        cv2.circle(img, (W // 2 + 40, gy), 14, 255, -1)
    img += rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if vblur: img = cv2.blur(img, (1, vblur))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), n
