"""Ve bo anh vat lieu cho thang + choi canh (lap lai duoc, hoan toan tinh bang numpy). Chay: python ve_tex.py
Go_* 2048 (1 anh = 1.6 m, tho go chay doc theo V), Day_* 1024 (1 anh = 4 vong chu vi x 4 vong chu vi day), Sat_* 512. Phap tuyen kieu OpenGL (Y+)."""
import numpy as np, os
from PIL import Image
RA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex"); os.makedirs(RA, exist_ok=True)
rng = np.random.default_rng(23)
lin = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.asarray(c) + .055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def nhieu(N, beta, kx=1, ky=1, lo=1, hi=1e9, n=True):
    """Nhieu lap lai duoc; kx, ky > 1: keo dai theo truc do; lo..hi: dai tan (chu ky moi anh)."""
    f = np.fft.fftfreq(N) * N; fx, fy = np.meshgrid(f, f); r = np.hypot(fx * kx, fy * ky)
    a = np.where((r >= lo) & (r <= hi), np.maximum(r, 1) ** -beta, 0) * np.exp(-np.maximum(r / hi - .7, 0) ** 2 * 20)
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * a).real
    if not n: return z / z.std()
    p, q = np.percentile(z, (1, 99)); return np.clip((z - p) / (q - p), 0, 1)


def mo(a, s):
    N = a.shape[0]; f = np.fft.fftfreq(N); fx, fy = np.meshgrid(f, f)
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (np.pi * s) ** 2 * (fx * fx + fy * fy))).real


def lay(P, g):
    """Lay mau P tai cot g (thap phan, cuon vong), giu nguyen hang."""
    N = P.shape[0]; i = np.floor(g).astype(int); t = g - i; r = np.arange(N)[:, None]
    return P[r, i % N] * (1 - t) + P[r, (i + 1) % N] * t


def phap(h, px):
    """h: do cao tinh bang pixel."""
    dx, dy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 * px, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 * px
    l = np.sqrt(dx * dx + dy * dy + 1); return np.stack([-dx / l, -dy / l, 1 / l], -1) * .5 + .5


def ghi(ten, a):
    a = np.clip(a, 0, 1); Image.fromarray((np.flipud(a) * 255 + rng.random(a.shape[:2])[..., None] * .98).astype(np.uint8)).save(os.path.join(RA, ten + ".png"))


def go(N=2048):
    y, x = np.mgrid[0:N, 0:N].astype(float); cuon = lambda d: (d + N / 2) % N - N / 2
    g = x + (nhieu(N, 2.2, 2.2, 1, 1, 40) - .5) * 46 + (nhieu(N, 1.6, 1, 3, 3, 90) - .5) * 9
    # mat go: tho go om vong quanh mat
    M = []; K = [(.13, .22, 21), (.47, .71, 27), (.78, .37, 17), (.90, .86, 23), (.33, .50, 13), (.62, .08, 15), (.245, .93, 11)]
    for kx, ky, r in K:
        dx, dy = cuon(x - kx * N), cuon(y - ky * N); a = dx * np.exp(-(dx / (2.9 * r)) ** 2 - (dy / (6.5 * r)) ** 2); g = g - a * .93
        M.append(np.hypot(dx / r, dy / (1.35 * r)) * (1 + .09 * np.sin(np.arctan2(dy, dx) * 3 + r)))
    vong = lay(nhieu(N, .55, 1, 26, 55, 260), g)              # van nam: dai 6..30 mm
    dai = lay(nhieu(N, 1.3, 1, 11, 6, 60), g)                 # mang mau rong
    soi = lay(nhieu(N, .35, 1, 42, 260, 1000), g)             # soi go manh
    nut = np.clip((lay(nhieu(N, 1.0, 1, 30, 20, 700), g) - .20) / .11, 0, 1)   # khe nut li ti (1 = lanh)
    # khe nut lon do phoi nang mua: hinh thoi dai, chay theo tho
    khe = np.zeros((N, N)); gm = g % N
    for _ in range(95):
        c, y0, L, w = rng.random() * N, rng.random() * N, N * rng.uniform(.03, .20) * rng.choice([1, 1, 1.7]), rng.uniform(.9, 2.6)
        if rng.random() < .22: w *= 1.8
        t = ((np.arange(N) - y0) % N) / L; o = np.nonzero(t < 1)[0]; t = t[o]
        rong = w * np.sin(np.pi * t) ** .55 * (1 + .25 * np.sin(t * 37 + c)) + .15; lech = np.cumsum(rng.standard_normal(len(o))) * .035 + 3 * np.sin(t * 5 + c)
        d = (gm[o] - c - lech[:, None] + N / 2) % N - N / 2; khe[o] = np.maximum(khe[o], np.exp(-(np.abs(d) / rong[:, None]) ** 1.7) * np.minimum(1, w / 1.6) * (1 - ss(.9, 1, t))[:, None])
    bac, am, mem = nhieu(N, 1.9, 1, 2.2, 1, 60), nhieu(N, 1.7, 1, 1.6, 2, 90), nhieu(N, 1.1, 1, 1, 10, 900)
    vet = ss(.62, .95, lay(nhieu(N, 1.5, 1, 7, 2, 80), g))    # vet nuoc den chay doc
    h = vong * 1.0 + soi * .42 + dai * .5 - (1 - nut) * 1.1 - khe * 3.4 + (mem - .5) * .35
    t = np.clip(.46 * vong + .24 * soi + .30 * dai, 0, 1) * (.35 + .65 * nut)
    for m, (_, _, r) in zip(M, K):                            # long mat go: vong dong tam, nut toe, vien den
        trong = 1 - ss(.82, 1.06, m); v = .5 + .5 * np.sin(m * r * .62 + mem * 2)
        h = h * (1 - trong) + trong * (1.1 + v * .5 - 1.6 * (1 - ss(.0, .28, m))); t = t * (1 - trong) + trong * (.20 + .22 * v) * ss(0, .25, m); vien = np.exp(-((m - 1.0) / .11) ** 2); h -= vien * 1.5; t *= 1 - .7 * vien
    sau = np.zeros((N, N))                                    # lo mot
    for _ in range(150):
        a, b, r = rng.random() * N, rng.random() * N, rng.uniform(1.0, 2.1); i, j = (np.arange(int(b) - 5, int(b) + 6) % N), (np.arange(int(a) - 5, int(a) + 6) % N)
        sau[np.ix_(i, j)] = np.maximum(sau[np.ix_(i, j)], 1 - ss(r * .8, r * 1.5, np.hypot(*np.meshgrid(np.arange(-5, 6) + int(a) - a, np.arange(-5, 6) + int(b) - b))))
    h -= sau * 2.2
    toi, sang, nau = np.array((.043, .041, .043)), np.array((.222, .208, .200)), np.array((.190, .158, .130))
    k = ss(.45, .9, am)[..., None] * .75; c = toi + (sang * (1 - k) + nau * k - toi) * t[..., None] ** .92
    c *= (.70 + .52 * bac + .10 * mem)[..., None] * (1 - .48 * vet)[..., None] * (1 - .80 * np.clip(khe * 1.2, 0, 1))[..., None] * (1 - .75 * sau)[..., None]
    reu = (ss(.72, 1, am) * ss(.35, .8, mem) * .35)[..., None]; c = c * (1 - reu) + reu * np.array((.088, .098, .070))
    ho = np.clip(mo(h, 7) - h, 0, 3); ao = np.clip(1 - .20 * ho - .35 * khe, .25, 1); ro = np.clip(.86 + .10 * (1 - t) - .12 * ss(.6, 1, vong) * (1 - bac) + .05 * khe, .6, 1)
    ghi("Go_BC", c); ghi("Go_N", phap(h, 1.7)); ghi("Go_ORM", np.stack([ao, ro, ro * 0], -1)); return c


def day(N=1024):
    """Day thung ben 3 tao: u 1/4 anh = 1 vong quanh day, xoan deu ca hai truc nen lap lai duoc."""
    y, x = np.mgrid[0:N, 0:N] / N; w = (nhieu(N, 1.8, 1, 1, 2, 30) - .5) * .10
    p = x * 12 + y * 9 + w; i = np.floor(p); f = p - i; tao = np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1)); ID = rng.random(12 * 9)[(i.astype(int) * 7) % 108]
    a = p * 0 + x * 9 - y * 12                                # doc theo tao day
    s = .5 + .5 * np.sin(2 * np.pi * (a * 1.0 + p * 3.0 + .25 * np.sin(2 * np.pi * f)))        # soi con xoan nguoc trong tung tao
    soi = nhieu(N, .5, 1, 1, 60, 480); be = nhieu(N, 1.7, 1, 1, 1, 40); xo = nhieu(N, .9, 2.2, 1, 40, 500)
    h = tao * 13 + s * 2.2 * tao + soi * 2.4 + xo * 1.2; t = np.clip(tao * (.50 + .26 * s + .30 * soi) + .05 * ID, 0, 1)
    toi, sang = np.array((.052, .048, .045)), np.array((.265, .242, .212)); c = toi + (sang - toi) * t[..., None]; c *= (.66 + .50 * be)[..., None]
    ao = np.clip(.30 + .70 * tao ** .8, 0, 1); ghi("Day_BC", c); ghi("Day_N", phap(h, .85)); ghi("Day_ORM", np.stack([ao, .93 + .05 * soi, ao * 0], -1)); return c


def sat(N=512):
    a, b, m = nhieu(N, 1.5, 1, 1, 2, 90), nhieu(N, .8, 1, 1, 12, 256), nhieu(N, 2, 1, 1, 1, 20); gi = ss(.48, .78, a * .7 + b * .3)
    c = (np.array((.150, .152, .160)) * (.72 + .5 * b)[..., None]) * (1 - gi)[..., None] + gi[..., None] * (np.array((.170, .112, .080)) * (.6 + .6 * b)[..., None])
    h = a * 3 + b * 2.2 + gi * 1.5; ghi("Sat_BC", c * (.8 + .35 * m)[..., None]); ghi("Sat_N", phap(mo(h, 1.1), .55)); ghi("Sat_ORM", np.stack([1 - .3 * (1 - a) * gi, .48 + .42 * gi + .08 * b, .85 * (1 - gi * .9)], -1)); return c


def mau_map(N=1024):
    """Tinh lai mau go / day cua map (kit.py) de so sanh."""
    def fn(beta, lo=1): return nhieu(N, beta, 1, 1, lo)
    fine, big = fn(1.0, 8), fn(1.7); fib = lambda b, k: nhieu(N, b, 1, k, 3); cr = np.clip((fib(1.1, 26) - .24) / .10, 0, 1)
    gr = np.clip(.75 * fib(.9, 14) + .25 * (.5 + .5 * np.sin(np.mgrid[0:N, 0:N][1] / N * 2 * np.pi * 9 + big * 14)), 0, 1) * (.25 + .75 * cr)
    t = (gr * .6 + fine * .4)[..., None]; w = lin(np.array((.020, .020, .023)) * (1 - t) + np.array((.115, .106, .105)) * t); rh = .5 + .5 * np.sin(np.mgrid[0:N, 0:N].sum(0) / N * 2 * np.pi * 16); t = (rh * .7 + fine * .3)[..., None]
    r = lin(np.array((.07, .06, .05)) * (1 - t) + np.array((.30, .26, .21)) * t) * (.95, 1.08, 1.25)
    return dict(Wood=w, MidWood=w * (1.6, 1.65, 1.8), OldWood=w * (2.5, 2.6, 2.75), BridgeRope=r)


if __name__ == "__main__":
    G, D, S = go(), day(), sat()
    for t, a in {**mau_map(), "Go": lin(np.clip(G, 0, 1)), "Day": lin(np.clip(D, 0, 1)), "Sat": lin(np.clip(S, 0, 1))}.items():
        a = a.reshape(-1, 3); print("%-10s tuyen tinh tb %s  p95 %s   sRGB tb %s" % (t, a.mean(0).round(4), np.percentile(a, 95, 0).round(4), srgb(a.mean(0)).round(3)))
    # bang xem thu (da lam sang x4) 
    im = lambda t, c: Image.open(os.path.join(RA, t)).convert("RGB").crop(c).resize((700, 700), Image.LANCZOS)
    b = Image.new("RGB", (2100, 1400)); sangx = lambda i: Image.fromarray(np.clip(srgb(lin(np.asarray(i) / 255.) * 5) * 255, 0, 255).astype(np.uint8))
    for k, (t, c, s_) in enumerate((("Go_BC.png", (0, 0, 2048, 2048), 1), ("Go_BC.png", (0, 1000, 700, 1700), 1), ("Go_N.png", (0, 1000, 700, 1700), 0), ("Day_BC.png", (0, 0, 512, 512), 1), ("Day_N.png", (0, 0, 512, 512), 0), ("Sat_BC.png", (0, 0, 512, 512), 1))):
        i = im(t, c); b.paste(sangx(i) if s_ else i, (k % 3 * 700, k // 3 * 700))
    b.save(os.path.join(RA, "..", "kq", "_tex.jpg"), quality=88)
