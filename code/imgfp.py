"""Single-component image fingerprint of the class index nu.
Monogenic signal (f, R1 f, R2 f): E0 = f^2+|Rf|^2 (amplitude^2), E1 = |grad f|^2 + |grad Rf|^2.
For a local plane wave E1/E0 = q^2 (sign-free). Polar walls of the vector class show up as line defects
with low local wavenumber or low amplitude and NO director misorientation across them."""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy import ndimage as ndi
from vec import structure, winding, corr_length
from fingerprint import _label_wrap, disk_dilate, half_disclinations

def monogenic(f, P, w=2.0):
    L = f.shape[-1]
    f = (f - f.mean()) / f.std()
    k = 2 * np.pi * fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); K = np.sqrt(KX**2 + KY**2); K[0, 0] = 1
    F = fft2(f)
    R1 = np.real(ifft2(-1j * KX / K * F)); R2 = np.real(ifft2(-1j * KY / K * F))
    def g2(h):
        H = fft2(h); return np.real(ifft2(1j * KX * H)) ** 2 + np.real(ifft2(1j * KY * H)) ** 2
    E0 = f**2 + R1**2 + R2**2
    E1 = g2(f) + g2(R1) + g2(R2)
    sm = lambda a: ndi.gaussian_filter(a, w, mode="wrap")
    Q = 2 * np.pi / P
    kloc = np.sqrt(sm(E1) / np.maximum(sm(E0), 1e-12)) / Q
    amp = np.sqrt(sm(E0)); amp = amp / np.median(amp)
    return kloc, amp

def image_walls(f, P, kthr=1.3, athr=0.7, min_len=1.0, r2thr=0.9):
    """Returns (all line defects, zero-misorientation line defects) masks."""
    kloc, amp = monogenic(f, P)
    cand = (kloc > kthr) | (amp < athr) if athr else (kloc > kthr)
    lab, size = _label_wrap(cand)
    long_ids = np.where(size / 2.7 >= min_len * P)[0]
    psi, _ = structure(f[None], P)
    u2 = psi / np.maximum(np.abs(psi), 1e-30)
    keep = np.zeros_like(cand); allline = np.zeros_like(cand)
    # local misorientation: around every line pixel, nematic order of the director in a disk of radius P/2
    # excluding candidate pixels (curvature-robust: a grain boundary gives |cos(misorientation)|)
    L = f.shape[-1]
    x = np.fft.fftfreq(L) * L; X, Y = np.meshgrid(x, x, indexing="ij")
    disk = fft2((X**2 + Y**2 <= (P / 2) ** 2).astype(float))
    good = (~cand).astype(float)
    num = ifft2(fft2(u2 * good) * disk); den = np.real(ifft2(fft2(good) * disk))
    R2loc = np.abs(num) / np.maximum(den, 1e-9)
    for i in long_ids:
        comp = lab == i
        allline |= comp
        if R2loc[comp].mean() > r2thr: keep |= comp
    return allline, keep, kloc, amp

def image_fingerprint(f, P, **kw):
    L = f.shape[-1]
    allline, keep, kloc, amp = image_walls(f, P, **kw)
    pos = half_disclinations(f[None], P)
    rho_half = len(pos) / (L / P) ** 2
    rho_w = keep.sum() / 2.7 / P / (L / P) ** 2
    rho_all = allline.sum() / 2.7 / P / (L / P) ** 2
    Rw = rho_w / np.sqrt(rho_half) if len(pos) else np.nan
    return dict(n_half=len(pos), rho_w=float(rho_w), rho_all=float(rho_all), Rw_img=float(Rw))
