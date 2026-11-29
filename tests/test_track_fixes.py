"""Regression tests for track PSF-fitting audit fixes:
1. Non-negative bg clamping in solve_linear_grad (bg_min=0.0).
2. Shifted-Poisson NLL (likelihood='poisson') in fit_tracks, heldout_tracks, and fit_tracks_spline —
   removes Gaussian NLL's variance-dependent upward bias under overdispersion.
3. Coverslip-aware z_init_um in fit_tracks.
4. PSD-guaranteed photosel_dipole(gamma_logit, zeta_logit, e_inplane).
"""
import numpy as np
import torch

from conftest import DEV
from torch_psf import VectorialPSF
from torch_psf.estimation import fit_tracks, heldout_tracks, paired_nll, pattern_groups
from torch_psf.fit import solve_linear_grad
from torch_psf.pixint import fit_tracks_spline
from torch_psf.spots import Tracks
from torch_psf.vectorial import photosel_dipole


def test_solve_linear_bg_min_nonnegative():
    B, T, P = 8, 4, 25
    g = torch.Generator(device=DEV).manual_seed(0)
    psf = torch.softmax(torch.randn(B, P, generator=g, device=DEV) * 3.0, dim=-1)
    # Slight sCMOS offset over-subtraction (-0.5 e-) + read noise -> unconstrained least squares produces negative bg
    data = 300.0 * psf[:, None] - 0.5 + 2.0 * torch.randn(B, T, P, generator=g, device=DEV)
    mask = torch.ones(B, T, dtype=torch.bool, device=DEV)
    group = torch.zeros(B, T, dtype=torch.long, device=DEV)
    _, bg_clamped = solve_linear_grad(psf, data, mask, group, 4.0, ngroups=1, bg_min=0.0)
    _, bg_free = solve_linear_grad(psf, data, mask, group, 4.0, ngroups=1, bg_min=None)
    assert bool((bg_clamped >= 0.0).all())
    assert bool((bg_free < 0.0).any())


def test_photosel_dipole_always_psd():
    vec = VectorialPSF(11, npupil=32, oversample=2, device=DEV)
    pos = torch.tensor([[0.0, 0.0, 0.02]], device=DEV)
    for gl in (-20.0, -2.0, 0.0, 2.0, 20.0):
        for zl in (-20.0, -1.0, 0.0, 1.0, 20.0):
            M = photosel_dipole(torch.tensor(gl, device=DEV), torch.tensor(zl, device=DEV), (1.0, 0.0))
            assert abs(float(torch.trace(M)) - 1.0) < 1e-5
            eigs = torch.linalg.eigvalsh(M)
            assert bool((eigs >= -1e-6).all()), (gl, zl, eigs)
            img = vec(pos, 0.0, dipM=M)
            assert float(img.min()) >= -1e-5


def test_fit_tracks_z_init_um_and_poisson_likelihood():
    R, B, T = 11, 32, 6
    vec = VectorialPSF(R, npupil=32, oversample=2, device=DEV).set_zernike({6: 0.06})
    g = torch.Generator(device=DEV).manual_seed(11)
    xy = 0.4 * (torch.rand(B, 2, generator=g, device=DEV) - 0.5)
    z_true = torch.full((B,), 0.02, device=DEV)
    with torch.no_grad():
        img = vec(torch.cat([xy, z_true[:, None]], 1), torch.full((B,), 0.08, device=DEV))
    rois = torch.poisson(2500.0 * img[:, None].expand(-1, T, -1, -1) + 2.0, generator=g) + \
        1.5 * torch.randn(B, T, R, R, generator=g, device=DEV)
    tr = Tracks(rois, torch.ones(B, T, dtype=torch.bool, device=DEV),
                torch.arange(T, device=DEV)[None].expand(B, -1),
                torch.zeros(B, 2, dtype=torch.long, device=DEV), xy + (R - 1) / 2)

    # 1. Verify z_init_um sets the exact starting height
    r0 = fit_tracks(tr, vec, readnoise_e=1.5, zmax_um=0.2, z_init_um=0.02, iters=1, warmup=1,
                    focus_um=0.08, fix_zernike=True, fix_focus=True, lr_xyz=1e-9, likelihood='poisson')
    torch.testing.assert_close(r0['z'], torch.full_like(r0['z'], 0.02), atol=1e-5, rtol=0)

    # 2. Verify shifted-Poisson fit_tracks & heldout_tracks recover Zernike + distinguish true vs wrong PSF
    # (Start off the Z5=Z6=0 symmetry plane with a small initial astigmatism, as in psf_stage multi-start)
    start = VectorialPSF(R, npupil=32, oversample=2, device=DEV).set_zernike({6: 0.02})
    r_p = fit_tracks(tr, start, readnoise_e=1.5, zmax_um=0.2, z_init_um=0.02, iters=140, warmup=20,
                     focus_um=0.08, lr_zernike=0.004, likelihood='poisson')
    assert abs(float(r_p['psf'].zcoef[1]) - 0.06) < 0.025, r_p['psf'].zcoef[:4]

    wrong = VectorialPSF(R, npupil=32, oversample=2, device=DEV).set_zernike({6: -0.06})
    ht = heldout_tracks(tr, vec, readnoise_e=1.5, zmax_um=0.2, z_starts_um=(0.02, 0.1), iters=60, likelihood='poisson')
    hw = heldout_tracks(tr, wrong, readnoise_e=1.5, zmax_um=0.2, z_starts_um=(0.02, 0.1), iters=60, likelihood='poisson')
    p = paired_nll(ht['nll'], hw['nll'])
    assert p['mean'] > 0 and p['z'] > 3.0, p

    # 3. Verify fit_tracks_spline also accepts likelihood='poisson'
    r_sp = fit_tracks_spline(tr, start, readnoise_e=1.5, zmax_um=0.2, iters=40, warmup=10,
                             focus_um=0.08, init_z=np.full(B, 0.02), likelihood='poisson')
    assert np.isfinite(r_sp['report']['nll_per_px'])


def test_poisson_less_biased_than_gaussian_under_overdispersion():
    """With mild extra pixel variance (overdispersion, as in real sCMOS data), Gaussian NLL biases blur upward to inflate
    var = mu + rn^2, whereas shifted-Poisson NLL has zero score bias."""
    R, B, T = 11, 160, 4
    vec = VectorialPSF(R, npupil=32, oversample=2, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(77)
    xy = 0.3 * (torch.rand(B, 2, generator=g, device=DEV) - 0.5)
    with torch.no_grad():
        img = vec(torch.cat([xy, torch.full((B, 1), 0.01, device=DEV)], 1), torch.zeros(B, device=DEV))
    mu = 1200.0 * img[:, None].expand(-1, T, -1, -1) + 2.0
    # True noise has 1.6x excess variance over Poisson + rn=1.0 (overdispersed)
    rois = torch.poisson(mu, generator=g) + torch.randn(B, T, R, R, generator=g, device=DEV) * (0.6 * mu + 1.0).sqrt()
    tr = Tracks(rois, torch.ones(B, T, dtype=torch.bool, device=DEV),
                torch.arange(T, device=DEV)[None].expand(B, -1),
                torch.zeros(B, 2, dtype=torch.long, device=DEV), xy + (R - 1) / 2)
    kw = dict(readnoise_e=1.0, zmax_um=0.02, iters=180, warmup=30, fix_zernike=True, fix_focus=True, blur='cov')
    rg = fit_tracks(tr, vec, likelihood='gaussian', **kw)
    rp = fit_tracks(tr, vec, likelihood='poisson', **kw)
    # True blur is [0, 0, 0]; Gaussian NLL inflates blur trace significantly more than shifted-Poisson NLL!
    tr_g = float(rg['psf'].blur[0] + rg['psf'].blur[1])
    tr_p = float(rp['psf'].blur[0] + rp['psf'].blur[1])
    assert tr_p < tr_g, (tr_p, tr_g)


def test_pattern_groups_native_order():
    fr = torch.arange(12, device=DEV).reshape(2, 6)
    g_int, ng_int = pattern_groups(fr, [[0, 2, 4], [1, 3, 5]])
    assert ng_int == 2
    assert g_int[0].tolist() == [0, 1, 0, 1, 0, 1]
    assert g_int[1].tolist() == [0, 1, 0, 1, 0, 1]
    g_blk, ng_blk = pattern_groups(fr, [[0, 1, 2], [3, 4, 5]])
    assert ng_blk == 2
    assert g_blk[0].tolist() == [0, 0, 0, 1, 1, 1]
    g_4p, ng_4p = pattern_groups(torch.arange(8, device=DEV), [[0, 2, 4, 6], [1, 3, 5, 7]])
    assert ng_4p == 2 and g_4p.tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
