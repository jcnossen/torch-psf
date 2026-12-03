"""SOFIEstimator on a small simulated dense blinking movie (GPU; a few minutes on CPU)."""
import torch
import torch_psf as tp
from torch_psf.sofi import BlinkModel, CameraModel, DenseMovieSpec, DenseMovie


def test_sofi_estimator_recovers_coma():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    psf = tp.VectorialPSF(13, pixel_um=0.108, NA=1.49, wavelength_um=0.68, device=dev)
    psf.set_zernike({7: 0.04, 8: -0.03, 6: 0.02})
    spec = DenseMovieSpec(H=40, W=40, T=4000, density_um2=50.0, photons=300.0, bg=60.0,
                          blink=BlinkModel(duty=0.3, t_on=2.0), camera=CameraModel(offset_adu=100.0, readnoise_e=1.5),
                          Q=13, grid_os=2, chunk=1000, seed=1)
    mv = DenseMovie(psf, spec, device=dev)
    movie = torch.cat([a for _, a in mv.frames()]).cpu().numpy()
    est = tp.SOFIEstimator(optics=tp.Optics(pixel_um=0.108, NA=1.49, wavelength_um=0.68),
                           camera=tp.Camera(gain_e_per_adu=1.0, offset_adu=100.0, readnoise_e=1.5), iters=20,
                           nboot=50, device=dev)
    out = est.estimate(movie)
    z = est.report['zernike']
    assert abs(z[7] - 0.04) < 0.004 and abs(z[8] + 0.03) < 0.004, z      # odd modes: first-order signal in focus
    assert abs(z[6] - 0.02) < 0.01, z                                    # even mode in focus: weak (no bias)
    assert isinstance(out, tp.VectorialPSF) and est.report['n_blocks'] == 8


def test_sofi_cold_start_water_immersion():
    """Cold start at zcoef=0, z=0 with n_med >= n_imm (no supercritical-angle light) used to hit cond(A) ~ 1e16 and
    freeze all odd modes at 0.0. Verify both odd modes and even modes (up to global sign at z=0) recover cleanly."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    opt = dict(pixel_um=0.108, NA=1.27, wavelength_um=0.60, n_imm=1.33, n_med=1.40)
    psf = tp.VectorialPSF(13, **opt, device=dev)
    psf.set_zernike({7: 0.04, 8: -0.03, 6: 0.03, 11: -0.04})
    spec = DenseMovieSpec(H=40, W=40, T=4000, density_um2=50.0, photons=350.0, bg=50.0,
                          blink=BlinkModel(duty=0.3, t_on=2.5), camera=CameraModel(offset_adu=100.0, readnoise_e=1.5),
                          Q=13, grid_os=2, chunk=1000, seed=2)
    mv = DenseMovie(psf, spec, device=dev)
    movie = torch.cat([a for _, a in mv.frames()]).cpu().numpy()
    est = tp.SOFIEstimator(optics=tp.Optics(**opt),
                           camera=tp.Camera(gain_e_per_adu=1.0, offset_adu=100.0, readnoise_e=1.5), iters=25,
                           nboot=50, device=dev)
    est.estimate(movie)
    z = est.report['zernike']
    assert abs(z[7] - 0.04) < 0.006 and abs(z[8] + 0.03) < 0.006, z      # odd modes must NOT freeze at 0!
    # At z=0 with n_med >= n_imm, even modes have exact twin sign ambiguity (+c_even <-> -c_even)
    err_pos = max(abs(z[6] - 0.03), abs(z[11] + 0.04))
    err_neg = max(abs(z[6] + 0.03), abs(z[11] - 0.04))
    assert min(err_pos, err_neg) < 0.015, z


def test_sofi_coma_escape_from_wrong_bead_init():
    """Starting from a wrong +45 mλ coma init (e.g. tilted bead stack) used to lock LM because frozen-rho rejected
    every coma-correcting shift step. Verify nuisance-projected LM + coupled FISTA escapes cleanly."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    opt = dict(pixel_um=0.108, NA=1.27, wavelength_um=0.60, n_imm=1.33, n_med=1.40)
    psf_true = tp.VectorialPSF(13, **opt, device=dev)
    psf_true.set_zernike({5: 0.02, 7: 0.0, 8: 0.0, 11: -0.03})
    psf_init = tp.VectorialPSF(13, **opt, device=dev)
    psf_init.set_zernike({5: 0.02, 7: 0.045, 8: -0.040, 11: -0.03})
    spec = DenseMovieSpec(H=40, W=40, T=4000, density_um2=50.0, photons=350.0, bg=50.0,
                          blink=BlinkModel(duty=0.3, t_on=2.5), camera=CameraModel(offset_adu=100.0, readnoise_e=1.5),
                          Q=13, grid_os=2, chunk=1000, seed=3)
    mv = DenseMovie(psf_true, spec, device=dev)
    movie = torch.cat([a for _, a in mv.frames()]).cpu().numpy()
    est = tp.SOFIEstimator(start=psf_init,
                           camera=tp.Camera(gain_e_per_adu=1.0, offset_adu=100.0, readnoise_e=1.5), iters=25,
                           nboot=50, device=dev)
    est.estimate(movie)
    z = est.report['zernike']
    assert abs(z[7]) < 0.008 and abs(z[8]) < 0.008, z


def test_cumulant_weights_dark_corner_floor():
    """Verify cumulant_weights caps empty-background weight ratio relative to active signal pixels."""
    from torch_psf.sofi.fit import cumulant_weights
    H, W, Nd = 32, 32, 4
    G = torch.zeros(Nd, H, W, dtype=torch.float64)
    mask = torch.ones(Nd, H, W, dtype=torch.bool)
    var = torch.full((Nd, H, W), 1e-2, dtype=torch.float64)     # dark corners: tiny variance
    var[:, :12, :12] = 1e2                                      # blinking cell: 10,000x larger variance
    _, w_raw, _ = cumulant_weights(G, mask, var, var_floor_rel=0.0)
    _, w_flr, _ = cumulant_weights(G, mask, var, var_floor_rel=0.02)
    assert float(w_raw.max() / w_raw.min()) > 5000.0
    assert float(w_flr.max() / w_flr.min()) <= 55.0


def test_cumulant_accumulator_lag1_trailing_block():
    """Verify lag1=True with a trailing 2-frame remainder (T % block == 2) never raises KeyError on L1."""
    from torch_psf.sofi.cumulants import CumulantAccumulator
    acc = CumulantAccumulator(16, 16, R=3, block=10, lag1=True, device='cpu')
    acc.update(torch.randn(32, 16, 16))   # 3 full blocks of 10 + trailing 2 frames
    acc.finish()
    res = acc.result()
    assert 'L1' in res and 'mask1' in res and 'D1' in res
    boot = acc.bootstrap(nboot=10, key='L1')
    assert boot.shape[0] == 10 and torch.isfinite(boot[:, res['mask1']]).all()
