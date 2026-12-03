"""Low-level fit (CumulantFit) of the PSF (Zernikes) to second-order cross-cumulants of a dense blinking movie.

    minimize_{theta, rho >= 0}  sum_{d, i} w_d(i) (G_hat_d(i) - [sum_p rho_p (*) K_{d,p}(theta)](i))^2

theta = Noll coefficients (+ a common z shift dz of the sample: the defocus gauge), rho = non-negative density on the
sub-pixel grid (model.py). Alternating: FISTA (projected, non-negative) steps on rho, then a Levenberg-Marquardt step
on theta with rho fixed (Jacobian by forward-mode autodiff through the vectorial PSF), accepted only if the loss
decreases (method='lm', default); method='adam' uses Adam steps with the gradient at the current rho instead.
theta starts at the given PSF's coefficients (e.g. 0 plus a known astigmatic bias); rho starts from a non-negative
least-squares fit at that theta.

Weights: w = 1 / Var(G_hat) per entry, e.g. from CumulantAccumulator.bootstrap (smoothed over pixels), or None
(uniform per separation).

This is the real-space variable projection of theory note section 6, step 3 (the Fourier closed-form elimination of
rho is not needed: the model is a small convolution and rho >= 0 is kept throughout).
"""
import torch
from torch_psf.sofi.model import GridPSF, kernels, model_G, model_G_adjoint


def smooth_variance(V, k=5):
    """Box-smooth per-entry variances [Nd, H, W] (NaN = invalid) over pixels, per separation."""
    m = torch.isfinite(V)
    Vz = torch.where(m, V, torch.zeros_like(V))
    ker = torch.ones(1, 1, k, k, device=V.device, dtype=V.dtype)
    num = torch.nn.functional.conv2d(Vz[:, None], ker, padding=k // 2)[:, 0]
    den = torch.nn.functional.conv2d(m[:, None].to(V.dtype), ker, padding=k // 2)[:, 0]
    return torch.where(m, num / den.clamp(min=1), torch.full_like(V, float('nan')))


def cumulant_weights(G, mask, var=None, var_floor_rel=0.02):
    """Normalized inverse-variance weights w [Nd, H, W] (mean 1 over valid entries) and optional pre-normalization mean
    w_mean (None when var is None). When var is given and var_floor_rel > 0, each separation's variance is floored at
    var_floor_rel * quantile(var_k, 0.90) so empty dark corners cannot 1000x overweight bright blinking structures
    while uniform-density ROIs are untouched."""
    Nd = G.shape[0]
    ok = mask & torch.isfinite(G)
    Gh = torch.where(ok, G, torch.zeros_like(G)).double()
    if not ok.any():
        return Gh, torch.zeros_like(Gh), None
    if var is None:
        sc = torch.stack([Gh[k][ok[k]].var(correction=0).clamp(min=1e-30) if ok[k].any()
                          else torch.ones((), device=G.device, dtype=torch.float64) for k in range(Nd)])
        w = ok.double() / sc[:, None, None]
        w_mean = None
    else:
        valid = ok & torch.isfinite(var) & (var > 0)
        if not valid.any():
            return Gh, torch.zeros_like(Gh), None
        v_eff = var.double().clone()
        if var_floor_rel and var_floor_rel > 0:
            for k in range(Nd):
                mk = valid[k]
                if mk.any():
                    v_ref = float(torch.quantile(v_eff[k][mk], 0.90))
                    v_floor = max(1e-30, float(var_floor_rel) * v_ref)
                    v_eff[k] = v_eff[k].clamp(min=v_floor)
        w = torch.where(valid, 1.0 / v_eff.clamp(min=1e-30), torch.zeros_like(v_eff))
        w_mean = float(w[valid].mean().clamp(min=1e-30))
        w = w / w_mean
        return Gh, w, w_mean
    return Gh, w / w[ok].mean().clamp(min=1e-30), w_mean


class CumulantFit:
    def __init__(self, psf, Q=13, os=2, z_layers=(0.0,), focus=None, fit_dz=True, fit=None, device=None,
                 var_floor_rel=0.02, z_prior_sd=None, nuisance=True):
        """psf: VectorialPSF with the optics and the starting coefficients. fit: indices into psf.zcoef to estimate
        (default all). var_floor_rel: per-separation variance floor relative to the 90th percentile (guards against
        empty dark background corners dominating 1/var). z_prior_sd: optional Gaussian prior std (waves) on zcoef in
        chi^2 units. nuisance: include global (dx, dy, scale) tangent columns in LM to profile out coma-shift and
        defocus-scale coupling."""
        self.gp = GridPSF(psf, Q, os, z_layers, focus)
        self.Q, self.os = Q, os
        self.fit_dz = fit_dz
        self.var_floor_rel = float(var_floor_rel)
        self.z_prior_sd = None if z_prior_sd is None else float(z_prior_sd)
        self.nuisance = bool(nuisance)
        self.dev = self.gp.dev
        nz = len(psf.zcoef)
        self.fit_idx = torch.arange(nz, device=self.dev) if fit is None else torch.as_tensor(fit, device=self.dev)
        self.history = []

    def _K(self, zc, dz, D, dx=0.0, dy=0.0):
        return kernels(self.gp.h(zc, dz, dx, dy).double(), D)

    def _lipschitz(self, K, w, shape, iters=30):
        x = torch.rand(shape, device=self.dev, dtype=torch.float64)
        for _ in range(iters):
            y = model_G_adjoint(w * model_G(x, K), K)
            lam = y.norm() / x.norm().clamp(min=1e-30)
            x = y / y.norm().clamp(min=1e-30)
        return max(2 * float(lam) * 1.05, 1e-12)

    def _fista(self, rho, K, Gh, w, L, n):
        """n projected FISTA steps on rho >= 0 for fixed K."""
        x, y, t = rho, rho, 1.0
        for _ in range(n):
            r = model_G(y, K) - Gh
            grad = 2 * model_G_adjoint(w * r, K)
            xn = (y - grad / L).clamp(min=0)
            tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
            y = xn + (t - 1) / tn * (xn - x)
            x, t = xn, tn
        return x

    def fit(self, G, mask, var=None, n_outer=None, n_inner=None, n_init=300, lr=3e-3, lr_end=3e-4, D=None,
            verbose=False, method='lm', tol=1e-7, log=None, stop=None):
        if method == 'lm':
            return self.fit_lm(G, mask, var, n_outer or 40, n_inner or 60, n_init, D, verbose, tol, log, stop)
        n_outer, n_inner = n_outer or 400, n_inner or 10
        """G [Nd, H, W] (NaN where invalid), mask [Nd, H, W] bool, var [Nd, H, W] entry variances or None.
        Returns dict(zcoef [nz] (all coefficients, fitted ones updated), dz (um), rho, loss)."""
        dev = self.dev
        Nd, H, W = G.shape
        Gh, w, w_mean = self._weights(G, mask, var)
        prior_scale = 0.0
        zc0 = self.gp.psf.zcoef.detach().clone()
        theta = torch.zeros(len(self.fit_idx) + 1, device=dev, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (lr_end / lr) ** (i / max(1, n_outer - 1)))

        def unpack():
            zc = zc0.clone()
            zc = zc.index_put((self.fit_idx,), zc0[self.fit_idx] + theta[:-1])
            dz = theta[-1] if self.fit_dz else theta[-1] * 0
            return zc, dz

        Np = self.gp.Np
        shape = (Np, H + self.Q - 1, W + self.Q - 1)
        with torch.no_grad():
            K = self._K(*unpack(), D)
            L = self._lipschitz(K, w, shape)
            rho = self._fista(torch.zeros(shape, device=dev, dtype=torch.float64), K, Gh, w, L, n_init)
            if self.z_prior_sd is not None and self.z_prior_sd > 0:
                f0_data = float((w * (model_G(rho, K) - Gh) ** 2).sum())
                n_valid = max(1, int((w > 0).sum()))
                base_var = max(1.0 / w_mean, f0_data / n_valid) if w_mean is not None else (f0_data / n_valid)
                prior_scale = (base_var * Nd) / (self.z_prior_sd ** 2)
        for it in range(n_outer):
            with torch.no_grad():
                K = self._K(*unpack(), D)
                if it % 50 == 0:
                    L = self._lipschitz(K, w, shape)
                rho = self._fista(rho, K, Gh, w, L, n_inner)
            opt.zero_grad()
            zc, dz = unpack()
            r = model_G(rho, self._K(zc, dz, D)) - Gh
            loss = (w * r * r).sum()
            if prior_scale > 0:
                loss = loss + prior_scale * (zc[self.fit_idx].double() ** 2).sum()
            loss.backward()
            opt.step()
            sched.step()
            if it % 20 == 0 or it == n_outer - 1:
                self.history.append(dict(it=it, loss=float(loss.detach()), theta=theta.detach().cpu().numpy().copy()))
                if verbose:
                    print(f'  it {it:4d} loss {float(loss):.6e}')
        zc, dz = unpack()
        return dict(zcoef=zc.detach(), dz=float(dz), rho=rho, loss=float(loss), w=w)

    def _weights(self, G, mask, var):
        return cumulant_weights(G, mask, var, var_floor_rel=self.var_floor_rel)

    def fit_lm(self, G, mask, var=None, n_outer=40, n_inner=60, n_init=300, D=None, verbose=False, tol=1e-7,
               log=None, stop=None):
        from torch.func import jvp
        dev = self.dev
        Nd, H, W = G.shape
        Gh, w, w_mean = self._weights(G, mask, var)
        sw = torch.sqrt(w)
        prior_scale = 0.0
        zc0 = self.gp.psf.zcoef.detach().clone()
        nf = len(self.fit_idx)
        nt = nf + (1 if self.fit_dz else 0)
        nu = nt + (3 if self.nuisance else 0)
        theta = torch.zeros(nt, device=dev, dtype=torch.float32)

        def unpack(th):
            zc = zc0.index_put((self.fit_idx,), zc0[self.fit_idx] + th[:nf])
            dz = th[-1] if self.fit_dz else torch.zeros((), device=dev, dtype=th.dtype)
            return zc, dz

        def resid_u(u, rho):
            zc, dz = unpack(u[:nt])
            if self.nuisance:
                dx, dy, ds = u[nt], u[nt + 1], u[nt + 2]
            else:
                dx = dy = ds = 0.0
            return sw * ((1.0 + ds) * model_G(rho, self._K(zc, dz, D, dx, dy)) - Gh)

        def total_loss(u, rho):
            r = resid_u(u, rho)
            val = float((r * r).sum())
            if prior_scale > 0:
                zc, _ = unpack(u[:nt])
                val += prior_scale * float((zc[self.fit_idx].double() ** 2).sum())
            return val

        def pad_u(th, dx=0.0, dy=0.0, ds=0.0):
            if not self.nuisance:
                return th
            return torch.cat([th, torch.tensor([dx, dy, ds], device=dev, dtype=th.dtype)])

        Np = self.gp.Np
        shape = (Np, H + self.Q - 1, W + self.Q - 1)
        K = self._K(*unpack(theta), D)
        L = self._lipschitz(K, w, shape)
        rho = self._fista(torch.zeros(shape, device=dev, dtype=torch.float64), K, Gh, w, L, n_init)
        if self.z_prior_sd is not None and self.z_prior_sd > 0:
            # Empirical-Bayes quasi-likelihood scaling: accounts for both Nd-separation pixel redundancy and
            # empirical overdispersion (f0_data / N_valid), and is invariant to ADU vs photon scaling.
            f0_data = float((resid_u(pad_u(theta), rho) ** 2).sum())
            n_valid = max(1, int((w > 0).sum()))
            base_var = max(1.0 / w_mean, f0_data / n_valid) if w_mean is not None else (f0_data / n_valid)
            prior_scale = (base_var * Nd) / (self.z_prior_sd ** 2)
        lam = 1e-3
        loss = total_loss(pad_u(theta), rho)
        sym_broken = False
        if nt == 0:
            zc, dz = unpack(theta)
            return dict(zcoef=zc.detach(), dz=float(dz), rho=rho, loss=loss, w=w)
        for it in range(n_outer):
            u0 = pad_u(theta)
            r0 = resid_u(u0, rho)
            cols = []
            for k in range(nu):
                e = torch.zeros(nu, device=dev, dtype=u0.dtype)
                e[k] = 1.0
                cols.append(jvp(lambda u: resid_u(u, rho), (u0,), (e,))[1].double().reshape(-1))
            Jm = torch.stack(cols, 1)                                  # [Ndata, nu] float64
            JtJ = Jm.T @ Jm
            Jtr = Jm.T @ r0.double().reshape(-1)
            if prior_scale > 0:
                zc_cur, _ = unpack(theta)
                JtJ[:nf, :nf].diagonal().add_(prior_scale)
                Jtr[:nf].add_(prior_scale * zc_cur[self.fit_idx].double())

            diag = torch.diag(JtJ)
            d_max_th = diag[:nt].max().clamp(min=1e-30)

            # Detect exact symmetric cold-start saddle (e.g. zcoef=0, z=0 with n_med >= n_imm where |J_even| ~ 1e-8):
            # break the dz=0 / even-mode saddle once after odd modes have had a chance to move (it == 1), or at it == 0
            # if ALL theta modes are degenerate.
            degen_th = diag[:nt] < (1e-10 * d_max_th)
            if (not sym_broken) and it <= 1 and degen_th.any() and (it == 1 or degen_th.all()):
                sym_broken = True
                probe_idx = nt - 1 if self.fit_dz else int(torch.where(degen_th)[0][0])
                probe_mag = 0.05 if (self.fit_dz and probe_idx == nt - 1) else 0.01
                best_p = None
                for sgn in (+1.0, -1.0):
                    th_p = theta.clone()
                    th_p[probe_idx] = th_p[probe_idx] + sgn * probe_mag
                    Kp = self._K(*unpack(th_p), D)
                    Lp = self._lipschitz(Kp, w, shape, iters=15)
                    rp = self._fista(rho, Kp, Gh, w, Lp, n_inner)
                    fp = total_loss(pad_u(th_p), rp)
                    if best_p is None or fp < best_p[0]:
                        best_p = (fp, th_p, rp, Lp)
                # Accept the better-scoring probe to escape the exact zero-gradient saddle
                if best_p is not None:
                    loss, theta, rho, L = best_p
                    lam = 1e-2
                    continue

            # Hybrid additive + multiplicative LM damping (prevents cond(A) ~ 1e16 when some columns vanish)
            d_floor = torch.full_like(diag, 1e-6 * d_max_th)
            if self.nuisance:
                d_max_nu = diag[nt:].max().clamp(min=1e-30)
                d_floor[nt:] = 1e-6 * d_max_nu
            d_eff = torch.clamp(diag, min=d_floor)

            f0 = total_loss(u0, rho)
            # Apples-to-apples baseline for coupled acceptance: give current theta the exact same n_inner FISTA steps
            # from the same starting rho so a bad theta step can never sneak past via free extra FISTA convergence!
            K_cur = self._K(*unpack(theta), D)
            L_cur = self._lipschitz(K_cur, w, shape, iters=15)
            rho_base = self._fista(rho, K_cur, Gh, w, L_cur, n_inner)
            f0_base = total_loss(u0, rho_base)

            accepted = False
            step_norm = 0.0
            for _ in range(8):
                A = JtJ + lam * torch.diag(d_eff)
                try:
                    step_all = -torch.linalg.solve(A, Jtr)
                except RuntimeError:
                    step_all = -torch.linalg.lstsq(A, Jtr).solution
                if not torch.isfinite(step_all).all():
                    lam = min(lam * 4.0, 1e6)
                    continue
                # Trust-region clamp preserving step direction
                ratio = 1.0
                if nf > 0:
                    ratio = max(ratio, float(step_all[:nf].abs().max()) / 0.05)
                if self.fit_dz:
                    ratio = max(ratio, abs(float(step_all[nt - 1])) / 0.15)
                if self.nuisance:
                    ratio = max(ratio, abs(float(step_all[nt])) / 0.35,
                                abs(float(step_all[nt + 1])) / 0.35,
                                abs(float(step_all[nt + 2])) / 0.5)
                if ratio > 1.0:
                    step_all = step_all / ratio

                step_th = step_all[:nt]
                th_new = theta + step_th.to(theta.dtype)
                if self.nuisance:
                    u_cand = pad_u(th_new, float(step_all[nt]), float(step_all[nt + 1]), float(step_all[nt + 2]))
                else:
                    u_cand = th_new
                f1_shift = total_loss(u_cand, rho)
                if f1_shift < f0:
                    # Re-solve rho at (th_new, dx=dy=ds=0) from the SAME starting rho with fresh Lipschitz constant,
                    # and accept ONLY if it beats f0_base (strictly apples-to-apples coupled objective decrease!).
                    K_new = self._K(*unpack(th_new), D)
                    L_new = self._lipschitz(K_new, w, shape, iters=15)
                    rho_new = self._fista(rho, K_new, Gh, w, L_new, n_inner)
                    f1_true = total_loss(pad_u(th_new), rho_new)
                    if f1_true < f0_base:
                        theta, rho, L = th_new, rho_new, L_new
                        lam = max(lam / 3.0, 1e-6)
                        step_norm = float(step_th.norm())
                        new = f1_true
                        accepted = True
                        break
                lam = min(lam * 4.0, 1e6)

            if not accepted:
                rho, L = rho_base, L_cur
                new = f0_base

            self.history.append(dict(it=it, loss=new, theta=theta.cpu().numpy().copy(), lam=lam, accepted=accepted))
            if verbose:
                print(f'  it {it:3d} loss {new:.6e} lam {lam:.1e} |step| {step_norm:.2e} acc={accepted}')
            if log is not None:
                log(it, new, 0.0)
            if stop is not None and stop():
                break
            if (accepted and abs(loss - new) < tol * max(loss, 1e-30) and step_norm < 1e-5) or (not accepted and lam >= 1e6):
                break
            loss = new
        zc, dz = unpack(theta)
        return dict(zcoef=zc.detach(), dz=float(dz), rho=rho, loss=loss, w=w)
