"""
PECN (Physics-Embedded Correction Network) Model
=================================================
Core model definitions and training functions.
Physics IS the forward pass; NN only learns correction factors.

Design variables (5): L2, R2, L3, R3, t   (L4=109mm, R4=30mm fixed)
Outputs: deform_mm, mass_kg, stress_MPa
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Physical constants
E_PA   = 70e9       # Young's modulus (Pa), Al 6061
RHO_   = 2700.0     # density (kg/m^3)
G_     = 9.80665    # gravitational acceleration
F_PAY_ = 49.0       # payload force (N)

# Fixed geometric parameters
L4_MM  = 109.0      # J4 wrist length [mm]
R4_MM  = 30.0       # J4 wrist radius [mm]

OUT_COLS = ['deform_mm', 'mass_kg', 'stress_MPa']


def compute_beam_deform_raw(X_mm):
    """Pure beam-theory tip deformation (mm), no learned K corrections.

    Input: [N, 5] = (L2, R2, L3, R3, t) in mm (numpy).
    Used to normalise the DeformNet target to a correction ratio ~ 1.0.
    """
    L2 = X_mm[:, 0] * 1e-3; R2 = X_mm[:, 1] * 1e-3
    L3 = X_mm[:, 2] * 1e-3; R3 = X_mm[:, 3] * 1e-3
    t  = X_mm[:, 4] * 1e-3
    L4 = L4_MM * 1e-3; R4 = R4_MM * 1e-3

    def _props(R, t):
        D = 2 * R
        d = D - 2 * t
        A = np.pi / 4 * (D**2 - d**2)
        I = np.pi / 64 * (D**4 - d**4)
        return A, I

    A2, I2 = _props(R2, t); A3, I3 = _props(R3, t); A4, I4 = _props(R4, t)
    m4 = RHO_ * A4 * L4; m3 = RHO_ * A3 * L3
    w2 = RHO_ * A2 * G_; w3 = RHO_ * A3 * G_; w4 = RHO_ * A4 * G_
    F4 = F_PAY_
    F3 = F_PAY_ + m4 * G_
    F2 = F_PAY_ + (m3 + m4) * G_
    d4 = (F4 * L4**3 / (3 * E_PA * I4) + w4 * L4**4 / (8 * E_PA * I4)) * 1e3
    d3 = (F3 * L3**3 / (3 * E_PA * I3) + w3 * L3**4 / (8 * E_PA * I3)) * 1e3
    d2 = (F2 * L2**3 / (3 * E_PA * I2) + w2 * L2**4 / (8 * E_PA * I2)) * 1e3
    return d2 + d3 + d4


# ============================================================
# Normalizer
# ============================================================
class Normalizer:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_  = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X):
        return X * self.std_ + self.mean_

    def save(self, path):
        np.savez(path, mean=self.mean_, std=self.std_)

    def load(self, path):
        d = np.load(path)
        self.mean_, self.std_ = d['mean'], d['std']
        return self


# ============================================================
# Physics feature augmentation
# ============================================================
def compute_physics_features(X_mm):
    """Append section moduli S2, S3 as physics features.
    [N, 5] -> [N, 7].  S4 is constant (R4=30mm fixed) so omitted.
    """
    if isinstance(X_mm, torch.Tensor):
        R2 = X_mm[:, 1] * 1e-3; R3 = X_mm[:, 3] * 1e-3
        t  = X_mm[:, 4] * 1e-3
        def _sm(R, t):
            D = 2 * R
            d = D - 2 * t
            return (torch.pi / 64 * (D**4 - d**4) / R) * 1e9
        return torch.cat([X_mm, _sm(R2, t).unsqueeze(1),
                          _sm(R3, t).unsqueeze(1)], dim=1)
    else:
        R2 = X_mm[:, 1] * 1e-3; R3 = X_mm[:, 3] * 1e-3
        t  = X_mm[:, 4] * 1e-3
        def _sm(R, t):
            D = 2 * R
            d = D - 2 * t
            return (np.pi / 64 * (D**4 - d**4) / R) * 1e9
        return np.hstack([X_mm, _sm(R2, t)[:, None],
                          _sm(R3, t)[:, None]])


# ============================================================
# Network components
# ============================================================
class CorrectionNet(nn.Module):
    """Learns physics correction factors K_I, K_sigma, K_d, K_m per link."""
    def __init__(self, in_dim=7, hidden=128, n_layers=3):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 12)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_norm7):
        raw = self.net(x_norm7)
        K_I     = 0.3 + 2.7 * torch.sigmoid(raw[:, 0:3])
        K_sigma = 0.5 + 2.5 * torch.sigmoid(raw[:, 3:6])
        K_d     = 0.3 + 2.7 * torch.sigmoid(raw[:, 6:9])
        K_m     = 0.5 + 1.5 * torch.sigmoid(raw[:, 9:12])
        return K_I, K_sigma, K_d, K_m


class ResidualHead(nn.Module):
    """Per-output residual correction on top of physics prediction."""
    def __init__(self, in_dim=7, hidden=32, n_layers=2):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DeformNet(nn.Module):
    """Dedicated deformation predictor.
    Input: normalized features + beam deform.
    When used with LF base, outputs a RESIDUAL correction (init near zero)."""
    def __init__(self, in_dim=8, hidden=128, n_layers=3, zero_init=False):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ============================================================
# Full PECN Model
# ============================================================
class PECNModel(nn.Module):
    """Physics-Embedded Correction Network.

    Architecture:
      - CorrectionNet: learns K_I, K_sigma, K_d per link
      - DeformNet: dedicated deformation predictor (beam deform + LF deform as features)
      - ResidualHead x2: small corrections for mass and stress

    Design variables (5): L2, R2, L3, R3, t
    Physics features (2): S2, S3  -> augmented dim = 7
    """
    def __init__(self, hidden=128, n_layers=3, use_lf_deform=False, log_stress=True):
        super().__init__()
        self.use_lf_deform = use_lf_deform
        self.log_stress = log_stress
        self.correction = CorrectionNet(in_dim=7, hidden=hidden, n_layers=n_layers)
        # DeformNet input: 7 (norm) + 1 (beam deform) + 3 (all LF outputs, optional)
        deform_in = 11 if use_lf_deform else 8
        self.deform_net = DeformNet(in_dim=deform_in, hidden=128, n_layers=4)
        self.res_mass   = ResidualHead(in_dim=7, hidden=64, n_layers=3)   # no phys mass (CorrNet mass R2=0.32, too noisy)
        self.res_stress = ResidualHead(in_dim=8, hidden=64, n_layers=3)  # +1 for phys stress input

    def forward(self, x_norm7, x_raw_mm, lf_preds=None):
        K_I, K_sigma, K_d, K_m = self.correction(x_norm7)
        physics_out = self._beam_corrected(x_raw_mm, K_I, K_sigma, K_d, K_m)

        # Deformation: direct prediction with beam deform (+ all LF outputs) as features
        beam_deform = physics_out[:, 0:1].detach()
        if self.use_lf_deform and lf_preds is not None:
            deform_input = torch.cat([x_norm7, beam_deform, lf_preds], dim=1)
        else:
            deform_input = torch.cat([x_norm7, beam_deform], dim=1)
        deform_pred = self.deform_net(deform_input)

        # Stress: physics backbone + residual (with physics stress as extra feature)
        mass_pred   = physics_out[:, 1] + self.res_mass(x_norm7)
        if self.log_stress:
            log_phys = torch.log(physics_out[:, 2:3].clamp(min=1e-6)).detach()
            stress_pred = torch.log(physics_out[:, 2].clamp(min=1e-6)) + \
                          self.res_stress(torch.cat([x_norm7, log_phys], dim=1))
        else:
            phys_stress = physics_out[:, 2:3].detach()
            stress_pred = physics_out[:, 2] + self.res_stress(torch.cat([x_norm7, phys_stress], dim=1))

        return torch.stack([deform_pred, mass_pred, stress_pred], dim=1)

    def _beam_corrected(self, x_mm, K_I, K_sigma, K_d, K_m=None):
        """Corrected beam theory. x_mm: [N, 5] = (L2, R2, L3, R3, t) in mm."""
        L2 = x_mm[:, 0] * 1e-3; R2 = x_mm[:, 1] * 1e-3
        L3 = x_mm[:, 2] * 1e-3; R3 = x_mm[:, 3] * 1e-3
        t  = x_mm[:, 4] * 1e-3
        L4 = L4_MM * 1e-3; R4 = R4_MM * 1e-3

        def props(R, t):
            D = 2 * R
            d = D - 2 * t
            return torch.pi / 4 * (D**2 - d**2), torch.pi / 64 * (D**4 - d**4)

        A2, I2n = props(R2, t); A3, I3n = props(R3, t); A4, I4n = props(R4, t)
        I2 = I2n * K_I[:, 0]; I3 = I3n * K_I[:, 1]; I4 = I4n * K_I[:, 2]

        m2 = RHO_ * A2 * L2; m3 = RHO_ * A3 * L3; m4 = RHO_ * A4 * L4
        if K_m is not None:
            m2 = m2 * K_m[:, 0]; m3 = m3 * K_m[:, 1]; m4 = m4 * K_m[:, 2]
        w2 = RHO_ * A2 * G_;  w3 = RHO_ * A3 * G_;  w4 = RHO_ * A4 * G_
        F4 = F_PAY_; F3 = F_PAY_ + m4 * G_; F2 = F_PAY_ + (m3 + m4) * G_

        M4 = F4 * L4 + w4 * L4**2 / 2
        M3 = F3 * L3 + w3 * L3**2 / 2
        M2 = F2 * L2 + w2 * L2**2 / 2
        s4 = K_sigma[:, 2] * M4 * R4 / I4 / 1e6
        s3 = K_sigma[:, 1] * M3 * R3 / I3 / 1e6
        s2 = K_sigma[:, 0] * M2 * R2 / I2 / 1e6
        stresses = torch.stack([s2, s3, s4], dim=1)
        stress_max = torch.logsumexp(stresses * 20.0, dim=1) / 20.0

        d4 = K_d[:, 2] * (F4 * L4**3 / (3 * E_PA * I4) + w4 * L4**4 / (8 * E_PA * I4)) * 1e3
        d3 = K_d[:, 1] * (F3 * L3**3 / (3 * E_PA * I3) + w3 * L3**4 / (8 * E_PA * I3)) * 1e3
        d2 = K_d[:, 0] * (F2 * L2**3 / (3 * E_PA * I2) + w2 * L2**4 / (8 * E_PA * I2)) * 1e3

        return torch.stack([d2 + d3 + d4, m2 + m3 + m4, stress_max], dim=1)

    def get_corrections(self, x_norm7):
        K_I, K_sigma, K_d, K_m = self.correction(x_norm7)
        return {'K_I': K_I.detach().cpu().numpy(),
                'K_sigma': K_sigma.detach().cpu().numpy(),
                'K_d': K_d.detach().cpu().numpy(),
                'K_m': K_m.detach().cpu().numpy()}


# ============================================================
# Training
# ============================================================
def _get_lf_preds(lf_model, lf_norm_x, lf_norm_y, X_mm):
    """Get all 3 LF network predictions in raw units. Returns numpy [N,3]."""
    lf_model.eval()
    with torch.no_grad():
        xn = torch.tensor(lf_norm_x.transform(X_mm),
                          dtype=torch.float32).to(DEVICE)
        pred_norm = lf_model(xn).cpu().numpy()
    return lf_norm_y.inverse_transform(pred_norm)


def train_pecn(X_tr, Y_tr, X_va, Y_va, epochs=3000, lr=1e-3, seed=42,
               noise_std=0.0, loss_weights=None,
               lf_model=None, lf_norm_x=None, lf_norm_y=None):
    """Train one PECN model.

    X_tr, X_va: [N, 5] in mm (L2, R2, L3, R3, t).
    Y_tr, Y_va: [N, 3] = [deform_mm, mass_kg, stress_MPa].
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_lf = lf_model is not None
    Xtr_7 = compute_physics_features(X_tr)
    Xva_7 = compute_physics_features(X_va)
    norm_x = Normalizer().fit(Xtr_7)

    Xtr_n = torch.tensor(norm_x.transform(Xtr_7), dtype=torch.float32).to(DEVICE)
    Xtr_r = torch.tensor(X_tr, dtype=torch.float32).to(DEVICE)
    Ytr   = torch.tensor(Y_tr, dtype=torch.float32).to(DEVICE)
    Xva_n = torch.tensor(norm_x.transform(Xva_7), dtype=torch.float32).to(DEVICE)
    Xva_r = torch.tensor(X_va, dtype=torch.float32).to(DEVICE)
    Yva   = torch.tensor(Y_va, dtype=torch.float32).to(DEVICE)

    # Correction-ratio target: deform_FEA / deform_beam  (range ~0.8-1.3)
    beam_raw_tr = compute_beam_deform_raw(X_tr)
    beam_raw_va = compute_beam_deform_raw(X_va)
    Ytr[:, 0] = Ytr[:, 0] / torch.tensor(beam_raw_tr, dtype=torch.float32).to(DEVICE)
    Yva[:, 0] = Yva[:, 0] / torch.tensor(beam_raw_va, dtype=torch.float32).to(DEVICE)

    # Log-transform stress target for better relative accuracy in low-stress region
    Ytr[:, 2] = torch.log(Ytr[:, 2].clamp(min=1e-6))
    Yva[:, 2] = torch.log(Yva[:, 2].clamp(min=1e-6))

    # LF predictions [N,3] as features for DeformNet
    lf_tr = lf_va = None
    if use_lf:
        lf_tr = torch.tensor(_get_lf_preds(lf_model, lf_norm_x, lf_norm_y, X_tr),
                              dtype=torch.float32).to(DEVICE)
        lf_va = torch.tensor(_get_lf_preds(lf_model, lf_norm_x, lf_norm_y, X_va),
                              dtype=torch.float32).to(DEVICE)

    if noise_std > 0:
        y_scale = Ytr.std(dim=0, keepdim=True)
        Ytr = Ytr + noise_std * y_scale * torch.randn_like(Ytr)

    if loss_weights is None:
        loss_weights = [2.0, 2.0, 3.0]
    w = torch.tensor(loss_weights, dtype=torch.float32).to(DEVICE)

    model = PECNModel(hidden=128, n_layers=3, use_lf_deform=use_lf).to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val, best_state = 1e9, None
    patience, wait = 300, 0
    for ep in range(1, epochs + 1):
        model.train()
        pred = model(Xtr_n, Xtr_r, lf_tr)
        loss = ((pred - Ytr)**2 * w).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                vl = ((model(Xva_n, Xva_r, lf_va) - Yva)**2 * w).mean().item()
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 10
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, norm_x, best_val


def predict_pecn(model, norm_x, X_test,
                 lf_model=None, lf_norm_x=None, lf_norm_y=None):
    """Run inference for a single PECN model. Returns numpy [N, 3]."""
    model.eval()
    Xtest_7 = compute_physics_features(X_test)
    lf_def = None
    if model.use_lf_deform and lf_model is not None:
        lf_def = torch.tensor(_get_lf_preds(lf_model, lf_norm_x, lf_norm_y, X_test),
                               dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        xn = torch.tensor(norm_x.transform(Xtest_7), dtype=torch.float32).to(DEVICE)
        xr = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        result = model(xn, xr, lf_def).cpu().numpy()
        result[:, 0] = result[:, 0] * compute_beam_deform_raw(X_test)  # ratio -> mm
        if hasattr(model, 'log_stress') and model.log_stress:
            result[:, 2] = np.exp(result[:, 2])  # log -> MPa
        return result


def train_pecn_ensemble(X_tr, Y_tr, X_va, Y_va, n_ens=5, fold_i=0,
                        epochs=3000,
                        lf_model=None, lf_norm_x=None, lf_norm_y=None):
    """Train a diverse PECN ensemble.

    Diversity via: 80% subsample + noise + lr jitter.
    """
    noise_stds = [0.0, 0.01, 0.02, 0.01, 0.02]
    lr_jitter  = [1e-3, 8e-4, 1.2e-3, 9e-4, 1.1e-3]
    models, norms, val_losses = [], [], []

    for k in range(n_ens):
        rng_k = np.random.RandomState(fold_i * 1000 + k * 7)
        sub_size = int(0.8 * len(X_tr))
        sub_idx  = rng_k.choice(len(X_tr), size=sub_size, replace=False)
        m, nx, bv = train_pecn(
            X_tr[sub_idx], Y_tr[sub_idx], X_va, Y_va,
            epochs=epochs, lr=lr_jitter[k],
            seed=fold_i * 1000 + k * 100,
            noise_std=noise_stds[k],
            lf_model=lf_model, lf_norm_x=lf_norm_x, lf_norm_y=lf_norm_y)
        models.append(m)
        norms.append(nx)
        val_losses.append(bv)

    return models, norms, val_losses


def predict_pecn_ensemble(models, norms, X_test,
                          lf_model=None, lf_norm_x=None, lf_norm_y=None,
                          Y_va=None, models_va_preds=None):
    """Ensemble predictions with per-output validation-weighted averaging."""
    preds = np.stack([predict_pecn(m, nx, X_test,
                                    lf_model, lf_norm_x, lf_norm_y)
                      for m, nx in zip(models, norms)])  # [n_ens, N, 3]

    if Y_va is not None and models_va_preds is not None:
        va_stack = np.stack(models_va_preds)
        mu = np.zeros_like(preds[0])
        sig = np.zeros_like(preds[0])
        for j in range(3):
            rmses = np.array([np.sqrt(np.mean((va_stack[k, :, j] - Y_va[:, j])**2))
                              for k in range(len(models))])
            w = 1.0 / (rmses + 1e-12)
            w = w / w.sum()
            mu[:, j] = np.average(preds[:, :, j], axis=0, weights=w)
            sig[:, j] = np.sqrt(np.average(
                (preds[:, :, j] - mu[:, j])**2, axis=0, weights=w))
        return mu, sig
    else:
        mu  = preds.mean(axis=0)
        sig = preds.std(axis=0)
        return mu, sig


def temperature_scale(models, norms, X_va, Y_va,
                      lf_model=None, lf_norm_x=None, lf_norm_y=None):
    """Compute temperature scaling factors on validation set."""
    mu, sig = predict_pecn_ensemble(models, norms, X_va,
                                     lf_model, lf_norm_x, lf_norm_y)
    T_scale = np.ones(3)
    for j in range(3):
        residuals = np.abs(Y_va[:, j] - mu[:, j])
        sg = sig[:, j] + 1e-12
        ratios = residuals / sg
        T_scale[j] = max(1.0, np.percentile(ratios, 95) / 1.4)
    return T_scale


# ============================================================
# Difficulty metric
# ============================================================
def difficulty_metric(X):
    """Structural slenderness: (L_total / R_min) / t
    X: [N, 5] = (L2, R2, L3, R3, t)
    """
    L_total = X[:, 0] + X[:, 2] + L4_MM
    R_min   = np.minimum(X[:, 1], np.minimum(X[:, 3], R4_MM))
    return (L_total / R_min) / X[:, 4]
