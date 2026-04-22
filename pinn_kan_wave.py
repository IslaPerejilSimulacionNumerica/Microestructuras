"""
PINNs con KAN — Ecuación de Ondas 1D con Microestructura
Control nulo de frontera: u_x(1,t) = f(t)
=================================================

EDP:  rho(x/eps) * u_tt - u_xx = 0,   x in (0,1), t in (0,T)
BCs:  u(0,t) = 0                        <- Dirichlet izquierda
      u_x(1,t) = f(t)                   <- control Neumann derecha  [APRENDER]
ICs:  u(x,0) = u0(x)                   <- posición inicial
      u_t(x,0) = 0                      <- velocidad inicial (reposo)
Obj:  u(x,T) ≈ 0  y  u_t(x,T) ≈ 0    <- controlabilidad nula

4 casos (cambiar CASE = 1 | 2 | 3 | 4):
  1 — rho=1,            u0=K*sin(pi*x)       homogéneo (caso base)
  2 — rho=2+sin(x/eps), u0=K*sin(pi*x)       microestructura en densidad
  3 — rho=1,            u0=K*sin(pi*x/eps)   microestructura en dato inicial
  4 — rho=2+sin(x/eps), u0=K*sin(pi*x/eps)  microestructura acoplada

ARQUITECTURA:
  Reemplaza MLP por KAN (Kolmogorov-Arnold Networks) con B-splines cúbicas.
  Cada "neurona" de KAN aprende una función univariada phi(x) en lugar de
  aplicar una activación fija. Esto proporciona mayor expresividad por
  parámetro y mejor interpretabilidad de las soluciones PDE.

  KAN layer:  y_j = sum_i [ w_base_ji * SiLU(x_i) + sum_k c_jik * B_k(x_i) ]
  donde B_k son B-splines de orden `spline_order` sobre una rejilla uniforme.
"""

# ============================================================
# IMPORTS
# ============================================================
import math
import time
import csv
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

warnings.filterwarnings('ignore')

# ── Reproducibilidad ─────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Dispositivo: {DEVICE}")


# ============================================================
# SECCIÓN 1: PARÁMETROS GLOBALES
# ============================================================

# ── Selección de caso ──────────────────────────────────────
CASE = 1    # ← cambiar a 1, 2, 3 o 4

K = 10.0    # amplitud del dato inicial

# Configuración por caso: (eps, T_final, rho_micro, u0_micro)
_CONFIGS = {
    1: (0.05,  3.5,  False, False),
    2: (0.05,  3.5,  True,  False),
    3: (0.05,  3.5,  False, True),
    4: (0.05, 10.0,  True,  True),
}
EPS, T_FINAL, RHO_MICRO, U0_MICRO = _CONFIGS[CASE]

_MICRO = RHO_MICRO or U0_MICRO  # ¿hay alguna microestructura?

# ── Fourier features ───────────────────────────────────────
# Incluso con KAN, el embedding de Fourier aleatorio ayuda a capturar
# la escala de frecuencia correcta para microestructuras finas (eps pequeño).
USE_FOURIER   = True
FOURIER_DIM   = 64     # KAN es más expresivo, suficiente con 64
FOURIER_SCALE = (math.pi / EPS) if _MICRO else 10.0

# ── Parámetros KAN ─────────────────────────────────────────
GRID_SIZE    = 5      # número de intervalos de la rejilla B-spline
SPLINE_ORDER = 3      # orden cúbico (C^2 continuo) → diferenciable 2 veces

# ── Entrenamiento ───────────────────────────────────────────
N_ADAM  = 1500
N_LBFGS = 0
LR_ADAM = 1e-3        # KAN necesita LR ligeramente menor que MLP

# ── Puntos de colocación ────────────────────────────────────
if _MICRO:
    N_INT = 500
    N_IC  = 100
    N_ICV = 100
    N_BC  = 50
    N_TC  = 50
    N_TCV = 50
    N_REG = 40
else:
    N_INT = 300
    N_IC  = 100
    N_ICV = 100
    N_BC  = 50
    N_TC  = 50
    N_TCV = 50
    N_REG = 40

# ── Arquitectura KAN ────────────────────────────────────────
# dims para u_net (sin contar embedding Fourier de entrada):
#   Con Fourier: [FOURIER_DIM] -> KAN_HIDDEN_U -> [1]
#   Sin Fourier: [2] -> KAN_HIDDEN_U -> [1]
KAN_HIDDEN_U = [48, 48]   # anchos de capas ocultas
KAN_HIDDEN_F = [32]        # capas para la red de control f(t)

# ── Pesos de la función de pérdida ──────────────────────────
W_PDE  = 1.0
W_IC   = 50.0
W_ICV  = 50.0
W_BC0  = 20.0
W_BC1  = 20.0
W_TC   = 100.0
W_TCV  = 100.0
W_REG  = 1e-3

RESULTS_DIR = Path("results_pinn_kan_wave")


# ============================================================
# SECCIÓN 2: FÍSICA
# ============================================================

def rho_func(x, eps: float, micro: bool):
    """
    Densidad: rho = 1 (homogéneo) o rho = 2+sin(x/eps) (microestructura).
    Propiedades (micro): min=1 > 0, max=3, media aritmética=2.
    """
    if micro:
        return 2.0 + torch.sin(x / eps)
    return torch.ones_like(x)


def u0_func(x, eps: float, micro: bool):
    """Dato inicial: suave K*sin(pi*x) u oscilante K*sin(pi*x/eps)."""
    if micro:
        return K * torch.sin(math.pi * x / eps)
    return K * torch.sin(math.pi * x)


def compute_rho_hom(eps: float, micro: bool, n_pts: int = 200_000) -> float:
    """Densidad homogeneizada (media armónica): rho_hom = 1 / <1/rho>."""
    if not micro:
        return 1.0
    y = torch.linspace(0.0, 2.0 * math.pi, n_pts)
    r = 2.0 + torch.sin(y)
    return 1.0 / (1.0 / r).mean().item()


# ============================================================
# SECCIÓN 3: REDES KAN
# ============================================================

class FourierEmbedding(nn.Module):
    """
    Embedding de Fourier aleatorio: (x,t) → [sin(B·z), cos(B·z)].
    Compatible con KAN: la salida es un vector de características reales
    que alimenta la primera capa KAN.
    """
    def __init__(self, input_dim: int, embed_dim: int, scale: float = 1.0):
        super().__init__()
        assert embed_dim % 2 == 0
        B = torch.randn(input_dim, embed_dim // 2) * scale
        self.register_buffer('B', B)

    def forward(self, x):
        proj = x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class KANLayer(nn.Module):
    """
    Capa KAN con B-splines univariadas aprendibles.

    Para cada par (entrada i, salida j) aprende una función:
        phi_ji(x_i) = w_base_ji * SiLU(x_i) + sum_k c_jik * B_k(tanh(x_i))

    donde B_k son bases B-spline de orden `spline_order` sobre una rejilla
    uniforme en [-1, 1].

    La componente SiLU (residual) garantiza que el gradiente nunca sea cero
    incluso lejos de los nodos de la rejilla, crucial para la convergencia
    de PINNs con derivadas de alto orden.

    Nota sobre diferenciabilidad:
        Las B-splines cúbicas son C^2 ⟹ la capa soporta create_graph=True
        y derivadas de segundo orden (necesario para u_tt y u_xx en la EDP).
    """

    def __init__(self, in_dim: int, out_dim: int,
                 grid_size: int = 5, spline_order: int = 3,
                 noise_init: float = 0.05):
        super().__init__()
        self.in_dim  = in_dim
        self.out_dim = out_dim
        self.grid_size    = grid_size
        self.spline_order = k = spline_order

        # Construir rejilla extendida en [-1, 1]
        # La rejilla extendida necesita k nodos extra en cada extremo para que
        # las B-splines de orden k estén definidas en todo [-1, 1].
        h_grid = 2.0 / grid_size
        grid_base = torch.linspace(-1.0, 1.0, grid_size + 1)
        left_ext  = -1.0 - h_grid * torch.arange(k, 0, -1)   # k nodos izq.
        right_ext =  1.0 + h_grid * torch.arange(1, k + 1)   # k nodos der.
        grid = torch.cat([left_ext, grid_base, right_ext])    # tamaño: G+2k+1
        # G = grid_size,  n_basis = G + k
        self.register_buffer('grid', grid)

        n_basis = grid_size + k   # número de funciones base B-spline

        # Pesos de spline: (out_dim, in_dim, n_basis)
        self.spline_weight = nn.Parameter(
            torch.randn(out_dim, in_dim, n_basis) * noise_init
        )

        # Pesos de la conexión residual SiLU: (out_dim, in_dim)
        self.base_weight = nn.Parameter(
            torch.randn(out_dim, in_dim) * noise_init
        )

    # ----------------------------------------------------------
    def _b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evalúa las n_basis funciones B-spline en los puntos x.

        Args:
            x: Tensor (N, in_dim) normalizado a [-1, 1].
        Returns:
            Tensor (N, in_dim, n_basis) con los valores de las bases.

        La recursión de Cox-de Boor:
            B_{j,0}(x) = 1 si t_j <= x < t_{j+1}, else 0
            B_{j,k}(x) = (x-t_j)/(t_{j+k}-t_j) * B_{j,k-1}(x)
                        + (t_{j+k+1}-x)/(t_{j+k+1}-t_{j+1}) * B_{j+1,k-1}(x)

        El gradiente fluye a través de los términos (x - t_j) y (t_{j+k+1} - x),
        no a través de las máscaras booleanas (que actúan como selección de
        intervalo). Esto garantiza autograd de 2.º orden.
        """
        x_exp = x.unsqueeze(-1)    # (N, in_dim, 1)
        g = self.grid              # (G + 2k + 1,)

        # Bases de orden 0: indicadores de intervalo (no diferenciables,
        # pero solo actúan como máscaras; el valor diferenciable viene
        # de los factores left/right en órdenes superiores).
        bases = ((x_exp >= g[:-1]) & (x_exp < g[1:])).to(x.dtype)
        # Frontera derecha: incluir x = 1.0
        bases[..., -1] = bases[..., -1] + (x_exp[..., 0] == g[-1]).to(x.dtype)

        # Recursión de Cox-de Boor hasta el orden spline_order
        for k in range(1, self.spline_order + 1):
            g_left  = g[:-k-1]      # t_j
            g_right = g[k:-1]       # t_{j+k}
            g_left2 = g[1:-k]       # t_{j+1}
            g_right2= g[k+1:]       # t_{j+k+1}

            denom_l = (g_right  - g_left ).clamp(min=1e-8)
            denom_r = (g_right2 - g_left2).clamp(min=1e-8)

            # Coeficientes left y right en la recursión
            c_left  = (x_exp - g_left)  / denom_l   # diferenciable en x
            c_right = (g_right2 - x_exp)/ denom_r   # diferenciable en x

            bases = c_left * bases[..., :-1] + c_right * bases[..., 1:]

        return bases  # (N, in_dim, n_basis)

    # ----------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, in_dim)  →  out: (N, out_dim)

        Pasos:
          1. Normalizar x a [-1, 1] con tanh para que quede en el dominio
             de la rejilla B-spline (la red aprende a escalar la entrada
             con la componente SiLU en coordenadas originales).
          2. Calcular bases B-spline de x_norm.
          3. Combinar: phi = base_weight ⊗ SiLU(x) + spline_weight ⊗ B(x_norm).
        """
        # Componente residual SiLU (en escala original, no normalizada)
        base_out = torch.einsum(
            'ni,oi->no',
            torch.nn.functional.silu(x),   # (N, in_dim)
            self.base_weight                # (out_dim, in_dim)
        )                                   # → (N, out_dim)

        # Componente spline (normalizada con tanh)
        x_norm  = torch.tanh(x)            # (N, in_dim) → [-1, 1]
        splines = self._b_splines(x_norm)  # (N, in_dim, n_basis)
        spline_out = torch.einsum(
            'nik,oik->no',
            splines,               # (N, in_dim, n_basis)
            self.spline_weight     # (out_dim, in_dim, n_basis)
        )                          # → (N, out_dim)

        return base_out + spline_out


class KAN(nn.Module):
    """
    Red KAN profunda: apila capas KANLayer con normalización LayerNorm.

    Estructura:
        [embedding Fourier (opt.)] → KANLayer → LayerNorm → ... → KANLayer

    La LayerNorm entre capas evita la explosión de activaciones, problema
    más relevante en KAN que en MLP tanh (que satura naturalmente).
    """

    def __init__(self, dims: list, grid_size: int = 5, spline_order: int = 3,
                 fourier_embed=None, output_dim: int = 1):
        """
        Args:
            dims:         lista de anchos de capas ocultas (sin entrada ni salida).
            grid_size:    nodos de la rejilla B-spline.
            spline_order: orden de la B-spline (3 = cúbica).
            fourier_embed: instancia de FourierEmbedding o None.
            output_dim:   dimensión de salida (1 para u y f).
        """
        super().__init__()
        self.fourier = fourier_embed

        # Dimensión de entrada tras embedding (o directa)
        if fourier_embed is not None:
            in_dim = fourier_embed.B.shape[1] * 2  # FOURIER_DIM
        else:
            in_dim = dims[0] if dims else 2
            dims   = dims[1:]  # en este caso dims incluye la entrada

        all_dims = [in_dim] + list(dims) + [output_dim]

        layers      = []
        layer_norms = []
        for i in range(len(all_dims) - 1):
            layers.append(
                KANLayer(all_dims[i], all_dims[i + 1],
                         grid_size=grid_size, spline_order=spline_order)
            )
            # LayerNorm después de cada capa excepto la última
            if i < len(all_dims) - 2:
                layer_norms.append(nn.LayerNorm(all_dims[i + 1]))

        self.layers      = nn.ModuleList(layers)
        self.layer_norms = nn.ModuleList(layer_norms)

    def forward(self, *args):
        z = torch.cat(args, dim=-1)  # concatenar (x, t) o solo (t,)
        if self.fourier is not None:
            z = self.fourier(z)

        for i, layer in enumerate(self.layers):
            z = layer(z)
            if i < len(self.layer_norms):
                z = self.layer_norms[i](z)

        return z


def build_networks():
    """Construye u_net y f_net como redes KAN."""
    if USE_FOURIER:
        ff = FourierEmbedding(2, FOURIER_DIM, FOURIER_SCALE).to(DEVICE)
        u_net = KAN(
            dims=KAN_HIDDEN_U,
            grid_size=GRID_SIZE,
            spline_order=SPLINE_ORDER,
            fourier_embed=ff,
            output_dim=1,
        ).to(DEVICE)
    else:
        # Sin Fourier: la entrada es [x, t] (2 dims)
        u_net = KAN(
            dims=[2] + KAN_HIDDEN_U,
            grid_size=GRID_SIZE,
            spline_order=SPLINE_ORDER,
            fourier_embed=None,
            output_dim=1,
        ).to(DEVICE)

    # f_net: entrada t (1D) → f(t) (1D)
    f_net = KAN(
        dims=[1] + KAN_HIDDEN_F,
        grid_size=GRID_SIZE,
        spline_order=SPLINE_ORDER,
        fourier_embed=None,
        output_dim=1,
    ).to(DEVICE)

    n_u = sum(p.numel() for p in u_net.parameters())
    n_f = sum(p.numel() for p in f_net.parameters())
    print(f"  u_net KAN: {n_u:,} params  "
          f"Fourier={USE_FOURIER}  scale={FOURIER_SCALE:.2f}  "
          f"grid={GRID_SIZE}  order={SPLINE_ORDER}")
    print(f"  f_net KAN: {n_f:,} params  "
          f"grid={GRID_SIZE}  order={SPLINE_ORDER}")
    return u_net, f_net


# ============================================================
# SECCIÓN 4: MUESTREO
# ============================================================

def sample_points(T: float) -> dict:
    """Genera puntos de colocación aleatorios para cada restricción."""
    x_int = torch.rand(N_INT, 1, device=DEVICE, requires_grad=True)
    t_int = (torch.rand(N_INT, 1, device=DEVICE) * T).requires_grad_(True)

    x_ic = torch.rand(N_IC, 1, device=DEVICE)
    t_ic = torch.zeros(N_IC, 1, device=DEVICE)

    x_icv = torch.rand(N_ICV, 1, device=DEVICE)
    t_icv = torch.zeros(N_ICV, 1, device=DEVICE).requires_grad_(True)

    x_bc0 = torch.zeros(N_BC, 1, device=DEVICE)
    t_bc0 = torch.rand(N_BC, 1, device=DEVICE) * T

    x_bc1 = torch.ones(N_BC, 1, device=DEVICE).requires_grad_(True)
    t_bc1 = torch.rand(N_BC, 1, device=DEVICE) * T

    x_tc = torch.rand(N_TC, 1, device=DEVICE)
    t_tc = torch.full((N_TC, 1), T, device=DEVICE)

    x_tcv = torch.rand(N_TCV, 1, device=DEVICE)
    t_tcv = torch.full((N_TCV, 1), T, device=DEVICE).requires_grad_(True)

    t_reg = torch.rand(N_REG, 1, device=DEVICE) * T

    return dict(
        x_int=x_int, t_int=t_int,
        x_ic=x_ic,   t_ic=t_ic,
        x_icv=x_icv, t_icv=t_icv,
        x_bc0=x_bc0, t_bc0=t_bc0,
        x_bc1=x_bc1, t_bc1=t_bc1,
        x_tc=x_tc,   t_tc=t_tc,
        x_tcv=x_tcv, t_tcv=t_tcv,
        t_reg=t_reg,
    )


# ============================================================
# SECCIÓN 5: DERIVADAS Y RESIDUO PDE
# ============================================================

def grad1(out, inp):
    """
    Primera derivada d(out)/d(inp) con create_graph=True.
    Las B-splines cúbicas son C^2 → esta función puede aplicarse dos veces
    para obtener derivadas de 2.º orden (u_tt, u_xx) a través de KAN.
    """
    return torch.autograd.grad(
        out, inp,
        grad_outputs=torch.ones_like(out),
        create_graph=True,
        retain_graph=True,
    )[0]


def compute_pde_residual(u_net, pts, eps: float, rho_micro: bool):
    """Residuo: R = rho(x/eps) * u_tt - u_xx."""
    x, t = pts['x_int'], pts['t_int']
    u    = u_net(x, t)
    u_t  = grad1(u,   t)
    u_tt = grad1(u_t, t)
    u_x  = grad1(u,   x)
    u_xx = grad1(u_x, x)
    rho  = rho_func(x, eps, rho_micro)
    return rho * u_tt - u_xx


# ============================================================
# SECCIÓN 6: FUNCIÓN DE PÉRDIDA
# ============================================================

def compute_loss(u_net, f_net, pts,
                 eps: float, rho_micro: bool, u0_micro: bool) -> tuple:
    """
    Pérdida total con 8 términos:
      L_pde, L_ic, L_icv, L_bc0, L_bc1, L_tc, L_tcv, L_reg
    """
    # ── Residuo EDP ──────────────────────────────────────────
    res      = compute_pde_residual(u_net, pts, eps, rho_micro)
    loss_pde = (res ** 2).mean()

    # ── Condición inicial: u(x,0) = u0(x) ───────────────────
    u_ic    = u_net(pts['x_ic'], pts['t_ic'])
    target  = u0_func(pts['x_ic'], eps, u0_micro)
    loss_ic = ((u_ic - target) ** 2).mean()

    # ── Velocidad inicial: u_t(x,0) = 0 ─────────────────────
    u_icv    = u_net(pts['x_icv'], pts['t_icv'])
    u_t_ic   = grad1(u_icv, pts['t_icv'])
    loss_icv = (u_t_ic ** 2).mean()

    # ── BC izquierda: u(0,t) = 0 ────────────────────────────
    loss_bc0 = (u_net(pts['x_bc0'], pts['t_bc0']) ** 2).mean()

    # ── BC derecha: u_x(1,t) = f(t) ─────────────────────────
    u_bc1    = u_net(pts['x_bc1'], pts['t_bc1'])
    u_x_bc1  = grad1(u_bc1, pts['x_bc1'])
    f_bc1    = f_net(pts['t_bc1'])
    loss_bc1 = ((u_x_bc1 - f_bc1) ** 2).mean()

    # ── Controlabilidad: u(x,T) ≈ 0 ─────────────────────────
    loss_tc  = (u_net(pts['x_tc'], pts['t_tc']) ** 2).mean()

    # ── Controlabilidad: u_t(x,T) ≈ 0 ──────────────────────
    u_tcv    = u_net(pts['x_tcv'], pts['t_tcv'])
    u_t_tc   = grad1(u_tcv, pts['t_tcv'])
    loss_tcv = (u_t_tc ** 2).mean()

    # ── Regularización f(t) ──────────────────────────────────
    loss_reg = (f_net(pts['t_reg']) ** 2).mean()

    total = (W_PDE * loss_pde
           + W_IC  * loss_ic
           + W_ICV * loss_icv
           + W_BC0 * loss_bc0
           + W_BC1 * loss_bc1
           + W_TC  * loss_tc
           + W_TCV * loss_tcv
           + W_REG * loss_reg)

    comps = dict(
        pde=loss_pde.item(), ic=loss_ic.item(),  icv=loss_icv.item(),
        bc0=loss_bc0.item(), bc1=loss_bc1.item(),
        tc=loss_tc.item(),   tcv=loss_tcv.item(),
        reg=loss_reg.item(), total=total.item(),
    )
    return total, comps


# ============================================================
# SECCIÓN 7: ENTRENAMIENTO
# ============================================================

def train(u_net, f_net, eps: float, T: float,
          rho_micro: bool, u0_micro: bool,
          rho_hom: float, T_min: float) -> dict:
    """
    Fase 1: Adam con ReduceLROnPlateau.
    Fase 2: L-BFGS con puntos fijos (si N_LBFGS > 0).

    Nota KAN: el clip_grad_norm es importante para KAN porque los gradientes
    de los pesos spline pueden ser más grandes que en MLP (los pesos spline
    afectan a todas las evaluaciones de la base en su soporte).
    """
    history = {k: [] for k in
               ['pde','ic','icv','bc0','bc1','tc','tcv','reg','total']}
    params    = list(u_net.parameters()) + list(f_net.parameters())
    opt       = torch.optim.Adam(params, lr=LR_ADAM)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', patience=1000, factor=0.5, min_lr=1e-6
    )

    ok_str = 'OK ✓' if T >= T_min else 'INSUFICIENTE ✗'
    print(f"\n{'='*65}")
    print(f"  CASO {CASE}  eps={eps}  K={K}  T={T}  [KAN]")
    print(f"  rho_micro={rho_micro}  u0_micro={u0_micro}")
    print(f"  rho_hom={rho_hom:.4f}  T_min={T_min:.4f}  → {ok_str}")
    print(f"{'='*65}")
    t0 = time.time()

    # ── Fase Adam ────────────────────────────────────────────
    for epoch in range(1, N_ADAM + 1):
        pts = sample_points(T)
        opt.zero_grad()
        loss, comps = compute_loss(u_net, f_net, pts, eps, rho_micro, u0_micro)
        loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
        scheduler.step(comps['total'])

        for k, v in comps.items():
            history[k].append(v)

        if epoch % 2 == 0 or epoch == 1:
            el     = time.time() - t0
            lr_now = opt.param_groups[0]['lr']
            print(f"  Epoch {epoch:6d}/{N_ADAM} | "
                  f"total={comps['total']:.3e} | "
                  f"pde={comps['pde']:.3e} | "
                  f"tc={comps['tc']:.3e} | "
                  f"tcv={comps['tcv']:.3e} | "
                  f"lr={lr_now:.1e} | t={el:.1f}s")

    # ── Fase L-BFGS (puntos fijos) ───────────────────────────
    if N_LBFGS > 0:
        print(f"\n  L-BFGS ({N_LBFGS} iter, puntos fijos)...")
        pts_fixed = sample_points(T)
        opt_l = torch.optim.LBFGS(
            params, lr=0.1, max_iter=N_LBFGS,
            history_size=50, line_search_fn='strong_wolfe'
        )
        ctr    = [0]
        log_ev = max(1, N_LBFGS // 10)

        def closure():
            opt_l.zero_grad()
            l, c = compute_loss(u_net, f_net, pts_fixed,
                                eps, rho_micro, u0_micro)
            l.backward()
            ctr[0] += 1
            if ctr[0] % log_ev == 0:
                for k, v in c.items():
                    history[k].append(v)
                print(f"  L-BFGS {ctr[0]:4d} | total={c['total']:.3e} | "
                      f"tc={c['tc']:.3e} | tcv={c['tcv']:.3e}")
            return l

        opt_l.step(closure)

    print(f"\n  Completado en {time.time()-t0:.1f}s | "
          f"Loss final={history['total'][-1]:.4e}")
    return history


# ============================================================
# SECCIÓN 8: EVALUACIÓN
# ============================================================

@torch.no_grad()
def evaluate(u_net, f_net, eps: float, T: float,
             rho_micro: bool, n_eval: int = 200) -> dict:
    """Evalúa solución y control en malla regular n_eval × n_eval."""
    x_lin = torch.linspace(0, 1, n_eval, device=DEVICE)
    t_lin = torch.linspace(0, T, n_eval, device=DEVICE)
    X, Tg = torch.meshgrid(x_lin, t_lin, indexing='ij')

    U = u_net(
        X.reshape(-1, 1), Tg.reshape(-1, 1)
    ).reshape(n_eval, n_eval).cpu().numpy()

    dt = T / (n_eval - 1)
    Ut = np.zeros_like(U)
    Ut[:, 1:-1] = (U[:, 2:]  - U[:, :-2]) / (2 * dt)
    Ut[:, 0]    = (-3*U[:,0] + 4*U[:,1]  - U[:,2])  / (2 * dt)
    Ut[:, -1]   = ( 3*U[:,-1]- 4*U[:,-2] + U[:,-3]) / (2 * dt)

    dx = 1.0 / (n_eval - 1)
    Ux = np.zeros_like(U)
    Ux[1:-1, :] = (U[2:, :]  - U[:-2, :]) / (2 * dx)
    Ux[0,    :] = (-3*U[0,:] + 4*U[1,:]  - U[2,:])  / (2 * dx)
    Ux[-1,   :] = ( 3*U[-1,:]- 4*U[-2,:] + U[-3,:]) / (2 * dx)

    f_vals = f_net(t_lin.unsqueeze(1)).squeeze().cpu().numpy()
    x_np   = x_lin.cpu().numpy()
    t_np   = t_lin.cpu().numpy()

    u_final  = U[:, -1]
    ut_final = Ut[:, -1]
    norm_u   = float(np.sqrt(np.trapz(u_final  ** 2, x_np)))
    norm_ut  = float(np.sqrt(np.trapz(ut_final ** 2, x_np)))
    norm_f   = float(np.sqrt(np.trapz(f_vals   ** 2, t_np)))

    rho_np = (2.0 + np.sin(x_np / eps)) if rho_micro else np.ones_like(x_np)
    energy = np.array([
        np.trapz(Ux[:, j]**2 + rho_np * Ut[:, j]**2, x_np)
        for j in range(n_eval)
    ])

    return dict(
        x=x_np, t=t_np, U=U, Ut=Ut, Ux=Ux,
        f_vals=f_vals,
        u_final=u_final, ut_final=ut_final,
        norm_u=norm_u, norm_ut=norm_ut, norm_f=norm_f,
        energy=energy, rho_profile=rho_np,
    )


# ============================================================
# SECCIÓN 9: VISUALIZACIÓN
# ============================================================

def _case_label() -> str:
    rho_str = '2+sin(x/ε)' if RHO_MICRO else '1'
    u0_str  = 'K·sin(πx/ε)' if U0_MICRO else 'K·sin(πx)'
    return f"Caso {CASE}  ε={EPS}  K={K}  ρ={rho_str}  u₀={u0_str}  [KAN]"


def plot_results(ev: dict, history: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    x, t   = ev['x'], ev['t']
    U, Ut  = ev['U'], ev['Ut']
    label  = _case_label()

    # 0. Perfil de rho(x/eps)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(x, ev['rho_profile'], color='purple', lw=2)
    ax.axhline(ev['rho_profile'].mean(), color='k', ls='--', lw=1,
               label=f"media = {ev['rho_profile'].mean():.2f}")
    ax.fill_between(x, ev['rho_profile'], alpha=0.15, color='purple')
    ax.set_xlabel('x'); ax.set_ylabel('ρ(x/ε)')
    ax.set_title(f'Perfil de densidad — {label}')
    ax.legend(); ax.grid(True, alpha=0.4)
    fig.tight_layout(); fig.savefig(out_dir / 'rho_profile.png', dpi=150)
    plt.close(fig)

    # 1. Control f(t)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, ev['f_vals'], color='steelblue', lw=2.2)
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('t'); ax.set_ylabel('f(t)')
    ax.set_title(f'Control Neumann f(t) — {label}')
    ax.grid(True, alpha=0.4)
    fig.tight_layout(); fig.savefig(out_dir / 'control_f.png', dpi=150)
    plt.close(fig)

    # 2. Estado final
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, ev['u_final'], 'r-', lw=2, label='u(x,T)')
    axes[0].axhline(0, color='k', ls='--', lw=1, label='objetivo=0')
    axes[0].fill_between(x, ev['u_final'], alpha=0.18, color='r')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('u(x,T)')
    axes[0].set_title(f'Posición final   ||u||_L² = {ev["norm_u"]:.5f}')
    axes[0].legend(); axes[0].grid(True, alpha=0.4)

    axes[1].plot(x, ev['ut_final'], 'b-', lw=2, label=r'$u_t(x,T)$')
    axes[1].axhline(0, color='k', ls='--', lw=1, label='objetivo=0')
    axes[1].fill_between(x, ev['ut_final'], alpha=0.18, color='b')
    axes[1].set_xlabel('x'); axes[1].set_ylabel(r'$u_t(x,T)$')
    axes[1].set_title(f'Velocidad final   ||u_t||_L² = {ev["norm_ut"]:.5f}')
    axes[1].legend(); axes[1].grid(True, alpha=0.4)

    fig.suptitle(label, fontsize=11); fig.tight_layout()
    fig.savefig(out_dir / 'final_state.png', dpi=150); plt.close(fig)

    # 3. Mapa de calor u(x,t)
    vmax = max(abs(U.min()), abs(U.max())) + 1e-9
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(t, x, U, shading='auto',
                       cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, label='u(x,t)')
    ax.set_xlabel('t'); ax.set_ylabel('x')
    ax.set_title(f'Solución u(x,t) — {label}')
    fig.tight_layout(); fig.savefig(out_dir / 'heatmap_u.png', dpi=150)
    plt.close(fig)

    # 4. Mapa de calor u_t(x,t)
    vmax_t = max(abs(Ut.min()), abs(Ut.max())) + 1e-9
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(t, x, Ut, shading='auto',
                       cmap='RdBu_r', vmin=-vmax_t, vmax=vmax_t)
    fig.colorbar(im, ax=ax, label=r'$u_t(x,t)$')
    ax.set_xlabel('t'); ax.set_ylabel('x')
    ax.set_title(fr'Velocidad $u_t(x,t)$ — {label}')
    fig.tight_layout(); fig.savefig(out_dir / 'heatmap_ut.png', dpi=150)
    plt.close(fig)

    # 5. Energía E(t)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, ev['energy'], 'darkorange', lw=2)
    ax.axvline(T_FINAL, color='k', ls='--', lw=1.2, label=f'T={T_FINAL}')
    ax.set_xlabel('t'); ax.set_ylabel('E(t)')
    ax.set_title(r'Energía $E(t)=\int_0^1[u_x^2+\rho u_t^2]dx$' +
                 f'\n{label}')
    ax.legend(); ax.grid(True, alpha=0.4)
    fig.tight_layout(); fig.savefig(out_dir / 'wave_energy.png', dpi=150)
    plt.close(fig)

    # 6. Loss total
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(history['total'], 'k-', lw=1.5)
    ax.set_xlabel('Iteración'); ax.set_ylabel('Loss (log)')
    ax.set_title(f'Convergencia — {label}')
    ax.grid(True, alpha=0.4, which='both')
    fig.tight_layout(); fig.savefig(out_dir / 'loss_total.png', dpi=150)
    plt.close(fig)

    # 7. Componentes de la loss
    colors = {
        'pde': 'royalblue', 'ic': 'forestgreen', 'icv': 'limegreen',
        'bc0': 'darkorange', 'bc1': 'purple',
        'tc': 'crimson',    'tcv': 'hotpink',    'reg': 'goldenrod',
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, color in colors.items():
        ax.semilogy(history[key], label=key, color=color, lw=1.4, alpha=0.85)
    ax.set_xlabel('Iteración'); ax.set_ylabel('Valor (log)')
    ax.set_title(f'Componentes de la loss — {label}')
    ax.legend(fontsize=9, ncol=2); ax.grid(True, alpha=0.4, which='both')
    fig.tight_layout(); fig.savefig(out_dir / 'loss_components.png', dpi=150)
    plt.close(fig)

    print(f"  Figuras guardadas en: {out_dir}")


def make_gif(ev: dict, out_dir: Path, fps: int = 12):
    """GIF animado con 5 paneles: u, u_t, f(t), E(t), ||f||_L²."""
    x, t   = ev['x'], ev['t']
    U, Ut  = ev['U'], ev['Ut']
    f_vals = ev['f_vals']
    rho_np = ev['rho_profile']
    n_t    = U.shape[1]

    n_frames  = min(700, n_t)
    frame_idx = np.linspace(0, n_t - 1, n_frames, dtype=int)

    dx = x[1] - x[0]
    Ux = np.zeros_like(U)
    Ux[1:-1, :] = (U[2:, :] - U[:-2, :]) / (2 * dx)
    Ux[0,    :] = (-3*U[0,:] + 4*U[1,:]  - U[2,:])  / (2 * dx)
    Ux[-1,   :] = ( 3*U[-1,:]- 4*U[-2,:] + U[-3,:]) / (2 * dx)

    energy_t = np.array([
        np.trapz(Ux[:, j]**2 + rho_np * Ut[:, j]**2, x)
        for j in range(n_t)
    ])

    dt = t[1] - t[0]
    norm_f_cum = np.sqrt(np.maximum(np.cumsum(f_vals**2) * dt, 0))

    pad_u  = 0.15 * (max(abs(U.min()),      abs(U.max()))      + 1e-6)
    pad_ut = 0.15 * (max(abs(Ut.min()),     abs(Ut.max()))     + 1e-6)
    pad_f  = 0.15 * (max(abs(f_vals.min()), abs(f_vals.max())) + 1e-6)

    fig = plt.figure(figsize=(15, 8))
    gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)
    ax_u  = fig.add_subplot(gs[0, 0])
    ax_ut = fig.add_subplot(gs[0, 1])
    ax_f  = fig.add_subplot(gs[0, 2])
    ax_n2 = fig.add_subplot(gs[1, 0])
    ax_nf = fig.add_subplot(gs[1, 2])
    fig.suptitle(_case_label(), fontsize=13, fontweight='bold')

    line_u, = ax_u.plot(x, U[:, 0], 'royalblue', lw=2)
    ax_u.axhline(0, color='k', ls='--', lw=0.8)
    ax_u.set_xlim(0, 1)
    ax_u.set_ylim(U.min() - pad_u, U.max() + pad_u)
    ax_u.set_xlabel('x'); ax_u.set_ylabel('u(x,t)'); ax_u.grid(True, alpha=0.35)
    tit_u = ax_u.set_title('u(x,t)   t=0.000')

    line_ut, = ax_ut.plot(x, Ut[:, 0], 'crimson', lw=2)
    ax_ut.axhline(0, color='k', ls='--', lw=0.8)
    ax_ut.set_xlim(0, 1)
    ax_ut.set_ylim(Ut.min() - pad_ut, Ut.max() + pad_ut)
    ax_ut.set_xlabel('x'); ax_ut.set_ylabel(r'$u_t(x,t)$'); ax_ut.grid(True, alpha=0.35)
    tit_ut = ax_ut.set_title(r'$u_t(x,t)$   t=0.000')

    line_f,  = ax_f.plot([], [], 'darkorange', lw=2)
    dot_f,   = ax_f.plot([], [], 'o', color='darkorange', ms=6)
    ax_f.axhline(0, color='k', ls='--', lw=0.8)
    ax_f.set_xlim(0, T_FINAL)
    ax_f.set_ylim(f_vals.min() - pad_f, f_vals.max() + pad_f)
    ax_f.set_xlabel('t'); ax_f.set_ylabel('f(t)')
    ax_f.set_title('Control f(t)'); ax_f.grid(True, alpha=0.35)

    line_n2, = ax_n2.plot([], [], color='forestgreen', lw=2)
    dot_n2,  = ax_n2.plot([], [], 'o', color='forestgreen', ms=6)
    ax_n2.set_xlim(0, T_FINAL)
    ax_n2.set_ylim(0, energy_t.max() * 1.15 + 1e-6)
    ax_n2.set_xlabel('t'); ax_n2.set_ylabel('E(t)')
    ax_n2.set_title(r'Energía $E(t)=\int[u_x^2+\rho u_t^2]dx$')
    ax_n2.grid(True, alpha=0.35)

    line_nf, = ax_nf.plot([], [], color='purple', lw=2)
    dot_nf,  = ax_nf.plot([], [], 'o', color='purple', ms=6)
    ax_nf.set_xlim(0, T_FINAL)
    ax_nf.set_ylim(0, norm_f_cum[-1] * 1.15 + 1e-6)
    ax_nf.set_xlabel('t'); ax_nf.set_ylabel(r'$\|f\|_{L^2(0,t)}$')
    ax_nf.set_title(r'$\|f\|_{L^2(0,t)}=\sqrt{\int_0^t f^2\,ds}$')
    ax_nf.grid(True, alpha=0.35)

    def update(i):
        j  = frame_idx[i]
        tj = t[j]
        line_u.set_ydata(U[:, j])
        line_ut.set_ydata(Ut[:, j])
        tit_u.set_text(f'u(x,t)   t={tj:.3f}')
        tit_ut.set_text(fr'$u_t(x,t)$   t={tj:.3f}')
        line_f.set_data(t[:j+1], f_vals[:j+1])
        dot_f.set_data([tj], [f_vals[j]])
        line_n2.set_data(t[:j+1], energy_t[:j+1])
        dot_n2.set_data([tj], [energy_t[j]])
        line_nf.set_data(t[:j+1], norm_f_cum[:j+1])
        dot_nf.set_data([tj], [norm_f_cum[j]])
        return [line_u, line_ut, tit_u, tit_ut,
                line_f, dot_f, line_n2, dot_n2, line_nf, dot_nf]

    try:
        ani = animation.FuncAnimation(
            fig, update, frames=n_frames,
            interval=1000 // fps, blit=False
        )
        path = out_dir / 'evolution.gif'
        ani.save(path, writer='pillow', fps=fps)
        print(f"  GIF: {path}")
    except Exception as e:
        print(f"  [AVISO] GIF no guardado: {e}")
    plt.close(fig)


# ============================================================
# SECCIÓN 10: RESUMEN
# ============================================================

def print_summary(ev: dict, history: dict,
                  rho_hom: float, T_min: float, out_dir: Path):
    loss_f = history['total'][-1]
    e0 = ev['energy'][0]; eT = ev['energy'][-1]
    pct = 100.0 * (1.0 - eT / (e0 + 1e-14))

    print(f"\n{'='*60}")
    print(f"  RESUMEN — {_case_label()}")
    print(f"{'='*60}")
    print(f"  rho_hom          : {rho_hom:.6f}")
    print(f"  c_eff            : {1/math.sqrt(rho_hom):.6f}")
    print(f"  T_min (HUM)      : {T_min:.4f}")
    print(f"  T_FINAL          : {T_FINAL}  → "
          f"{'OK ✓' if T_FINAL >= T_min else 'INSUFICIENTE ✗'}")
    print(f"  ───────────────────────────────────────────")
    print(f"  Loss final       : {loss_f:.4e}")
    print(f"  ||u(·,T)||_L²    : {ev['norm_u']:.6f}")
    print(f"  ||u_t(·,T)||_L²  : {ev['norm_ut']:.6f}")
    print(f"  ||f||_L²         : {ev['norm_f']:.4f}")
    print(f"  Energía en t=0   : {e0:.4f}")
    print(f"  Energía en t=T   : {eT:.4f}")
    print(f"  Reducción E      : {pct:.1f} %")
    print(f"{'='*60}")

    csv_path = out_dir / 'summary.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['Métrica', 'Valor'])
        for k, v in [
            ('Caso', CASE), ('eps', EPS), ('K', K), ('T', T_FINAL),
            ('rho_micro', RHO_MICRO), ('u0_micro', U0_MICRO),
            ('rho_hom', f'{rho_hom:.6f}'),
            ('c_eff', f'{1/math.sqrt(rho_hom):.6f}'),
            ('T_min_HUM', f'{T_min:.4f}'),
            ('KAN_grid', GRID_SIZE), ('KAN_order', SPLINE_ORDER),
            ('Loss_final', f'{loss_f:.6e}'),
            ('norm_u', f'{ev["norm_u"]:.6f}'),
            ('norm_ut', f'{ev["norm_ut"]:.6f}'),
            ('norm_f', f'{ev["norm_f"]:.6f}'),
            ('energia_t0', f'{e0:.6f}'),
            ('energia_tT', f'{eT:.6f}'),
            ('reduccion_pct', f'{pct:.2f}'),
        ]:
            w.writerow([k, v])
    print(f"  CSV: {csv_path}")


# ============================================================
# SECCIÓN 11: PIPELINE PRINCIPAL
# ============================================================

def main():
    rho_hom = compute_rho_hom(EPS, RHO_MICRO)
    c_eff   = 1.0 / math.sqrt(rho_hom)
    T_min   = 2.0 / c_eff

    out_dir = RESULTS_DIR / f"caso{CASE}_eps{EPS}_K{K}_T{T_FINAL}_KAN"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'*'*65}")
    print(f"  PINNs KAN — Ecuación de Ondas con Microestructura")
    print(f"  {_case_label()}")
    print(f"  rho_hom={rho_hom:.4f}  c_eff={c_eff:.4f}  T_min={T_min:.4f}")
    print(f"  KAN: grid_size={GRID_SIZE}  spline_order={SPLINE_ORDER}")
    print(f"  FOURIER_SCALE={FOURIER_SCALE:.2f}  FOURIER_DIM={FOURIER_DIM}")
    print(f"  N_INT={N_INT}  N_ADAM={N_ADAM}  N_LBFGS={N_LBFGS}")
    if T_FINAL < T_min:
        print(f"  [ADVERTENCIA] T_FINAL < T_min: aumentar T_FINAL a ≥{T_min:.2f}")
    print(f"  Salida: {out_dir}")
    print(f"{'*'*65}")

    print("\n  Construyendo redes KAN...")
    u_net, f_net = build_networks()

    history = train(u_net, f_net, EPS, T_FINAL,
                    RHO_MICRO, U0_MICRO, rho_hom, T_min)

    print("\n  Evaluando solución en malla regular...")
    ev = evaluate(u_net, f_net, EPS, T_FINAL, RHO_MICRO)

    print("\n  Generando figuras...")
    plot_results(ev, history, out_dir)
    make_gif(ev, out_dir)

    torch.save(u_net.state_dict(), out_dir / 'u_net_kan.pt')
    torch.save(f_net.state_dict(), out_dir / 'f_net_kan.pt')
    print(f"  Modelos guardados en: {out_dir}")

    print_summary(ev, history, rho_hom, T_min, out_dir)
    print(f"\n[COMPLETADO] Todos los resultados en: {out_dir}\n")


if __name__ == '__main__':
    main()
