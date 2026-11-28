import numpy as np

# --- сітка ---
L, NX = 1.0, 101
X = np.linspace(0, L, NX); DX = X[1]-X[0]
DT = 0.005

# --- параметри (типові значення моделі Марчука; beta вважається невідомим) ---
P = dict(gamma=0.8, gamma1=0.8, alpha=1e4, muC=0.5, rho=0.17, muf=0.17, muk=0.17,
         eta=10.0, eta1=10.0, sigm=10.0, mum=0.12, Cst=1.0, tau=0.5,
         DV=2e-3, DF=2e-3, DK=2e-3, DC=1e-4, Dm=1e-4, V0=1e-6)
XC, XP = 0.40, 0.60          # центр осередку і периферійна точка
T1, T2 = 1.0, 2.0            # моменти вимірювань
TU, DUR, TEND = 3.0, 1.0, 12.0   # початок, тривалість терапії, горизонт
W = 0.05                     # ширина зони введення
DOSE = 5.0                   # інтенсивність терапевтичного введення
PROBE = dict(x0=XC, t0=0.0, dur=0.5, dose=0.5)   # відомий пробний вплив
SITES = np.round(np.arange(0.30, 0.751, 0.05), 2)  # 10 допустимих місць введення

def v_init(x):
    s = np.where(x < XC, 0.05, 0.15)      # асиметричний осередок: крутий зліва, пологий справа
    return P['V0']*np.exp(-(x-XC)**2/(2*s**2))

def gauss(x, x0, w=W):
    return np.exp(-(x-x0)**2/(2*w**2))

def lap(u):
    out = np.empty_like(u)
    out[..., 1:-1] = u[..., 2:] - 2*u[..., 1:-1] + u[..., :-2]
    out[..., 0] = 2*(u[..., 1]-u[..., 0]); out[..., -1] = 2*(u[..., -2]-u[..., -1])
    return out/DX**2

def xi(m):
    return np.where(m < 0.1, 1.0, np.clip((1-m)/0.9, 0, 1))

def solve(beta, x0=None, tend=TEND, record=()):
    """beta, x0 -- масиви однакової довжини B (або x0=None: без терапії).
    Повертає A (інтеграл V за x і t на [TU, tend]) і значення V у точках record=[(x,t),...]."""
    beta = np.atleast_1d(np.asarray(beta, float)); B = len(beta)
    b = beta[:, None]
    V = np.tile(v_init(X), (B, 1)); C = np.full((B, NX), P['Cst'])
    F = np.full((B, NX), P['rho']*P['Cst']/P['muf']); K = np.zeros((B, NX)); m = np.zeros((B, NX))
    nd = int(round(P['tau']/DT))
    hist = np.tile((F*V)[None], (nd, 1, 1)); h = 0      # історія (F+K)V на [-tau, 0]
    gp = PROBE['dose']*gauss(X, PROBE['x0'])[None]
    gu = None if x0 is None else DOSE*gauss(X[None, :], np.atleast_1d(x0)[:, None])
    rec = {}; A = np.zeros(B); n = int(round(tend/DT))
    ridx = {int(round(t/DT)): [] for _, t in record}
    for xr, tr in record: ridx[int(round(tr/DT))].append((xr, tr))
    for k in range(n+1):
        t = k*DT
        if k in ridx:
            for xr, tr in ridx[k]: rec[(xr, tr)] = V[:, int(round(xr/DX))].copy()
        if t >= TU:
            w = 0.5 if (k == n or abs(t-TU) < 1e-9) else 1.0
            A += w*V.sum(axis=1)*DX*DT
        if k == n: break
        u = 0.0
        if PROBE['t0'] <= t < PROBE['t0']+PROBE['dur']: u = u + gp
        if gu is not None and TU <= t < TU+DUR: u = u + gu
        delayed = hist[h]
        dV = (b - P['gamma']*F - P['gamma1']*K)*V + P['DV']*lap(V)
        dC = xi(m)*P['alpha']*delayed - P['muC']*(C-P['Cst']) + P['DC']*lap(C)
        dF = P['rho']*C - (P['muf']+P['eta']*P['gamma']*V)*F + P['DF']*lap(F)
        dK = u - (P['muk']+P['eta1']*P['gamma1']*V)*K + P['DK']*lap(K)
        dm = P['sigm']*V - P['mum']*m + P['Dm']*lap(m)
        hist[h] = (F+K)*V; h = (h+1) % nd
        V = np.maximum(V+DT*dV, 0); C = C+DT*dC; F = np.maximum(F+DT*dF, 0)
        K = np.maximum(K+DT*dK, 0); m = np.clip(m+DT*dm, 0, 1)
    return A, rec
