"""Scattering of one coated sphere from the multipole series of Maxwell's equations, compared with Eq. (15) of
eighth_power.tex. The core is the particle of a single site, the coat is the host, and the exterior has the
effective permittivity or, for comparison, that of the host. Needs mpmath. Runs in a few seconds."""
from mpmath import mp, mpf, mpc, sqrt, pi, log, besselj, bessely, matrix, lu_solve, quad, nstr
mp.dps = 110

def psi(n, x): return sqrt(pi*x/2)*besselj(n + mpf(1)/2, x)
def chi(n, x): return sqrt(pi*x/2)*bessely(n + mpf(1)/2, x)
def xi(n, x): return psi(n, x) + mpc(0, 1)*chi(n, x)
def der(g, n, x): return g(n - 1, x) - n*g(n, x)/x

def coefficients(n, k, R, Ro, core, coat, ext):
    """Scattering coefficients (a_n, b_n); k is the wave number in the exterior."""
    kc, ks, out = k*sqrt(core/ext), k*sqrt(coat/ext), []
    for tm in (True, False):
        w = [q/e if tm else q for q, e in ((kc, core), (ks, coat), (k, ext))]
        A, b = matrix(4, 4), matrix(4, 1)
        A[0, 0], A[0, 1], A[0, 2] = psi(n, kc*R), -psi(n, ks*R), -chi(n, ks*R)
        A[1, 0], A[1, 1], A[1, 2] = w[0]*der(psi, n, kc*R), -w[1]*der(psi, n, ks*R), -w[1]*der(chi, n, ks*R)
        A[2, 1], A[2, 2], A[2, 3], b[2] = psi(n, ks*Ro), chi(n, ks*Ro), xi(n, k*Ro), psi(n, k*Ro)
        A[3, 1], A[3, 2], A[3, 3], b[3] = (w[1]*der(psi, n, ks*Ro), w[1]*der(chi, n, ks*Ro),
                                          w[2]*der(xi, n, k*Ro), w[2]*der(psi, n, k*Ro))
        out.append(lu_solve(A, b)[3])
    return out

def scattering(eps_p, f, k, matched=True, nmax=3):
    """Cross section, value of Eq. (15), and 4 pi (F(d)+F(-d))/2k^4 for the outer radius 1."""
    f, R, Ro = mpf(f), mpf(f)**(mpf(1)/3), mpf(1)
    b, delta = (1 - f)/3, mpf(eps_p) - 1
    c = delta/(1 + b*delta); eps = 1 + f*c; alpha = c/eps
    ab = [(n, *coefficients(n, k, R, Ro, mpf(eps_p), mpf(1), eps if matched else mpf(1))) for n in range(1, nmax + 1)]
    sigma = 2*pi/k**2*sum((2*n + 1)*(abs(p)**2 + abs(q)**2) for n, p, q in ab)
    F = mpc(0, 1)/k*sum((2*n + 1)*(p + q + (-1)**(n + 1)*(p - q)) for n, p, q in ab)/4
    du = lambda r: -b*r if r < R else (f*r - R**3/r**2)/3
    int_u = -quad(lambda r: du(r)*4*pi*r**3/3, [0, R, Ro])
    int_g = quad(lambda r: du(r)**2*4*pi*r**2, [0, R, Ro])
    return sigma, 2*alpha*int_u + alpha**2*int_g*2/3, 4*pi*F.real/k**4

if __name__ == '__main__':
    k = mpf(1)/1280
    print('eps_p     Eq. (15)       4 pi Re F/k^4  sigma/k^8    exponent   exponent, exterior = host')
    for eps_p in (mpf(12), mpf(1)/12):
        s1, B, F = scattering(eps_p, '0.2', k); s2 = scattering(eps_p, '0.2', 2*k)[0]
        h1, h2 = (scattering(eps_p, '0.2', q, matched=False)[0] for q in (k, 2*k))
        print(nstr(eps_p, 4), nstr(B, 9), nstr(F, 9), nstr(s1/k**8, 7), nstr(log(s2/s1, 2), 9), nstr(log(h2/h1, 2), 6), sep='   ')
