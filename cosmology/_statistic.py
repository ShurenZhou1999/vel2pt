import numpy as np
from scipy.special import legendre


class ToMultipole:
    '''
    convert 2D correlation function xi(mu, r) to multipoles xi_ell(r) 
    '''
    def __init__(self, mu_edges, mus=None, k_edges=None, Vol=None):
        '''
        mu-bins edges and its center, can be given as
        >> mus, weis = np.polynomial.legendre.leggauss(12)
        >> uedges = np.hstack([[0], np.cumsum(weis)]) - 1
        >> uedges = uedges[len(mus)//2:]
        >> mus = mus[len(mus)//2:]
        '''
        self.k_edges = k_edges
        self.Vol = Vol

        dmu = np.diff(mu_edges)
        if mus is None:
            mus = mu_edges[:-1] + 0.5 * dmu
        fac_range = 2. / (mu_edges[-1] - mu_edges[0])
        self.to_xi_ell = lambda xi_2d, ell : \
                    ( xi_2d * legendre(ell)(mus) *dmu ).sum(-1) *(2*ell+1) *0.5 * fac_range
        self.to_Cov_ell = lambda xis_2d_prod, ell, ellp : \
                    ( xis_2d_prod * legendre(ell)(mus)* legendre(ellp)(mus) *dmu ).sum(-1) \
                    * (2*ell+1) *(2*ellp+1) *0.5 * fac_range
        
    def __call__(self, xi_2d, ell=2):
        return self.to_xi_ell(xi_2d, ell=ell)
        
    def get_err2(self, pk_2d, ell=None, 
                 pk_2d_p =None, ellp=None):
        '''
        Gaussian covariance of power spectrum multipoles. 
        Args:
            pk_2d: 2D power spectrum P(k, mu)
            ell: multipole order
            vol: survey volume
        '''
        if self.Vol is not None:
            dk = np.diff(self.k_edges)
            km = 0.5*(self.k_edges[1:] + self.k_edges[:-1])
            kcell = (2*np.pi)**3 / self.Vol
            Nk = 4*np.pi *dk *km**2 /kcell 
        else :
            Nk = 1.0
        
        if ellp is None: ellp = ell
        if pk_2d_p is None: pk_2d_p = pk_2d

        return self.to_Cov_ell( 2* pk_2d*pk_2d_p, ell=ell, ellp=ellp) / Nk
    
    def get_err(self, *args, **kwargs):
        return np.sqrt(self.get_err2(*args, **kwargs))
    



class Wigner3jTable:
    def __init__(self, 
        m1=0, m2=0, m3=0,
        lmax=6, 
        ):
        from sympy.physics.wigner import wigner_3j
        from sympy import S
        
        self.lmax = lmax
        self.ms = (m1, m2, m3)
        self._table = np.zeros((lmax+1, lmax+1, lmax+1), dtype=np.float64)
        for l1 in range(lmax+1):
            for l2 in range(lmax+1):
                for l3 in range(lmax+1):
                    val = wigner_3j(
                        S(l1), S(l2), S(l3),
                        S(m1), S(m2), S(m3)
                    )
                    self._table[l1, l2, l3] = float(val)
    
    def __call__(self, l1, l2, l3):
        return self._table[l1, l2, l3]



class xiuu_divide_1_plus_xigg:
    def __init__(self, 
        ells = [0, 2], 
        ell1s = [0, 2, 4], 
        ell2s = [0, 2, 4], 
    ):
        self.ells = np.asarray(ells)
        self.ell1s = np.asarray(ell1s)
        self.ell2s = np.asarray(ell2s)
        self.wigner3j = Wigner3jTable( m1=0, m2=0, m3=0, 
                    lmax=max(max(ells), max(ell1s), max(ell2s)) ,  )
        self.wei1 = np.zeros((len(ells), len(ell1s), len(ell2s)), dtype=np.float64)
        self.wei2 = np.zeros((len(ells), len(ell1s), len(ell2s), len(ell2s)), dtype=np.float64)

        for i, ell in enumerate(ells):
             for j, ell1 in enumerate(ell1s):
                 for k, ell2 in enumerate(ell2s):
                     self.wei1[i, j, k] = self.wigner3j(ell, ell1, ell2) ** 2
        
        for i, ell in enumerate(ells):
             for j, ell1 in enumerate(ell1s):
                 for k, ell2 in enumerate(ell2s):
                     for l, ell3 in enumerate(ell2s):
                        for L in range(self.wigner3j.lmax+1):
                            self.wei2[i, j, k, l] += (2*L+1) * self.wigner3j(ell, ell1, L)**2 * self.wigner3j(ell2, ell3, L)**2

    def __call__(self, xis, xis_l1, xis_l2, flag=1, ):
        xis_l1, xis_l2 = np.asarray(xis_l1), np.asarray(xis_l2)
        cterm1 = np.einsum("lmn, mr, nr -> lr", self.wei1, xis_l1, xis_l2) 
        cterm2 = np.einsum("lipq, ir, pr, qr -> lr", self.wei2, xis_l1, xis_l2, xis_l2) 
        return xis - (2*self.ells[:, None]+1) * (cterm1 + cterm2*flag)

