import sys, os
import numpy as np
from scipy.interpolate import interp1d

_path_emu = os.path.dirname(__file__) + "/../"
sys.path.append( _path_emu )
from emulator import load_emulator
from cosmology import linear_growth



class MLP_emulator:
    _z = 0.093        ## redshift 
    _gamma = 0.556    ## power index of linear growth rate, f = Omega_m(z)**gamma 
    om_lu = [0.28, 0.34]   ## Omega_m
    s8_lu = [0.01, 3.00]   ## sigma_8
    _Pkl_kws = [ 
        'p0', 'p2', 'p4', 
        'u1', 'u3', 'u5', 
        'uu0', 'uu2', 'uu4' ]

    def __init__(self, ):
        all_models = { }
        for datakey in self._Pkl_kws:
            all_models[datakey] = [ ]
            Nbasis = 15
            if datakey.startswith("uu") : Nbasis = 6
            for BasisKey in range(Nbasis):
                all_models[datakey].append( 
                    load_emulator( _path_emu + f"/model_checkpoints/model-fs8_{datakey}_{BasisKey}/checkpoint.pt" )
                )
        self.all_models = all_models
        self.s = all_models["p0"][0].r
        self._rbin = np.linspace(0, 200, 21)[:-1] + 5

        self.divider_gu = xiuu_divide_1_plus_xigg([1, 3], [1, 3,  ], [0, 2, 4], True)
        self.divider_uu = xiuu_divide_1_plus_xigg([0, 2], [0, 2, 4], [0, 2, 4], True)
        self._alpha_fac_gg = np.array(100.)
        self._alpha_fac_gu = np.array(100.)
        self._alpha_fac_uu = np.array(100.)

        self._shuffle_response = None
        self._test()
    
    def _test(self, ):
        for kw in self._Pkl_kws:
            for emu in self.all_models[kw]:
                pkl = emu([0.3, 0.8])[0]
                assert np.allclose(len(pkl), len(self.s))
        
        
    @property
    def param_ranges(self, ):
        return self.om_lu, self.s8_lu
    
    ## ----------------------------------------------------------------
    def Omega_m_z(self, om):
        return linear_growth._Omega_m_z(self._z, om)

    def f_lin(self, om):
        return linear_growth._fz_lin(self._z, om, self._gamma)
    
    def linear_growth_Dz(self, om_list):
        return linear_growth._linear_growth_Dz(self._z, om_list, self._gamma)
    
    def fsigma8_from_om_s8(self, om_list, s8_list):
        return linear_growth._fsigma8_z(self._z, om_list, s8_list, self._gamma)

    ##
    def aH(self, om = 0.316):
        ''' conformal Hubble parameter [h * km/s/Mpc] '''
        z = self._z
        return 100 * np.sqrt( om*(1+z)**3 + 1-om ) /(1+z)
    ## ----------------------------------------------------------------
    
    def set_rbin(self, rbin):
        if self._shuffle_response is not None:
            raise ValueError("Cannot set rbin after shuffle response is set")
        self._rbin = rbin
        return self
    
    def _interpolate(self, n=None, *xis, ):
        if self._rbin is None:
            return [i for i in xis]
        if n is None : rfac = [1, 1]
        else         : rfac = [ self.s**n, self._rbin**(-n) ]
        xi_out = [ ]
        for xi in xis:
            xi_out.append(
                interp1d( self.s, xi *rfac[0], 
                         kind='cubic', fill_value="extrapolate" 
                         )(self._rbin) *rfac[1]
            )
        return xi_out
            
        
    def xi_ell_gg(self, p=[0, 0], bg=[0, 0, 0, 0], ag = [0, 0], bg2 = None, ):
        """
        Galaxy density-density correlation function
        --------------------------------------------
        Param: 
        p = [ Omega_m, sigma_8 ]
        bg = [ b1, b2, bs, b3, ]  # not include `b_3` here
        ag = [alpha0, alpha2 ]
        bg2 : if it is None, calculate the auto-correlation
        """
        #b1, b2, bs, alpha0, alpha2, alpha4 
        (b1, b2, bs, b3), (alpha0, alpha2) = bg, ag *self._alpha_fac_gg
        if bg2 is None : bg2 = bg
        c1, c2, cs, c3 = bg2    ## cross-correlation 
        alpha4 = 0
        bias_monomials = np.array([
            1, 
            0.5*(b1+c1), b1*c1, 
            0.5*(b2+c2), 0.5*(b1*c2+c1*b2), b2*c2, 
            0.5*(bs+cs), 0.5*(b1*cs+c1*bs), 0.5*(b2*cs+c2*bs), bs*cs, 
            0.5*(b3+c3), 0.5*(b1*c3+c1*b3), 
            alpha0, alpha2, alpha4 
            ])
        pks_ell = [ np.array( bias_monomials @ [ emu(p)[0] for emu in self.all_models[kw] ] )
                   for kw in ["p0", "p2", "p4"] ]
        return self._interpolate( 2, *pks_ell )
    

    def xi_ell_gu(self, p=[0, 0], bg=[0, 0, 0, 0], ax = [0, 0], bg2=None ):
        """
        Galaxy density-velocity correlation function (half of pairwise velocity)
        --------------------------------------------
        Param: 
        p = [ Omega_m, sigma_8 ]
        bg = [ b1, b2, bs, b3 ]
        bv = [ bv ]
        ax = [ alpha0, alpha2 ]
        """
        (b1, b2, bs, b3), (alpha0, alpha2) = bg, ax *self._alpha_fac_gu
        if bg2 is None : bg2 = bg
        c1, c2, cs, c3 = bg2    ## cross-correlation 
        alpha4 = 0
        bias_monomials = np.array([
            1, 
            0.5*(b1+c1), b1*c1, 
            0.5*(b2+c2), 0.5*(b1*c2+c1*b2), b2*c2, 
            0.5*(bs+cs), 0.5*(b1*cs+c1*bs), 0.5*(b2*cs+c2*bs), bs*cs, 
            0.5*(b3+c3), 0.5*(b1*c3+c1*b3), 
            alpha0, alpha2, alpha4 
            ])
        pks_ell = [ np.array( bias_monomials @ [ emu(p)[0] for emu in self.all_models[kw] ] )
                   for kw in ["u1", "u3",   ] ]
        return self._interpolate( 1, *pks_ell )
    
    
    def xi_ell_uu(self, p=[0, 0], bv=[0, ], av = [0, 0] ):
        """
        Velocity-velocity correlation function
        --------------------------------------
        Param: 
        [ Omega_m, sigma_8 ], 
        [ b1 ], [alpha0, alpha2 ]
        """
        (b1,), (alpha0, alpha2) = bv, av *self._alpha_fac_uu
        alpha4 = 0
        bias_monomials = np.array([
            1, b1, b1**2, 
            alpha0, alpha2, alpha4 
            ])
        pks_ell = [ np.asarray( bias_monomials @ [ emu(p)[0] for emu in self.all_models[kw] ] )
                   for kw in ["uu0", "uu2", "uu4"] ]
        return self._interpolate( 1, *pks_ell )
    

    def predict(self, 
            p = [0, 0], 
            bg = [0, 0, 0, 0], 
            ag = [0, 0], ax = [0, 0], av = [0, 0], 
            ):
        blin = [bg[0], 0, 0, 0]
        xi_gg = self.xi_ell_gg(p, bg, ag)
        xi_gu = self.xi_ell_gu(p, bg, ax, blin)
        xi_uu = self.xi_ell_uu(p, bg[:1], av)
        #return xi_gg, xi_gu, xi_uu
        xi_blin = self.xi_ell_gg(p, blin )
        xi_gu = self.divider_gu(xi_gu[:2], xi_gu, xi_blin)
        xi_uu = self.divider_uu(xi_uu[:2], xi_uu, xi_blin)
        return xi_gg[:2], xi_gu[:2], xi_uu[:2]

    
    def setup_shuffle_response(self, ):
        self._shuffle_response = ShuffleResponse()
        try:
            assert np.allclose( self._shuffle_response._s , self._rbin )
        except AssertionError:
            raise AssertionError("Shuffle response `s` values do not match rbin")
        return self

    def predict_shuffle(self, *args, **kwargs):
        xi_gg, xi_gu, xi_uu = self.predict(*args, **kwargs)
        xis_gu1, xis_gu3 = self._shuffle_response.shuffle_gu( *xi_gu )
        xis_uu0, xis_uu2 = self._shuffle_response.shuffle_uu( *xi_uu )
        return xi_gg, \
            (  xi_gu[0] -xis_gu1, xi_gu[1] -xis_gu3 ), \
            (  xi_uu[0] -xis_uu0, xi_uu[1] -xis_uu2 )




class ShuffleResponse:
    def __init__(self, ):
        path0 = _path_emu + "/data/response_matrix/"
        response_results = [
            np.load( path0 + f"response_matrix_MGS-massE_samp-{isamp}.npy", allow_pickle=True)[()]
            for isamp in range(30)
        ]
        Wuu, Wgu = np.mean([ [result["uu"]["W"], result["gu"]["W"]] 
                            for result in response_results ], axis=0 )
        s_edges  = np.linspace(0, 200, 21)
        mu_edges = np.linspace(-1, 1, 11)
        mus = 0.5*(mu_edges[1:] + mu_edges[:-1])
        ss  = 0.5*( s_edges[1:] +  s_edges[:-1])

        self.Wuu, self.Wgu = Wuu, Wgu
        self._s_edges, self._mu_edges = s_edges, mu_edges
        self._s, self._mus = ss, mus
        self._Ns, self._Nmu = len(s_edges)-1, len(mu_edges)-1
        self._dmu = (mu_edges[1:] - mu_edges[:-1]).mean()

        from scipy.special import legendre
        self._legendres = [ legendre(l)(mus) for l in range(5) ]

        
    def shuffle_uu(self, uu0, uu2, ):
        uu_smu = (
            uu0[:, None] * self._legendres[0][None, :] + 
            uu2[:, None] * self._legendres[2][None, :]
        )
        shuffled_uu = (self.Wuu @ uu_smu.ravel()).reshape(self._Ns, self._Nmu)
        xis_uu0 = 0.5 * np.sum(shuffled_uu * self._legendres[0][None, :], axis=1) * self._dmu
        xis_uu2 = 2.5 * np.sum(shuffled_uu * self._legendres[2][None, :], axis=1) * self._dmu
        return xis_uu0, xis_uu2

    def shuffle_gu(self, gu1, gu3, ):
        gu_smu = (
            gu1[:, None] * self._legendres[1][None, :] + 
            gu3[:, None] * self._legendres[3][None, :]
        )
        shuffled_gu = (self.Wgu @ gu_smu.ravel()).reshape(self._Ns, self._Nmu)
        xis_gu1 = 1.5 * np.sum(shuffled_gu * self._legendres[1][None, :], axis=1) * self._dmu
        xis_gu3 = 3.5 * np.sum(shuffled_gu * self._legendres[3][None, :], axis=1) * self._dmu
        return xis_gu1, xis_gu3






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
        use_2nd_term = 1, 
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
        self.use_2nd_term = use_2nd_term

    def __call__(self, xis, xis_l1, xis_l2, ):
        xis_l1, xis_l2 = np.asarray(xis_l1), np.asarray(xis_l2)
        cterm1 = np.einsum("lmn, mr, nr -> lr", self.wei1, xis_l1, xis_l2) 
        cterm2 = np.einsum("lipq, ir, pr, qr -> lr", self.wei2, xis_l1, xis_l2, xis_l2) 
        return xis + (2*self.ells[:, None]+1) * ( - cterm1 + cterm2*self.use_2nd_term )

