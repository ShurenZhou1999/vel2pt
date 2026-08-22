import sys, os
import numpy as np
from scipy.interpolate import interp1d
#sys.path.append("/Users/zhoushuren/mysrc/velocileptors")
sys.path.append(os.path.dirname(__file__))
from velocileptors.LPT.lpt_rsd_fftw import (
    LPT_RSD, 
    SphericalBesselTransform, 
    loginterp,
    SphericalBesselTransformNP, 
)


class PV_Correlations(LPT_RSD):
    def __init__(self, k, p, **kwargs, ):
        '''
        The input arguments of `LPT_RSD` are already set. 
        Only `k, p` are required. 
        '''
        lpt_rsd_kwargs = {
            "use_Pzel": False, 
            "third_order": True, "shear": True, "one_loop": True,
            "kIR": None, "cutoff": 10, "extrap_min": -4, "extrap_max": 1, "N": 256*2, "jn": 7, 
            "threads": eval(os.environ.get("OMP_NUM_THREADS", "1") ) , 
            "extrap_min_corrfunc": -4, "extrap_max_corrfunc": 3, "N_corrfunc": 1000
        }
        lpt_rsd_kwargs.update(kwargs)
        LPT_RSD.__init__(self, k, p, **lpt_rsd_kwargs, )
        print( f"PV_Correlations :: using {self.threads} threads", flush=True )  ## DEBUG
        self.ngauss = 6
        self.nmax = 5
        self.dlambda = 0.01
        self.nus, self.ws = np.polynomial.legendre.leggauss(2*self.ngauss)
        self.nus_calc = self.nus[0:self.ngauss]
        self.sphr = SphericalBesselTransformNP(self.k_extrap_corrfunc, L=12, fourier=True)
        
        self.L0 = np.polynomial.legendre.Legendre((1))(self.nus)
        self.L1 = np.polynomial.legendre.Legendre((0,1))(self.nus)
        self.L2 = np.polynomial.legendre.Legendre((0,0,1))(self.nus)
        self.L3 = np.polynomial.legendre.Legendre((0,0,0,1))(self.nus)
        self.L4 = np.polynomial.legendre.Legendre((0,0,0,0,1))(self.nus)
        self.L5 = np.polynomial.legendre.Legendre((0,0,0,0,0,1))(self.nus)
        self.L6 = np.polynomial.legendre.Legendre((0,0,0,0,0,0,1))(self.nus)
        self.Ls = [self.L0, self.L1, self.L2, self.L3, self.L4, self.L5, self.L6, ]
        self.Lws = [ Li*self.ws for Li in self.Ls ]
        
        self.num_uupower_components = 4
        self.sph_uu = SphericalBesselTransform( self.qint, L=self.jn, ncol=self.num_uupower_components, threads=self.threads)
        self.setup_qrfunc_u1u2()
        self.update_power_spectrum_intek()

        if 0:
            from scipy.signal.windows import tukey
            kintp = self.k_extrap_corrfunc
            tukey_alpha = max(  (kintp < 7e-3).sum() /kintp.shape[0], 
                                (kintp > 1e2 ).sum() /kintp.shape[0] )
            self._pk2xi_damping = tukey(kintp.shape[0], tukey_alpha)
        self._pk2xi_damping = np.exp(-(self.k_extrap_corrfunc/10)**2)

    
    def update_power_spectrum_intek(self, kv=None,
            kmin=1e-4, kmax=9, nk = 128, ):
        r'''
        set the $k$ of the outputed power spectrum k-modes, $P(k) = \int Kernel(p1, p2, ...) P(p1) P(p2) ... $

        NOTE : 
            The minimum `k` should be small enough, therefore avoid extrapolation of the oscillatory power spectrum at low-k.
            Here we set it smaller than the `extrap_min_corrfunc`. 
        '''
        if kv is None:
            kv = np.logspace(np.log10(kmin), np.log10(kmax), nk)
        self.kv = kv


    def update_power_spectrum(self, p):
        '''
        update the initial linear poewr spectrum
        '''
        self.p = p
        self.pint = loginterp(self.k, self.p)(self.kint) * np.exp(-(self.kint/self.cutoff)**2)
        self.setup_powerspectrum()
        self.setup_qrfunc_u1u2()

    
    def setup_qrfunc_u1u2(self, ):
        '''
        1-loop terms for the velocity auto-correlation
        '''
        qf = self.qf
        self.Xlin_tot = qf.Xlin
        self.Ylin_tot = qf.Ylin

        ## The zeros-lag in `uu_` variables are removed, 
        ## so that we convert (u1-u2)^2 = 2 u_1^2 - 2 u1 u2   ->   - u1 u2

        ## <u1 u2> linear
        self.uu_Xlin = 1./3. * ( qf.xi0m2 + qf.xi2m2)
        self.uu_Ylin = - qf.xi2m2

        if not self.one_loop:
            self.uu_X13, self.uu_Y13, self.uu_X22, self.uu_Y22, \
            self.puu211_T, self.puu211_V1, self.puu211_V2, self.puu211_V3, \
            self.puu112_T, self.puu112_V1, self.puu112_V2, self.puu112_V3, \
            self.uu_X10, self.uu_Y10 = (0, )*14
            return None

        ## A_ij : < u_1 u_2 > 1-loop
        self.uu_X13 =  1./3. * ( qf.xi0m2loop13 + qf.xi2m2loop13 ) 
        self.uu_Y13 = - qf.xi2m2loop13 
        self.uu_X22 =  1./3. * ( qf.xi0m2loop22 + qf.xi2m2loop22 )
        self.uu_Y22 = - qf.xi2m2loop22
        #self.uu_X13 = self.X13 - 2./3. * qf.xi0m2loop13[0]
        #self.uu_Y13 = self.Y13
        #self.uu_X22 = self.X22 - 2./3. * qf.xi0m2loop22[0]
        #self.uu_Y22 = self.Y22

        ## Wijk : <Psi^(2) u1^(1) u2^{1} >
        self.puu211_T  = qf.xi_l_n(3,-3, _int=  3./ 7 *(   qf.R1+2*qf.R2) )
        self.puu211_V1 = qf.xi_l_n(1,-3, _int= -3./35 *(   qf.R1+2*qf.R2) ) - 0.2*self.puu211_T
        self.puu211_V2 = qf.xi_l_n(1,-3, _int= -3./70 *(-3*qf.R1+4*qf.R2) ) - 0.2*self.puu211_T
        self.puu211_V3 = self.puu211_V2
        ## Wijk : <Psi^(1) u1^(1) u2^{2} >
        self.puu112_T  = qf.xi_l_n(3,-3, _int=  3./14 *(   qf.R1+2*qf.R2+  qf.Q1+2*qf.Q2) )
        self.puu112_V1 = qf.xi_l_n(1,-3, _int= -3./70 *(   qf.R1+2*qf.R2+  qf.Q1+2*qf.Q2) ) - 0.2*self.puu112_T
        self.puu112_V2 = qf.xi_l_n(1,-3, _int= -3./70 *(-4*qf.R1+2*qf.R2+  qf.Q1+2*qf.Q2) ) - 0.2*self.puu112_T
        self.puu112_V3 = qf.xi_l_n(1,-3, _int= -3./70 *(   qf.R1+2*qf.R2-4*qf.Q1+2*qf.Q2) ) - 0.2*self.puu112_T
        
        ## A^{10}_ij : <\delta u_1 u_2>
        xi0m2_10_loop12 = qf.xi_l_n(0,-2, _int=qf.R1+qf.R2+qf.Q5)/7.
        xi2m2_10_loop12 = qf.xi_l_n(2,-2, _int=qf.R1+qf.R2+qf.Q5)/7.
        self.uu_X10 =  xi0m2_10_loop12 + xi2m2_10_loop12
        self.uu_Y10 = - 3 * xi2m2_10_loop12
    
    
    
    ## New Angular Kernels Needed for Peculiar Velocities
    def _d3G0dC3_l_n(self,n,m):
        fnm = self.fnms[n,m]
        c = self.c
        s = self.s
    
        coeff1 = (-6*s**4 + 2*c**4*(1 + m)*(1 + 2*m - 2*n)*(-1 + 2*n) + s**2*c**2*(-5 - 14*m + 28*(1 + m)*n))
        coeff2 = (-(-1 + 2*n)*(6*s**4 + 2*c**4*(1 + 2*m - 2*n)*(1 + m - n) + s**2*c**2*(5 + 14*m - 4*(4 + m)*n)))
    
        ret = coeff1 * self.hyp1[n,m] + coeff2 * self.hyp2[n,m]
    
        ret *= 1/s
    
        return fnm * ret

    def _d3G0dC3_l(self,l,k,nmax=5):
        summand =  (k**(2* (l+np.arange(nmax))) * self.d3G0dC3_l_ns[l,:nmax])[:,None] * self.powerfacs[l:l+nmax,:]
        return np.sum(summand,axis=0) / (k*self.qint)**3
        
    def _d3G0dC2dA_l_n(self,n,m):
        fnm = self.fnms[n,m]
        c = self.c
        s = self.s
    
        coeff1 = 2*c**4*(m*(1 + 2*m) - 4*m*(1 + m)*n + 4*(1 + m)*n**2) - c**2*(1 - 10*m + 20*(1 + m)*n)*s**2 + 2*s**4
        coeff2 = (-1 + 2*n)*(2*c**4*(1 + 2*m - 2*n)*(m - n) - c**2*(1 - 10*m + 4*(3 + m)*n)*s**2 + 2*s**4)
    
        ret = coeff1 * self.hyp1[n,m] + coeff2 * self.hyp2[n,m]
        ret *= fnm/c
    
        return ret

    def _d3G0dC2dA_l(self,l,k,nmax=5):
        summand =  (k**(2* (l+np.arange(nmax))) * self.d3G0dC2dA_l_ns[l,:nmax])[:,None] * self.powerfacs[l:l+nmax,:]
        return np.sum(summand,axis=0) / (k*self.qint)**3
   
    def _d4G0dC2dA2_l_n(self,n,m):
        fnm = self.fnms[n,m]
        c = self.c
        s = self.s
    
        coeff1 = -(2*c**4*(m - 4*m**3 + 2*(1 + m)*(1 + 4*m**2)*n - 4*(1 + m)*(-1 + 4*m)*n**2 + 8*(1 + m)*n**3) -
                c**2*(3 + 12*m*(-2 + 3*m) - 80*(-1 + m**2)*n + 16*(1 + m)*(5 + m)*n**2)*s**2 + 12*(1 - 2*m + 4*(1 + m)*n)*s**4)
        coeff2 =  (-1 + 2*n)*(2*c**4*(-1 + 2*m - 2*n)*(1 + 2*m - 2*n)*(m - n) +
             c**2*(3 + 4*m**2*(9 - 4*n) + 4*n*(8 + 11*n) + 8*m*(-3 + 2*(-4 + n)*n))*s**2 - 12*(1 + 2*m*(-1 + n) + 3*n)*s**4)
    
        ret = coeff1 * self.hyp1[n,m] + coeff2 * self.hyp2[n,m]
    
        return fnm * ret

    def _d4G0dC2dA2_l(self,l,k,nmax=5):
        summand =  (k**(2* (l+np.arange(nmax))) * self.d4G0dC2dA2_l_ns[l,:nmax])[:,None] * self.powerfacs[l:l+nmax,:]
        return np.sum(summand,axis=0) / (k*self.qint)**4

    def _d4G0dCdA3_l_n(self,n,m):
        fnm = self.fnms[n,m]
        c = self.c
        s = self.s
    
        coeff1 = (4*c**4*(m**3*(-2 + 4*n) + m*(-1 + n + 4*n**3) + n*(7 + 4*n*(2 + n)) + m**2*(3 - 2*n*(1 + 4*n))) -
              4*c**2*(3 + 3*m*(-3 + 2*m) + 23*n + (9 - 14*m)*m*n + 2*(1 + m)*(7 + 2*m)*n**2)*s**2 + 3*(1 - 2*m + 4*(1 + m)*n)*s**4)
        coeff2 = (-1 + 2*n)*(-4*c**4*(-1 + 2*m - 2*n)*(-1 + m - n)*(m - n) +
               2*c**2*(-6 + 6*(3 - 2*m)*m - 25*n + 2*m*(7 + 4*m)*n - 8*(2 + m)*n**2)*s**2 + 3*(1 - 2*m + 4*(1 + m)*n)*s**4)
    
        ret = coeff1 * self.hyp1[n,m] + coeff2 * self.hyp2[n,m]
        ret *= s/c
    
        return fnm * ret

    def _d4G0dCdA3_l(self,l,k,nmax=5):
        summand =  (k**(2* (l+np.arange(nmax))) * self.d4G0dCdA3_l_ns[l,:nmax])[:,None] * self.powerfacs[l:l+nmax,:]
        return np.sum(summand,axis=0) / (k*self.qint)**4
   
   
    ### Generalized Function
    def setup_rsd_facs(self,f,nu,D=1,nmax=10):
        super().setup_rsd_facs(f,nu,D=D,nmax=nmax)
        
        self.d3G0dC3_l_ns = np.zeros( (self.jn,nmax) )
        self.d3G0dC2dA_l_ns = np.zeros( (self.jn,nmax) )
        self.d4G0dC2dA2_l_ns = np.zeros( (self.jn,nmax) )
        self.d4G0dCdA3_l_ns = np.zeros( (self.jn,nmax) )

        for ll in range(self.jn):
            for nn in range(nmax):
                self.d3G0dC3_l_ns[ll,nn] = self._d3G0dC3_l_n(ll+nn,ll)
                self.d3G0dC2dA_l_ns[ll,nn] = self._d3G0dC2dA_l_n(ll+nn,ll)
                self.d4G0dC2dA2_l_ns[ll,nn] = self._d4G0dC2dA2_l_n(ll+nn,ll)
                self.d4G0dCdA3_l_ns[ll,nn] = self._d4G0dCdA3_l_n(ll+nn,ll)



    def u1u2_integrals(self, k, nmax=8):

        ksq = k**2
        Kfac = self.Kfac
        f = self.f
        nu = self.nu; kpar = k*nu
        Anu, Bnu = self.Anu, self.Bnu
        
        K = k*self.Kfac; Ksq = K**2
        Knfac = nu*(1+f); Kn = Knfac * k
        
        D2 = self.D**2; D4 = D2**2

        expon = np.exp(-0.5*Ksq * D2* (self.XYlin - self.sigma))
        exponm1 = np.expm1(-0.5*Ksq * D2* (self.XYlin - self.sigma))
        suppress = np.exp(-0.5*Ksq * D2* self.sigma)

        ## TEST ######################
        #Xloop = self.XYlin + ( self.X22 + self.Y22) + 2* ( self.X13 + self.Y13 )
        #expon = np.exp(-0.5*Ksq * D2* (Xloop - Xloop[-1]))
        #suppress = np.exp(-0.5*Ksq * D2* Xloop[-1])
        ## TEST ######################



        A = k*self.qint*self.c
        C = k*self.qint*self.s
        
        G0s =  [self._G0_l(ii,k,nmax=nmax)    for ii in range(self.jn)] + [0] + [0] + [0] + [0]
        dGdAs =  [self._dG0dA_l(ii,k,nmax=nmax) for ii in range(self.jn)] + [0] + [0] + [0]
        dGdCs = [self._dG0dC_l(ii,k,nmax=nmax) for ii in range(self.jn)] + [0] + [0] + [0]
        d2GdA2s = [self._d2G0dA2_l(ii,k,nmax=nmax) for ii in range(self.jn)] + [0] + [0]
        d2GdCdAs = [self._d2G0dCdA_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0] + [0]
        d2GdC2s = [self._d2G0dC2_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0] + [0]
        d3GdA3s = [self._d3G0dA3_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0]
        d3GdCdA2s = [self._d3G0dCdA2_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0]
        d3GdC2dAs = [self._d3G0dC2dA_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0]
        d3GdC3s = [self._d3G0dC3_l(ii,k,nmax=nmax) for ii in range(self.jn) ] + [0]
        d4GdA4s = [self._d4G0dA4_l(ii,k,nmax=nmax) for ii in range(self.jn) ]
        d4GdCdA3s = [self._d4G0dCdA3_l(ii,k,nmax=nmax) for ii in range(self.jn) ]
        d4GdC2dA2s = [self._d4G0dC2dA2_l(ii,k,nmax=nmax) for ii in range(self.jn) ]

        G01s = [-(dGdAs[ii] + 0.5*A*G0s[ii-1])   for ii in range(self.jn)]
        G02s = [-(d2GdA2s[ii] + A * dGdAs[ii-1] + 0.5*G0s[ii-1] + 0.25 * A**2 *G0s[ii-2]) for ii in range(self.jn)]
        G03s = [d3GdA3s[ii] + 1.5*A*d2GdA2s[ii-1] + 1.5*dGdAs[ii-1] \
                 + 0.75*A**2*dGdAs[ii-2] + 0.75*A*G0s[ii-2] + A**3/8.*G0s[ii-3] for ii in range(self.jn)]
        G04s = [d4GdA4s[ii] + 2*A*d3GdA3s[ii-1] + 3*d2GdA2s[ii-1] \
                + 1.5*A**2*d2GdA2s[ii-2] + 3*A*dGdAs[ii-2] + 0.75*G0s[ii-2]\
                + 0.5*A**3*dGdAs[ii-3] + 0.75*A**2*G0s[ii-3]\
                + A**4/16. * G0s[ii-4] for ii in range(self.jn)]
                 
        G10s = [ dGdCs[ii] + 0.5*C*G0s[ii-1]  for ii in range(self.jn)]
        
        G11s = [ d2GdCdAs[ii] + 0.5*C*dGdAs[ii-1] + 0.5*A*dGdCs[ii-1] + 0.25*A*C*G0s[ii-2] for ii in range(self.jn)]
        G20s = [-(d2GdC2s[ii] + C * dGdCs[ii-1] + 0.5*G0s[ii-1] + 0.25 * C**2 *G0s[ii-2]) for ii in range(self.jn)]
        G12s = [-(d3GdCdA2s[ii] + 0.5*C*d2GdA2s[ii-1] + A*d2GdCdAs[ii-1] + 0.5*dGdCs[ii-1]\
                  + 0.5*A*C*dGdAs[ii-2] + 0.25*A**2*dGdCs[ii-2] + 0.25*C*G0s[ii-2] + A**2*C/8*G0s[ii-3])  for ii in range(self.jn)]

        G13s = [-(d4GdCdA3s[ii] + 1.5 * d2GdCdAs[ii-1] + 1.5 * A * d3GdCdA2s[ii-1] + 0.5 * C * d3GdA3s[ii-1]\
                + 0.75 * (A * dGdCs[ii-2] + C * dGdAs[ii-2] + A**2 * d2GdCdAs[ii-2] + A*C * d2GdA2s[ii-2])\
                + 0.125 * (3*A*C*G0s[ii-3] + A**3 * dGdCs[ii-3] + 3*A**2*C*dGdAs[ii-3]) + A**3*C/16*G0s[ii-4]) for ii in range(self.jn)]
                
        G21s = [ d3GdC2dAs[ii] + C * d2GdCdAs[ii-1] + 0.5 * dGdAs[ii-1] + 0.5 * A * d2GdC2s[ii-1]\
                + 0.25 * C**2 * dGdAs[ii-2] + 0.5 * A*C * dGdCs[ii-2] + 0.25 * A * G0s[ii-2]\
                + 0.125 * A*C**2 * G0s[ii-3] for ii in range(self.jn) ]
        
        G30s = [-(d3GdC3s[ii] + 1.5 * C* d2GdC2s[ii-1] + 1.5 * dGdCs[ii-1] + \
                  0.75 * C**2 * dGdCs[ii-2] + 0.75 * C * G0s[ii-2] + \
                  0.125 * C**3 * G0s[ii-3]) for ii in range(self.jn)]
        
        G22s = [ d4GdC2dA2s[ii] + 0.5 * d2GdC2s[ii-1] + A * d3GdC2dAs[ii-1] + 0.5 * d2GdA2s[ii-1] + C * d3GdCdA2s[ii-1] +\
                 0.25 * G0s[ii-2] + 0.5 * C * dGdCs[ii-2] + 0.25 * A**2 * d2GdC2s[ii-2] + \
                 0.5 * A * dGdAs[ii-2] + A*C * d2GdCdAs[ii-2] + 0.25 * C**2 * d2GdA2s[ii-2] +\
                 0.125 * (A**2 + C**2) * G0s[ii-3] + 0.25 * A*C * (A * dGdCs[ii-3] + C * dGdAs[ii-3]) +\
                 A**2*C**2/16 * G0s[ii-4] for ii in range(self.jn) ]

        ret = np.zeros(self.num_uupower_components)
        
        
        bias_integrands = np.zeros( (self.num_uupower_components,self.N)  )
                            
        for l in range(self.jn):
            
            mu0 = G0s[l]
            nq1 = self.Anu * G01s[l] + self.Bnu * G10s[l]
            mu_nq1 = self.Anu * G02s[l] + self.Bnu * G11s[l]
            nq2 = self.Anu**2 * G02s[l] + 2 * self.Anu * self.Bnu * G11s[l] + self.Bnu**2 * G20s[l]
            mu1 = G01s[l]
            mu2 = G02s[l]
            mu3 = G03s[l]
            mu2_nq1 = self.Anu * G03s[l] + self.Bnu * G12s[l]
            mu_nq2 = self.Anu**2 * G03s[l] + 2*self.Anu*self.Bnu*G12s[l] + self.Bnu**2*G21s[l]
            nq3 = self.Anu**3 * G03s[l] + 3*self.Anu**2*self.Bnu*G12s[l] + 3*self.Anu*self.Bnu**2*G21s[l] + self.Bnu**3*G30s[l]
            mu4 = G04s[l]
            mu3_nq1 = self.Anu * G04s[l] + self.Bnu * G13s[l]
            mu2_nq2 = self.Anu**2 * G04s[l] + 2*self.Anu*self.Bnu*G13s[l] + self.Bnu**2*G22s[l]
            
            ## <u1 u2> linear
            bias_integrands[0,:] = self.uu_Xlin * mu0 + self.uu_Ylin * nq2  
            ## <Delta u_1> <Delta u_2> 
            bias_integrands[0,:] += 0.25 * ( self.Xlin_tot**2 * Kn**2 * mu0 
                                    + 2 * self.Xlin_tot*self.Ylin_tot * Kn*K*mu_nq1 
                                    + self.Ylin_tot**2 * K**2 * mu2_nq2 )
            ## expansion of RSD factor at high-k
            bias_integrands[0,:] += - 0.5 * Ksq * self.Xlin_gt * (self.uu_Xlin * mu0 + self.uu_Ylin * nq2) \
                                    - 0.5 * Ksq * self.Ylin_gt * (self.uu_Xlin * mu2 + self.uu_Ylin * mu2_nq2)
            
            if self.one_loop:
                ## <u1 u2> 1-loop
                bias_integrands[0,:] += 1.0 * (
                    (6*self.uu_X13 + 4*self.uu_X22 ) * mu0 + (6*self.uu_Y13 + 4*self.uu_Y22 ) * nq2 
                )
                ## TODO : Why the additional -1/2 is needed above ?
                ## < Delta u_1 u_2 > 
                bias_integrands[0,:] += 1.0 * (
                                        - ( K *mu1 + f*kpar*nq1 ) *  self.puu211_V1  \
                                        - ( Kn*nq1 + f*kpar*nq1 ) * (self.puu211_V2 + self.puu211_V3)   \
                                        - ( K *mu_nq2 + f*kpar *nq3 ) * self.puu211_T
                )
                bias_integrands[0,:] += 1.0 * (
                                        - 4 * K *mu1 * self.puu112_V1  \
                                        - 4 * Kn*nq1 *(self.puu112_V2 + self.puu112_V3)  \
                                        - 4 * K*mu_nq2 * self.puu112_T 
                )
                
                '''
                bias_integrands[0,:] += (6*self.X13 + 4*self.X22) * mu0 + (6*self.Y13 + 4*self.Y22) * nq2 

                bias_integrands[0,:] +=  \
                                (-4 *(K*mu1 + Kn*nq1) - 2*(Kn + f*kpar)*nq1 ) * self.V1 + \
                                (-4 * Kn * nq1 - K * mu1 - f*kpar*nq1)*self.V3  + \
                                (-5 * K * mu_nq2 - f*kpar * nq3) * self.T # Wijk
                '''
            
            if 0 and self.one_loop:
                Xloop, Yloop = (6*self.X13 + 4*self.X22), (6*self.Y13 + 4*self.Y22)
                bias_integrands[0,:] += 0.5 * ( self.Xlin_tot*Xloop * Kn**2 * mu0 
                                        + (self.Xlin_tot*Yloop + Xloop* self.Ylin_tot) * Kn*K*mu_nq1 
                                        + self.Ylin_tot*Yloop * K**2 * mu2_nq2 )
                
                mu_nq3 = self.Anu**3 * G04s[l] + 3*self.Anu**2*self.Bnu*G13s[l] + 3*self.Anu*self.Bnu**2*G22s[l] #+ self.Bnu**3*G31s[l]
                nq4 = self.Anu**4 * G04s[l] + 4*self.Anu**3*self.Bnu*G13s[l] + 6*self.Anu**2*self.Bnu**2*G22s[l] #+ 4*self.Anu*self.Bnu**3*G31s[l] + self.Bnu**4*G40s[l]
                mu3_nq2 = 0 # self.Anu**2 * G05s[l] + 2*self.Anu*self.Bnu*G14s[l] + self.Bnu**2*G23s[l]
                mu2_nq3 = 0 # self.Anu**3 * G05s[l] + 3*self.Anu**2*self.Bnu*G14s[l] + 3*self.Anu*self.Bnu**2*G23s[l] + self.Bnu**3*G32s[l]

                bias_integrands[0, :] += (
                    -0.5 * (
                        2*(Ksq + 2*f*Kn*kpar) * mu0 * self.X13
                        + 2*(Ksq*mu2 + 2*f*K*kpar*mu_nq1) * self.Y13
                        + (Ksq + 2*f*Kn*kpar + f**2*kpar**2) * mu0 * self.X22
                        + (Ksq*mu2 + 2*f*K*kpar*mu_nq1 + f**2*kpar**2*nq2) * self.Y22
                    ) * self.uu_Xlin
                    -0.5 * (
                        2*(Ksq + 2*f*Kn*kpar) * nq2 * self.X13
                        + 2*(Ksq*mu2_nq2 + 2*f*K*kpar*mu_nq3) * self.Y13
                        + (Ksq + 2*f*Kn*kpar + f**2*kpar**2) * nq2 * self.X22
                        + (Ksq*mu2_nq2 + 2*f*K*kpar*mu_nq3 + f**2*kpar**2*nq4) * self.Y22
                    ) * self.uu_Ylin
                )
                bias_integrands[0, :] += (
                    0.5 * (
                        2*K*( Ksq + f*K*kpar) * mu1 * self.V1
                        + Ksq * (K*mu1 + f*kpar*nq1) * self.V3
                        + Ksq * (K*mu3 + f*kpar*mu2_nq1) * self.T
                    ) * self.uu_Xlin
                    + 0.5 * (
                        2*K*( Ksq + f*K*kpar) * mu_nq2 * self.V1
                        + Ksq * (K*mu_nq2 + f*kpar*nq3) * self.V3
                        + Ksq * (K*mu3_nq2 + f*kpar*mu2_nq3) * self.T
                    ) * self.uu_Ylin
                )
            
            ## <u1 u2> <\Delta(\delta_1+\delta_2)>
            bias_integrands[1,:] = -2* self.Ulin* K* (self.uu_Xlin*mu1 + self.uu_Ylin*mu_nq2)
            ## -1/4 <\Delta u_{12}> <u_{12}(\delta_1+\delta_2)>
            bias_integrands[1,:] +=    self.Ulin* ( Kn*nq1 *self.Xlin_tot + K*mu_nq2 *self.Ylin_tot )
            ## <(\delta_1+\delta_2) u1 u2>
            bias_integrands[1,:] += 2 * (self.uu_X10 * mu0 + self.uu_Y10 * nq2)  
            
            ## <u2\delta_1> <u1\delta_2>  +  <u1 u2> <\delta_1 \delta_2>
            bias_integrands[2,:] = -0.5 * self.Ulin**2 * nq2 + self.corlin * (self.uu_Xlin * mu0 + self.uu_Ylin * nq2)
            
            # Counterterm
            bias_integrands[-1,:] =  self.corlin * mu0
                                   
            # multiply by IR exponent
            bias_integrands = bias_integrands * expon * (-2./k/self.qint)**l
            if l == 0:
                bias_integrands -= bias_integrands[:,-1][:,None]
                
            # do FFTLog
            ktemps, bias_ffts = self.sph_uu.sph(l, bias_integrands)
            ret += interp1d(ktemps, bias_ffts)(k)

        return 4*suppress*np.pi*ret
    


    def pk2xi(self, kv, pks, ell):
        r'''
        convert the basis spectra $P_\ell$ to correlation functions $\xi_\ell$
        '''
        xis = [ ]
        for i in range(pks.shape[1]):
            p_int = loginterp(kv, pks[:, i])(self.k_extrap_corrfunc) * self._pk2xi_damping 
            s, xi = self.sphr.sph(ell, p_int)
            xis.append(xi)
        return s, np.array(xis).T
    


    ## ------------------------------------------------------------------------------
    ## velocity auto-correlation tables
    ## ------------------------------------------------------------------------------


    def make_table_u1u2(self, f, nu, ):
        self.setup_rsd_facs(f, nu, nmax=self.nmax)
        kv, nk = self.kv, len(self.kv)
        
        table = np.zeros([nk, self.num_uupower_components])
        for foo in range(nk):
            table[foo, :] = self.u1u2_integrals(kv[foo], nmax=self.nmax)
        table[:, :] *= f**2    ## v^2 / (aH)^2 
        return kv, table
        

    def make_multipoles_tables_u1u2(self, 
            ells, f, 
            apar=1, aperp=1, 
            outout_pk = False, 
            not_rsd = False, 
        ):
        kv, nk = self.kv, len(self.kv)
        table_nus = np.zeros((len(self.nus), nk, self.num_uupower_components+2 ))

        for ii, nu in enumerate(self.nus_calc):
            fac = np.sqrt(1 + nu**2 * ((aperp/apar)**2-1))
            k_apfac = fac / aperp
            nu_true = nu * aperp/apar/fac
            if not_rsd : flin = 1e-12
            else : flin = f
            self.setup_rsd_facs(flin, nu_true, nmax=self.nmax)

            for jj, k in enumerate(kv):
                ktrue = k_apfac * k 
                pterms = self.u1u2_integrals(ktrue, nmax=self.nmax)
                table_nus[ii, jj, :-3] = pterms[:-1] *f**2     ##  \psi^2  ->  u^2 = [v/(aH)]^2 
                za = pterms[-1]    ## Plin   ( v = \delta /k)
                table_nus[ii, jj, -3] = za
                table_nus[ii, jj, -2] = nu_true**2 * za
                table_nus[ii, jj, -1] = nu_true**4 * za
    
        table_nus[self.ngauss:,:,:] = (-1)**(ells[0]) * np.flip(table_nus[0:self.ngauss],axis=0) # we assume all the ells are the same parity
        tables_ells = {}
        vol_fac = apar * aperp**2
        for ell in ells:
            tables_ells[ell] = 0.5 * (2*ell+1) * np.sum((self.Lws[ell])[:,None,None]*table_nus, axis=0) 
            tables_ells[ell] /= vol_fac
        if outout_pk:
            return kv, [tables_ells[l] for l in ells]
        
        xi_list = [ ]
        for ell in ells:
            s, xis = self.pk2xi(kv, tables_ells[ell], ell)
            xi_list.append( xis * (-1)**(ell//2) )    ## (-i)^\ell factr arising from Pk -> xi conversion.
        return s, xi_list
    


    
    ## ------------------------------------------------------------------------------
    ## velocity cross-correlation tables
    ## ------------------------------------------------------------------------------
    
    def make_ptable_all_nu(self, f, aperp=1, apar=1 ):
        kv, nk = self.kv, len(self.kv)
        ## We setup two third terms in the calculation, and do NOT discard them here. 
        ## Additional two cols are kept for counterterms. 
        pknutable = np.zeros((len(self.nus), nk, self.num_power_components + 2 ))

        for ii, nu in enumerate(self.nus_calc):
            fac = np.sqrt(1 + nu**2 * ((aperp/apar)**2-1))
            k_apfac = fac / aperp
            nu_true = nu * aperp/apar/fac
            self.setup_rsd_facs(f, nu_true, nmax=self.nmax )
            for foo in range(nk):
                pterms = self.p_integrals(kv[foo], nmax=self.nmax, old=False)
                pknutable[ii, foo, :-2] = pterms[:] 

        pknutable[self.ngauss:,:,:] = np.flip(pknutable[0:self.ngauss], axis=0)
        return pknutable


    def make_Xi_n_table(self, f, apar=1, aperp=1, ):
        ## get the basis spectra and their derivatives. Notice that the last 3 cols are empty, leaving for counterterms.
        kv = self.kv
        pknutable_m = self.make_ptable_all_nu( f * (1 - self.dlambda), aperp=aperp, apar=apar,)
        pknutable_p = self.make_ptable_all_nu( f * (1 + self.dlambda), aperp=aperp, apar=apar,)
        pknutable   = self.make_ptable_all_nu( f * 1, aperp=aperp, apar=apar, )
        pknu_linPk  = 1. * pknutable[:, :, -3]
        ## 
        self.make_ptable( f=0, nu=1, kv = kv, nmax=self.nmax, )   ## any `nu` is OK
        pktable_not_rsd = np.zeros((len(kv), self.num_power_components))
        pktable_not_rsd[:, :12] = self.pktable[:, 1:13]
        pktable_not_rsd[:, 12]  = kv**2 * self.pktable[:, 13]    ## Plin -> k^2 Plin

        # Compute derivatives
        dPdlambda   = (pknutable_p - pknutable_m)/(2 * self.dlambda)
        d2Pdlambda2 = (pknutable_p - 2*pknutable + pknutable_m) / self.dlambda**2
        
        # These are factors such that nu_true is the "true" los angle and ktrue = ktrue_fac * k
        fac = np.sqrt(1 + self.nus**2 * ((aperp/apar)**2-1))
        nu_trues = self.nus * aperp/apar /fac
        ktrue_fac = fac / aperp

        # derivative formula for velocity statistics
        kpars_true = (nu_trues * ktrue_fac)[:, None, None] * kv[None, :, None]
        dPdlambda   /= kpars_true 
        d2Pdlambda2 /= kpars_true**2 

        ## set the counterterms for the pairwise velocity and dispersion
        ## NOTE : the power of k for the counterterms.
        ##      2 for density  (k^2 \delta^2)
        ##      1 for density-velocity cross  (k^2 \delta v = k^2 \delta(\delta/k) = k \delta^2)
        ##      0 for velocity auto-correlation  (k^2 v^2 = k^2 (\delta/k)^2 = \delta^2)
        nu_true = nu_trues[ :, None, ]
        k_true  = ktrue_fac[:, None, ] * kv[None, :, ]
        for pks, kpow, nupow in zip([pknutable, dPdlambda, d2Pdlambda2], [2, 1, 0], [0, 1, 0]):
            pks[:, :, -3] = k_true**kpow * nu_true** nupow    * pknu_linPk
            pks[:, :, -2] = k_true**kpow * nu_true**(nupow+2) * pknu_linPk
            pks[:, :, -1] = k_true**kpow * nu_true**(nupow+4) * pknu_linPk
        '''
        pknutable[:, :, -3] = k_true**2 * pknu_linPk
        pknutable[:, :, -2] = k_true**2 * nu_true**2 * pknu_linPk
        pknutable[:, :, -1] = k_true**2 * nu_true**4 * pknu_linPk
        dPdlambda[:, :, -3] = k_true    * nu_true    * pknu_linPk
        dPdlambda[:, :, -2] = k_true    * nu_true**3 * pknu_linPk
        dPdlambda[:, :, -1] = k_true    * nu_true**5 * pknu_linPk
        d2Pdlambda2[:, :, -3] = pknu_linPk
        d2Pdlambda2[:, :, -2] = nu_true**2 * pknu_linPk
        d2Pdlambda2[:, :, -1] = nu_true**4 * pknu_linPk
        '''

        return kv, pknutable, dPdlambda, d2Pdlambda2, pktable_not_rsd


    def make_multipoles_tables(self, f, 
            apar=1, aperp=1, 
            outout_pk = False, 
        ):
        kv, pknutable, dPdlambda, d2Pdlambda2, pktable_not_rsd = self.make_Xi_n_table(f, apar=apar, aperp=aperp,)

        # Now Compute Multipoles
        vol_fac = apar * aperp**2
        Xi0_0 = 0.5 * np.sum( self.Lws[0][:,None,None] * pknutable, axis=0) /vol_fac
        Xi0_2 = 2.5 * np.sum( self.Lws[2][:,None,None] * pknutable, axis=0) /vol_fac
        Xi0_4 = 4.5 * np.sum( self.Lws[4][:,None,None] * pknutable, axis=0) /vol_fac

        Xi1_1 = 1.5 * np.sum( self.Lws[1][:,None,None] * dPdlambda, axis=0) /vol_fac
        Xi1_3 = 3.5 * np.sum( self.Lws[3][:,None,None] * dPdlambda, axis=0) /vol_fac
        Xi1_5 = 5.5 * np.sum( self.Lws[5][:,None,None] * dPdlambda, axis=0) /vol_fac

        #Xi2_0 = 0.5 * np.sum( self.Lw0[:,None,None] * d2Pdlambda2, axis=0) /vol_fac
        #Xi2_2 = 2.5 * np.sum( self.Lw2[:,None,None] * d2Pdlambda2, axis=0) /vol_fac
        #Xi2_4 = 4.5 * np.sum( self.Lw4[:,None,None] * d2Pdlambda2, axis=0) /vol_fac

        if outout_pk:
            return kv, (Xi0_0, Xi0_2, Xi0_4), (Xi1_1, Xi1_3, Xi1_5), pktable_not_rsd

        s, xi_p0 = self.pk2xi(kv, Xi0_0, 0)
        s, xi_p2 = self.pk2xi(kv, Xi0_2, 2)
        s, xi_p4 = self.pk2xi(kv, Xi0_4, 4)
        s, xi_v1 = self.pk2xi(kv, Xi1_1, 1)
        s, xi_v3 = self.pk2xi(kv, Xi1_3, 3)
        s, xi_v5 = self.pk2xi(kv, Xi1_5, 5)
        s, xi_real = self.pk2xi(kv, pktable_not_rsd, 0)

        ## NOTE : 
        ## The additional minus sign (-1)^\ell come from the transformation from `P_\ell` to `\xi_\ell`, 
        ## where the $(-i)^\ell$ term is required but not included in `sph.sph` (given the Fourier transform conversion in the paper!). 
        ## The additional (-i)^n arise because of the derivative formula for velocity (Eq.(28)), `n` is the power of pairwise velocity. 
        ## In total, there is $(-i)^{\ell+n}$. 
        xi_p2 *= - 1 
        xi_v1 *= - 0.5 
        xi_v3 *=   0.5 
        xi_v5 *= - 0.5
        #xi_s0 *= - 1
        #xi_s2 *=   1
        #xi_s4 *= - 1
        
        return s, (xi_p0, xi_p2, xi_p4), (xi_v1, xi_v3, xi_v5), xi_real  #, (xi_s0, xi_s2, xi_s4)




def BiasCoevolution(
        bL1, bL2, bLs, 
):
    '''
    Eq.(4.8) in :
    https://arxiv.org/abs/2005.00523
    '''
    return [
        1. + bL1, 
        bL2 + 8./21. * bL1, 
        bLs - 2./7.  * bL1  
    ]