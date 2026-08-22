import os, sys
import numpy as np
from scipy import optimize

from pathlib import Path
try:
    PathCurrent = Path(__file__).resolve().parent
except NameError:
    PathCurrent = Path.cwd()
PathCurrent = str(PathCurrent)
sys.path.append(PathCurrent+'/../')

is_debug = False



from cosmology._statistic import ToMultipole

class CosmoParams:
    """
    https://flamingo.strw.leidenuniv.nl/simulations.html
    """
    D3A = {
        "h": 0.681,	
        "Omega_m" : 0.306,
        "Omega_L" : 0.694, 
        "Omega_b" : 0.0486, 
        "m_nv" : 0.06, 
        "A_s" : 2.099e-9, 
        "n_s" : 0.967, 
        "sigma_8" : 0.807,
        "S_8" : 0.815,
        "Omega_nv" : 1.39e-3,
    }

    Planck = {
        "h": 0.673,	
        "Omega_m" : 0.316,
        "Omega_L" : 0.684, 
        "Omega_b" : 0.0494, 
        "m_nv" : 0.06, 
        "A_s" : 2.101e-9, 
        "n_s" : 0.966, 
        "sigma_8" : 0.812,
        "S_8" : 0.833,
        "Omega_nv" : 1.42e-3,
    }
    
    LS8 = {
        "h": 0.682,	
        "Omega_m" : 0.305,
        "Omega_L" : 0.695, 
        "Omega_b" : 0.0473, 
        "m_nv" : 0.06, 
        "A_s" : 1.836e-9, 
        "n_s" : 0.965, 
        "sigma_8" : 0.760,
        "S_8" : 0.766,
        "Omega_nv" : 1.39e-3,
    }


class DataContainer:
    def __init__(self, fn, 
                 param = None, 
                 label = None, 
                 is_pk=False, 
                 is_JK = False, ):
        self.is_JK = is_JK
        self.fn = fn
        self.path_flamingo = PathCurrent + "/.././data/corrfunc_measures/simu_flamingo/"
        if is_pk:
            self._load_pk()
        else:
            self._load_xi()
        self.param = param
        self.label = label
    
    def _load_xi(self, ):
        loads = np.load(self.path_flamingo + self.fn, allow_pickle=True )
        redges = loads["redges"]
        rs = 0.5*(redges[1:] + redges[:-1])

        to_xiell = ToMultipole(loads["muedges"])
        sim_dd = [ to_xiell(loads["xi_gg"], ell=ell) for ell in [0, 2, 4] ]
        sim_du = [ to_xiell(loads["xi_gv"], ell=ell) for ell in [1, 3, 5] ]
        sim_uu = [ to_xiell(loads["xi_vv"], ell=ell) for ell in [0, 2, 4] ]
        simss_dd = [ to_xiell(loads["subs_gg"], ell=ell) for ell in [0, 2, 4] ]
        simss_du = [ to_xiell(loads["subs_gv"], ell=ell) for ell in [1, 3, 5] ]
        simss_uu = [ to_xiell(loads["subs_vv"], ell=ell) for ell in [0, 2, 4] ]
        nsubs = simss_dd[0].shape[0]
        if self.is_JK:
            err_dd = np.std(simss_dd, axis=1) *np.sqrt(nsubs)
            err_du = np.std(simss_du, axis=1) *np.sqrt(nsubs)
            err_uu = np.std(simss_uu, axis=1) *np.sqrt(nsubs)
        else:
            ## sub-samples, but combined with 3 sets of repeated measurements
            err_dd = np.std(simss_dd, axis=1) *np.sqrt(3./nsubs)
            err_du = np.std(simss_du, axis=1) *np.sqrt(3./nsubs)
            err_uu = np.std(simss_uu, axis=1) *np.sqrt(3./nsubs)
            ## mean over 3 sets of repeats
            sim_dd, sim_du, sim_uu, = [ np.mean(i, axis=1) for i in [ sim_dd, sim_du, sim_uu, ] ]

        self.sim_dd, self.sim_du, self.sim_uu, \
            self.simss_dd, self.simss_du, self.simss_uu, \
                 self.err_dd, self.err_du, self.err_uu = \
                    [ np.array(i) for i in 
                     [ sim_dd, sim_du, sim_uu, simss_dd, simss_du, simss_uu, err_dd, err_du, err_uu, ]
                    ]
        self.rs = rs
        self.nsubs = nsubs
        
        cosmo = loads["info_cosmo"][()]
        self.L_Mpc = loads["L_Mpc"]
        self.L_Mpc_h = self.L_Mpc * cosmo["h"]
        self.cosmo = cosmo
        #print(self.fn, loads["totMass_range"])
        
    
    def cov_xi(self, rmin=18, rmax=200, 
               gg=True, gv=True, vv=True, ):
        '''
        gg, gv, vv : tuple of two bool variables
        '''
        rs, simss_dd, simss_du, simss_uu = self.rs, self.simss_dd, self.simss_du, self.simss_uu
        nran, nk = simss_dd.shape[1], simss_dd.shape[2]
        a0 = np.zeros((nran, 0, nk))
        rcut = np.where( (rs > rmin) & (rs < rmax) )
        
        if not isinstance(gg, tuple) : gg = (gg, )*2
        if not isinstance(gv, tuple) : gv = (gv, )*2
        if not isinstance(vv, tuple) : vv = (vv, )*2
        dat = np.hstack([ 
            ( simss_dd[0:1].swapaxes(0, 1) if gg[0] else a0 ), 
            ( simss_dd[1:2].swapaxes(0, 1) if gg[1] else a0 ), 
            ( simss_du[0:1].swapaxes(0, 1) if gv[0] else a0 ), 
            ( simss_du[1:2].swapaxes(0, 1) if gv[1] else a0 ), 
            ( simss_uu[0:1].swapaxes(0, 1) if vv[0] else a0 ), 
            ( simss_uu[1:2].swapaxes(0, 1) if vv[1] else a0 ), 
            #simss_uu[:2].swapaxes(0, 1)
        ])[..., rcut].reshape(nran, -1)

        if self.is_JK:
            return np.cov(dat, rowvar=False) * self.nsubs
        else:
            return np.cov(dat, rowvar=False) * (3/self.nsubs)


    def _load_pk(self, ):
        if self.is_JK:
            raise NotImplementedError("JK mode not implemented for _load_pk")
        Dload = np.load(self.path_flamingo + self.fn, allow_pickle=True )
        Dload.keys()
        cosmoInfo = Dload["info_cosmo"][()]
        L_Mpc = Dload["L_Mpc"]
        L_Mpc_h = L_Mpc * cosmoInfo["h"]
        to_xiell = ToMultipole(Dload["muedges"], Dload["uarr"], Dload["kedges"], Vol=L_Mpc_h**3 )

        sim_k = 0.5*(Dload["kedges"][1:] + Dload["kedges"][:-1])
        sim_pk = [ to_xiell(Dload["pk_gg"], ell=ell) for ell in [0, 2, 4] ]
        sim_du = [ to_xiell(Dload["pk_gv"], ell=ell) for ell in [1, 3, 5] ]
        sim_uu = [ to_xiell(Dload["pk_vv"], ell=ell) for ell in [0, 2, 4] ]
        err_pk = [ to_xiell.get_err(Dload["pk_gg"], ell=ell ) for ell in [0, 2, 4] ]
        err_du = [ to_xiell.get_err(Dload["pk_gv"], ell=ell ) for ell in [1, 3, 5] ]
        err_uu = [ to_xiell.get_err(Dload["pk_vv"], ell=ell ) for ell in [0, 2, 4] ]
        sim_k, sim_pk, sim_du, sim_uu, err_pk, err_du, err_uu = \
            [np.array(i)[..., sim_k<2] for i in [ sim_k, sim_pk, sim_du, sim_uu, err_pk, err_du, err_uu, ] ]
        
        self.sim_dd, self.sim_du, self.sim_uu, \
            self.err_dd, self.err_du, self.err_uu = \
                 sim_pk, sim_du, sim_uu, err_pk, err_du, err_uu
        self.ks = sim_k




## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------


from cosmology._cosmo import CosmoModel
sys.path.append("/Users/zhoushuren/mysrc/gravity/PTofLSS/hankel")
sys.path.append("/home/shuren/extension/PTofLSS/hankel")
import C2w


class VelocityShotNoise:
    redges = np.linspace(0, 260, 27)
    vz_sq_mean = 42089500.15026955   ## velocity dispersion in (km/s)^2 of data

    def __init__(self, ):
        om = 0.31
        z  = 0.093
        aH = 100 * np.sqrt( om *(1+z)**3 + (1-om) ) / (1+z)
        L_Mpc_h = 680   ## approximation

        ## set the matter power spectrum
        _pk  = CosmoModel(params={}, z=0.093, )
        _pk.ks = np.logspace(-3.8, 0.5, 1000)
        ks, pk_lin, f_z, fsigma8_z = _pk.ks, _pk.Plin, _pk.f_z, _pk.f_sigma8_z

        ## k, mu
        mus, weis = np.polynomial.legendre.leggauss(12)
        uedges = np.hstack([[0], np.cumsum(weis)]) - 1
        uedges = uedges[len(mus)//2:]
        mus = mus[len(mus)//2:]
        #kedges = np.hstack([ks, 2*ks[-1]-ks[-2]])
        kedges = np.hstack([ 
                    ks[:-1] - 0.5*np.diff(ks), 
                    ks[-2:] + 0.5*np.diff(ks[-2:]),
                    ])
        
        ## matter and velocity power spectra (linear)
        to_xiell = ToMultipole(uedges, mus, 
                            k_edges = kedges, 
                            Vol=L_Mpc_h**3, )
        sigma_v = 2
        DampSq = 1/(1 + 0.5* (ks[:, None] *mus *sigma_v)**2 )
        pkmu_mm = DampSq* pk_lin[:, None] *(1 + f_z *mus**2)**2
        pkmu_mv = DampSq* pk_lin[:, None] *(1 + f_z *mus**2) * 1j*f_z *mus /ks[:, None]
        pkmu_vv = DampSq* pk_lin[:, None] *( f_z *mus /ks[:, None] )**2

        ng_MGS = 4e-3
        pshot_mm = 1/ ng_MGS
        pshot_vv = self.vz_sq_mean /aH**2 /ng_MGS
        #pell_mm = [ to_xiell(pkmu_mm, ell=ell) for ell in [0, 2, 4] ]
        #pell_mv = [ to_xiell(pkmu_mv, ell=ell) for ell in [1, 3, 5] ]
        #pell_vv = [ to_xiell(pkmu_vv, ell=ell) for ell in [0, 2, 4] ]
        redges = self.redges  #np.linspace(0, 200, 21)

        ## Gaussian covariance of multipoles
        Covell_gv_gv = { }
        for ell in [1, 3, 5]:
            for ellp in [1, 3, 5]:
                CovDiag_Pell_Pell = \
                    to_xiell.get_err2( pkmu_mm+pshot_mm, pk_2d_p=0.5* pshot_vv, ell=ell, ellp=ellp ) 
                Covell_gv_gv[(ell, ellp)] = C2w.P2xi_Cov(
                    ks, Cov = np.diag( CovDiag_Pell_Pell ), 
                    l1=ell, l2=ellp, redges = redges, 
                )

        Covell_gv_vv = { }
        for ell in [1, 3, 5]:
            for ellp in [0, 2, 4]:
                CovDiag_Pell_Pell = \
                    to_xiell.get_err2( ( (1j)**(-ell+ellp)*pkmu_mv ).real, pk_2d_p=pshot_vv, ell=ell, ellp=ellp ) 
                Covell_gv_vv[(ell, ellp)] = C2w.P2xi_Cov(
                    ks, Cov = np.diag( CovDiag_Pell_Pell ), 
                    l1=ell, l2=ellp, redges = redges, 
                )
                if np.isnan(Covell_gv_vv[(ell, ellp)]).any():
                    print(ell, ellp, CovDiag_Pell_Pell)

        Covell_vv_vv = { }
        for ell in [0, 2, 4]:
            for ellp in [0, 2, 4]:
                CovDiag_Pell_Pell = \
                    to_xiell.get_err2( pkmu_vv, pk_2d_p=pshot_vv, ell=ell, ellp=ellp ) + \
                    to_xiell.get_err2( pshot_vv, pk_2d_p=0.5*pshot_vv, ell=ell, ellp=ellp )
                Covell_vv_vv[(ell, ellp)] = C2w.P2xi_Cov(
                    ks, Cov = np.diag( CovDiag_Pell_Pell ), 
                    l1=ell, l2=ellp, redges = redges, 
                )
        
        self.Cov_ells = [ Covell_gv_gv, Covell_gv_vv, Covell_vv_vv ]
        self.diag_comps = {
            "gg" : { i : np.zeros(redges.shape[0]-1) for i in [0, 2, 4] },
            "gv" : { i : Covell_gv_gv[(i, i)].diagonal() for i in [1, 3, 5] },
            "vv" : { i : Covell_vv_vv[(i, i)].diagonal() for i in [0, 2, 4] },
        }
    

    def __call__(self, 
                 rmin = 18, 
                 rmax = 200, 
                 kws = None
                 ):
        redges = self.redges
        Covell_gv_gv, Covell_gv_vv, Covell_vv_vv = self.Cov_ells

        rm = 0.5*(redges[1:] + redges[:-1])
        indr = (rm > rmin) & (rm < rmax)
        if kws is None:
            kws = [
            ("gg", 0), 
            ("gg", 2), 
            ("gv", 1), 
            ("gv", 3), 
            ("vv", 0), 
            ("vv", 2), 
        ]
        mw = indr.sum() 
        cov_ll = np.zeros((mw*len(kws), mw*len(kws)))
        for i1, (k1, l1) in enumerate(kws):
            for i2, (k2, l2) in enumerate(kws):
                c1, c2 = slice(i1*mw, (i1+1)*mw), slice(i2*mw, (i2+1)*mw)
                if (k1, k2) == ("gv", "gv"):
                    cov_ll[c1, c2] = Covell_gv_gv[(l1, l2)][indr][:, indr]
                elif (k1, k2) == ("gv", "vv"):
                    cov_ll[c1, c2] = Covell_gv_vv[(l1, l2)][indr][:, indr]
                elif (k1, k2) == ("vv", "gv"):
                    cov_ll[c1, c2] = Covell_gv_vv[(l2, l1)][indr][:, indr].T
                elif (k1, k2) == ("vv", "vv"):
                    cov_ll[c1, c2] = Covell_vv_vv[(l1, l2)][indr][:, indr]
        return cov_ll
    
    def err2(self, 
            ptype='gg', ell=0,
            rmin = 20, 
            rmax = 200, 
        ):
        rm = 0.5*(self.redges[1:] + self.redges[:-1])
        indr = (rm > rmin) & (rm < rmax)
        return self.diag_comps[ptype][ell][indr]
    
    

velshot = VelocityShotNoise()



## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------

from emulator.predict import load_emulator
from emulator.MLP_emulator import MLP_emulator

emu = MLP_emulator()
range_om, range_s8 = emu.param_ranges
om_P18 = 0.316

# test
_ = emu.xi_ell_gu([0.3, 0.8])


class FittingData:
    rmin, rmax = 20, 160 
    def __init__(self, 
                 dl : DataContainer , 
                 fit_type : str, 
            ):
        print( f"fitting type : {fit_type}", flush=True, )
        rsim, sim_dd, sim_du, sim_uu = dl.rs, dl.sim_dd, dl.sim_du, dl.sim_uu
        rmin, rmax = self.rmin, self.rmax
        indr = (rsim > rmin) & (rsim < rmax)
        emu.set_rbin( rsim[indr] )
        
        if fit_type=='vel':
            vec_dat = np.hstack([ 
                sim_uu[0][indr], sim_uu[1][indr],
                ])
            mat_cov = dl.cov_xi(rmin, rmax, False, False, True, )
            cov_velshot = velshot(rmin=rmin, rmax=rmax, 
                                 kws=[ ("vv", 0), ("vv", 2),])
        elif fit_type=='rsd':
            vec_dat = np.hstack([ 
                sim_dd[0][indr], sim_dd[1][indr], 
                ])
            mat_cov = dl.cov_xi(rmin, rmax, True, False, False, ) 
            cov_velshot = velshot(rmin=rmin, rmax=rmax, 
                                 kws=[ ("gg", 0), ("gg", 2),  ])
        elif fit_type=='joint':
            vec_dat = np.hstack([ 
                sim_dd[0][indr], sim_dd[1][indr], 
                sim_du[0][indr], #sim_du[1][indr], 
                sim_uu[0][indr], sim_uu[1][indr], 
                ])
            mat_cov = dl.cov_xi(rmin, rmax, True, (True, False), True, )
            cov_velshot = velshot(rmin=rmin, rmax=rmax, kws=[ 
                            ("gg", 0), ("gg", 2), 
                            ("gv", 1), #("gv", 3), 
                            ("vv", 0), ("vv", 2), 
                            ])
        mat_cov = ( mat_cov + cov_velshot ) *(680/500)**3

        self.fit_type = fit_type
        self.fit_r = rsim[indr]
        self._data_vec = vec_dat
        self._data_cov = mat_cov

    def set_r(self, ):
        emu.set_rbin( self.fit_r )



#ArgInSim, ArgInSamp = eval(sys.argv[1]), eval(sys.argv[2])
ArgIn  = eval(sys.argv[1])
ArgOpt = eval(sys.argv[2])
ArgInSim = ArgIn //5
ArgInSamp = (ArgIn - 5*ArgInSim )%5

SimName = [ "L1_m9", "Planck", "LS8" ][ArgInSim]
ptrue = [ 
    CosmoParams.D3A, 
    CosmoParams.Planck, 
    CosmoParams.LS8, 
][ArgInSim]
dl = DataContainer( 
        f"corrfuncs_{SimName}_z75_sample-{ArgInSamp}_subsRot-64.npz", 
            param = ptrue, 
            label = SimName ,   
            )
print("load data: " + f"corrfuncs_{SimName}_z75_sample-{ArgInSamp}_subsRot-64.npz", flush=True, )
print(f"ArgOpt = {ArgOpt}", flush=True, )




## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------


class ModelFitting:
    def __init__(self, _fitdata, ):  
        fit_type = _fitdata.fit_type
        dat_vec, dat_cov = _fitdata._data_vec , _fitdata._data_cov
        _fitdata.set_r()
        print( f"ModelFitting : fit_type={fit_type}", flush=True, )
        
        cov_val, cov_vec = np.linalg.eigh(dat_cov)
        eigsInd = cov_val > cov_val.max() *1e-15
        cov_val_inv = 1 / cov_val[eigsInd]
        cov_vec = cov_vec[:, eigsInd]
        self._dcov_vec = cov_vec
        self._dcov_val = cov_val_inv
        self._dvec = dat_vec

        om_P18 = 0.316
        
        r'''
            p, bg, bv, ag, ax, av
        '''
        if fit_type=='vel':
            self.Nparam = 2
            self._pvec = lambda ps : ( [om_P18, ps[0]],  
                                       [0, 0, 0, 0], ps[1:2], [0, 0], [0, 0], )
            
        elif fit_type=='rsd':
            #self.Nparam = 6 
            #self._pvec = lambda ps : ( [om_P18, ps[0]], 
            #                           ps[1:5], [0, ], [ps[5], 0], [0, 0], )
            self.Nparam = 5
            self._pvec = lambda ps : ( [om_P18, ps[0]], 
                                       [ps[1], ps[2], ps[3], 0], [0, ], [ps[4], 0], [0, 0], )
        
        elif fit_type=='joint' or "cross":
            #self.Nparam = 8
            #self._pvec = lambda ps : ( [om_P18, ps[0]], 
            #                           ps[1:5], ps[5:6], [ps[6], 0], [ps[7], 0], )
            self.Nparam = 7
            self._pvec = lambda ps : ( [om_P18, ps[0]], 
                                       [ps[1], ps[2], ps[3], 0], ps[4:5], [ps[5], 0], [ps[6], 0], )
                
        else:
            raise ValueError("Invalid option for model fitting.")

        print( f"ModelFitting : number of parameters = {self.Nparam}", flush=True, )
        self.fit_type = _fitdata.fit_type
    
    def pvec_to_bias(self, ps):
        r'''
        p, bg, bv, ag, ax
        '''
        return self._pvec(ps)

    @staticmethod
    def log_prior(s8):
        if s8 < range_s8[0] or s8 > range_s8[1] : 
            return - np.inf
        return 0

    def model(self, theta):
        p, bg, bv, ag, ax = self.pvec_to_bias(theta)
        (xi_gg_l0, xi_gg_l2), (xi_gu_l1, xi_gu_l3), (xi_uu_l0, xi_uu_l2) = emu.predict(p, bg, bv, ag, ax, )
        fit_type = self.fit_type
        
        if   fit_type=='vel':
            mvec = np.hstack([ xi_uu_l0, xi_uu_l2, ])
        elif fit_type=='rsd':
            mvec = np.hstack([ xi_gg_l0, xi_gg_l2, ])
        elif fit_type=='joint':
            mvec = np.hstack([ xi_gg_l0, xi_gg_l2, 
                             xi_gu_l1, #xi_gu_l3, 
                             xi_uu_l0, xi_uu_l2, 
                             ])
        elif fit_type=='cross':
            mvec = np.hstack([ xi_gg_l0, xi_gg_l2, 
                             xi_gu_l1, #xi_gu_l3, 
                             ])
        return mvec
        
    def log_probability(self, theta):
        lp = self.__class__.log_prior(theta[0])
        if not np.isfinite(lp):
            return lp, lp
        deltaP = self.model(theta) - self._dvec
        chi2 = self._dcov_val @ (deltaP @ self._dcov_vec)**2 
        llp = lp - 0.5 * chi2
        return llp, llp
    
    def func_minmized(self, ps):
        return - self.log_probability(ps)[0]





fit_type = [ "joint", "rsd", "vel" ][ArgOpt]
fitdata = FittingData(dl=dl, fit_type=fit_type)
lossfunc = ModelFitting(fitdata)

np.random.seed(2)
result = {"fun":1e30}
for _ in range( 3 - 2*is_debug ):
    init_params = np.random.uniform(1, 2, size=lossfunc.Nparam, )
    init_params[0] = 0.8
    result_ = optimize.minimize(
                lossfunc.func_minmized, init_params, method='Powell', 
                options={'maxiter': 300, 'disp': False, } )
    if result_["fun"] < result["fun"]:
        result = result_

p_bestfit = result["x"]

print( r"chi^2 / N = ", result["fun"] / len(fitdata._data_vec) )


## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------

import emcee
from getdist import plots, MCSamples

fitdata.set_r()
ndim = len(p_bestfit)
nwalkers = 4*ndim
nsteps = 50000 //(2000 if is_debug else 1)

initial_scale = np.array([0.01, ] + [0.05, ]*(ndim-1))
initial = p_bestfit + np.random.uniform(-1, 1, (nwalkers, ndim)) * initial_scale[None]
print(lossfunc.log_probability(initial[0]))

#nthreads = eval(os.environ.get("OMP_NUM_THREADS", "1") )
#pool = Pool(processes=nthreads)
sampler = emcee.EnsembleSampler(nwalkers, ndim, lossfunc.log_probability, args=() )
sampler.run_mcmc(initial, nsteps, progress=True)

samples = sampler.get_chain(discard=int(nsteps*0), flat=False)
log_like = sampler.get_blobs(flat=False)
print( "sample size ", samples.shape, flush=True, )

tau = sampler.get_autocorr_time(quiet=True)
print("autocorr_time", tau)

PathSaved = PathCurrent + "/.././data/mcmc_chain/"
fn = f"mcmc_flamingo_{SimName}_sample-{ArgInSamp}_{fit_type}_rmin{fitdata.rmin}-rmax{fitdata.rmax}.npz"
if is_debug:
    fn = "debug__" + fn
np.savez( PathSaved + fn, 
        samples = samples, 
        log_like = log_like, 
        p_bestfit = p_bestfit, 
        param_true = ptrue, 
        autocorr_time = tau
        )
print( "save to : "+ PathSaved + fn + "  ... ", flush=True,  )
