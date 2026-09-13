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
ArgNJK  = eval(sys.argv[1])   ## 0, 1; number of Jackknife sub-samples, 20^2 or 25^2
ArgType = eval(sys.argv[2])   ## 0, 1, 2; the data set, using vel, rsd, or joint fitting
ArgOpt  = eval(sys.argv[3])   ## 0, 1; the fitting parameter set


## ----------------------------------------------------------------------------
## load fitting data
## ----------------------------------------------------------------------------
sys.path.append(PathCurrent+'/../notebooks/')
from _corrfunc_load import ReadResult_gv, ReadResult_Yobs

def inv_Hartlap_factor( cov, n):
    ## https://arxiv.org/pdf/astro-ph/0608064
    return (n - cov.shape[0] - 2) / (n - 1) #* np.linalg.pinv(cov)

NJK = [ 20**2, 25**2, ][ArgNJK]
cat_gv = ReadResult_gv( NJK , zbin=3)


## ----------------------------------------------------------------------------
## load model
## ----------------------------------------------------------------------------
from emulator.predict import load_emulator
from emulator.MLP_emulator import MLP_emulator

emu = MLP_emulator()
range_om, range_s8 = emu.param_ranges
om_P18 = 0.316



## ----------------------------------------------------------------------------
## fitting function
## ----------------------------------------------------------------------------

class FittingData:
    rmin, rmax = 20, 160 
    
    def __init__(self, 
                 cat_gv, 
                 fit_type : str, 
            ):
        print( f"fitting type : {fit_type}", flush=True, )        
        rmin, rmax = self.rmin, self.rmax
        cat_gv.apply_cut(rmin, rmax)
        rbin = cat_gv.r.copy()
        emu.set_rbin(rbin)
        _aH = emu.aH()
        
        if fit_type=='vel':
            datakeys = [ 
                "uu-l0", "uu-l2" 
                ]
            vec_aH = [
                _aH**2, _aH**2,
            ]
        elif fit_type=='rsd':
            datakeys = [ 
                "gg-l0", "gg-l2", 
                ]
            vec_aH = [
                1, 1, 
            ]
        elif fit_type=='joint':
            datakeys = [ 
                "gg-l0", "gg-l2", 
                "gu-l1", #"gu-l3",
                "uu-l0", "uu-l2" 
                ]
            vec_aH = [
                1, 1, 
                _aH, #_aH, 
                _aH**2, _aH**2,
            ]
        elif fit_type=='cross':
            datakeys = [ 
                "gg-l0", "gg-l2", 
                "gu-l1", 
                ]
            vec_aH = [
                1, 1, 
                _aH, 
            ]
            
        vec_dat = np.hstack([
            cat_gv.xi(dkey) for dkey in datakeys
        ])
        mat_cov = cat_gv.cov(keys=datakeys)
        
        vec_aH  = ( np.ones((len(rbin), len(vec_aH))) * vec_aH ).T.reshape(-1)
        vec_dat /= vec_aH
        mat_cov /= vec_aH[None, :] * vec_aH[:, None]
        mat_cov /= inv_Hartlap_factor( mat_cov, cat_gv.nsubs )

        self.fit_type = fit_type
        self.fit_r = rbin
        self._data_vec = vec_dat
        self._data_cov = mat_cov
        self._aH = _aH

    def set_r(self, ):
        emu.set_rbin( self.fit_r )




class ModelFitting:
    def __init__(self, _fitdata, opt=0, ):
        fit_type = _fitdata.fit_type
        dat_vec, dat_cov = _fitdata._data_vec , _fitdata._data_cov
        _fitdata.set_r()
        print( f"ModelFitting : fit_type={fit_type}, opt={opt}", flush=True, )
        
        cov_val, cov_vec = np.linalg.eigh(dat_cov)
        eigsInd = cov_val > cov_val.max() *1e-15
        cov_val_inv = 1 / cov_val[eigsInd]
        cov_vec = cov_vec[:, eigsInd]
        self._dcov_vec = cov_vec
        self._dcov_val = cov_val_inv
        self._dvec = dat_vec
        self.opt = opt
        self.fit_type = fit_type

        om_P18 = 0.316
        
        r'''
            p, bg, bv, ag, ax, av
        '''
        if fit_type=='vel':
            if opt == -1 :            ##### TEST MODE
                self.Nparam = 1
                self._pvec = lambda ps : ( [om_P18, 0.81 ],  
                                           [0, 0, 0, 0], ps[0:1], [0, 0], [0, 0], )
                print("ModelFitting : TEST bias model fitting ... ", flush=True)      ##### 
            else :
                self.Nparam = 2
                self._pvec = lambda ps : ( [om_P18, ps[0]],  
                                           [0, 0, 0, 0], ps[1:2], [0, 0], [0, 0], )
            
        elif fit_type=='rsd':
            if opt == -1 :            ##### TEST MODE
                self.Nparam = 4
                self._pvec = lambda ps : ( [om_P18, 0.81 ], 
                                           [ps[0], ps[1], ps[2], 0], [0, ], [ps[3], 0], [0, 0], )
                print("ModelFitting : TEST bias model fitting ... ", flush=True)      ##### 
            else:
                self.Nparam = 5
                self._pvec = lambda ps : ( [om_P18, ps[0]], 
                                           [ps[1], ps[2], ps[3], 0], [0, ], [ps[4], 0], [0, 0], )
                #raise ValueError(f"Wrong fitting type: fit_type={fit_type}, opt={opt}")
        
        elif fit_type=='joint' or "cross":
            if opt == -1 :            ##### TEST MODE
                self.Nparam = 6
                self._pvec = lambda ps : ( [om_P18, 0.81 ], 
                                           [ps[0], ps[1], ps[2], 0], ps[3:4], [ps[4], 0], [ps[5], 0], )
                print("ModelFitting : TEST bias model fitting ... ", flush=True)      ##### 
            else:
                self.Nparam = 7
                self._pvec = lambda ps : ( [om_P18, ps[0]], 
                                           [ps[1], ps[2], ps[3], 0], ps[4:5], [ps[5], 0], [ps[6], 0], )
                #raise ValueError(f"Wrong fitting type: fit_type={fit_type}, opt={opt}")
                
        else:
            raise ValueError("Invalid option for model fitting.")

        print( f"ModelFitting : number of parameters = {self.Nparam}", flush=True, )
    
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
        if self.opt == -1:                 ##### TEST MODE
            lp = 0
        else:
            lp = self.__class__.log_prior(theta[0])
        if not np.isfinite(lp):
            return lp, lp
        deltaP = self.model(theta) - self._dvec
        chi2 = self._dcov_val @ (deltaP @ self._dcov_vec)**2 
        llp = lp - 0.5 * chi2
        return llp, llp
    
    def func_minmized(self, ps):
        return - self.log_probability(ps)[0]



fit_type = [ 'joint', 'vel', "rsd", ][ArgType]

fitdata = FittingData(cat_gv, fit_type)
lossfunc = ModelFitting( fitdata, opt=ArgOpt-1,  )

np.random.seed(42)
result = {"fun":1e30}
for _ in range( 3-2*is_debug ):
    init_params = np.random.uniform(1, 2, size=lossfunc.Nparam, )
    init_params[0] = 0.8
    result_ = optimize.minimize(
                lossfunc.func_minmized, init_params, method='Powell', 
                options={'maxiter': 300, 'disp': False, } )
    if result["fun"] > result_["fun"]:
        result = result_

p_bestfit = result["x"]

print( "bestfit :", p_bestfit, flush=True, )
print( r"chi^2 / N", result["fun"] / len(fitdata._data_vec) , flush=True, )



import emcee

fitdata.set_r()
ndim = len(p_bestfit)
nwalkers = 4*ndim
nsteps = 50000 //(2000 if is_debug else 1)

initial_scale = np.array([0.01, ] + [0.05, ]*(ndim-1))
initial = p_bestfit + np.random.uniform(-1, 1, (nwalkers, ndim)) * initial_scale[None]
print(lossfunc.log_probability(initial[0]))

sampler = emcee.EnsembleSampler(nwalkers, ndim, lossfunc.log_probability, args=(), ) 
sampler.run_mcmc(initial, nsteps, progress=True)

samples = sampler.get_chain(discard=int(nsteps*0), flat=False)
log_like = sampler.get_blobs(flat=False)
print( "sample size ", samples.shape, flush=True, )

tau = sampler.get_autocorr_time(quiet=True)
print("autocorr_time", tau)


PathSaved = PathCurrent + "/.././data/mcmc_chain/"
fn = f"mcmc_data__CovNJK{cat_gv.nsubs}_{fit_type}_opt{ArgOpt}.npz"
if is_debug:
    fn = "debug__" + fn
np.savez( PathSaved + fn, 
        samples = samples, 
        log_like = log_like, 
        p_bestfit = p_bestfit, 
        autocorr_time = tau, 
        Nbins = len(fitdata._data_vec), 
        )
print( "save to : "+ PathSaved + fn + "  ... ", flush=True,  )
