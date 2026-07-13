import os, sys
import numpy as np

from pathlib import Path
try:
    PathCurrent = Path(__file__).resolve().parent
except NameError:
    PathCurrent = Path.cwd()
PathCurrent = str(PathCurrent)
sys.path.append(PathCurrent+'/../')

is_debug = False
ArgNJK = eval(sys.argv[1])
ArgOpt = eval(sys.argv[2])




sys.path.append(PathCurrent+'/../notebooks/')
from _corrfunc_load import ReadResult_gv, ReadResult_Yobs

def inv_Hartlap_factor( cov, n):
    ## https://arxiv.org/pdf/astro-ph/0608064
    return (n - cov.shape[0] - 2) / (n - 1) #* np.linalg.pinv(cov)

NJK = [ 20**2, 25**2, ][ArgNJK]
cat_gv = ReadResult_gv( NJK , zbin=3)



from emulator.predict import load_emulator
from emulator.MLP_emulator import MLP_emulator

emu = MLP_emulator()
range_om, range_s8 = emu.param_ranges
om_P18 = 0.316


from scipy import optimize

rmin, rmax = 20, 160
cat_gv.apply_cut(rmin, rmax)
rbin = cat_gv.r
emu.set_rbin(rbin)
_aH = emu.aH()

datakeys = [ 
    "gg-l0", "gg-l2", 
    "gu-l1", "gu-l3",
    "uu-l0", "uu-l2"
    ]
vec_dat = np.hstack([
    cat_gv.xi(dkey) for dkey in datakeys
])
mat_cov = cat_gv.cov(keys=datakeys)
vec_aH = [
    1, 1, 
    _aH, _aH, 
    _aH**2, _aH**2, 
]
vec_aH  = ( np.ones((len(rbin), len(vec_aH))) * vec_aH ).T.reshape(-1)
vec_dat /= vec_aH
mat_cov /= vec_aH[None, :] * vec_aH[:, None]
mat_cov /= inv_Hartlap_factor( mat_cov, cat_gv.nsubs )



class ModelFitting:
    def __init__(self, dat_cov, dat_vec, opt=0, ):
        cov_val, cov_vec = np.linalg.eigh(dat_cov)
        eigsInd = cov_val > cov_val.max() *1e-12
        cov_val_inv = 1 / cov_val[eigsInd]
        cov_vec = cov_vec[:, eigsInd]
        self._dcov_vec = cov_vec
        self._dcov_val = cov_val_inv
        self._dvec = dat_vec

        om_P18 = 0.316
        if opt==0:
            self.Nparam = 11
            self._pvec = lambda ps : ( [om_P18, ps[0]], ps[1:4], ps[4:5], ps[5:7], ps[7:9], ps[9:11] )
        elif opt==1:
            self.Nparam = 9
            self._pvec = lambda ps : ( [om_P18, ps[0]], ps[1:4], ps[4:5], ps[5:7], [ps[7], 0], [ps[8], 0] )
        elif opt==2:
            self.Nparam = 8
            self._pvec = lambda ps : ( [om_P18, ps[0]], ps[1:4], ps[4:5], [ps[5], 0.], [ps[6], 0.], [ps[7], 0.] )
        else:
            raise ValueError("Invalid option for model fitting.")
        
    def pvec_to_bias(self, ps):
        r'''
        p, bg, bv, ag, av, ax
        '''
        return self._pvec(ps)

    @staticmethod
    def log_prior(s8):
        if s8 < range_s8[0] or s8 > range_s8[1] : 
            return - np.inf
        return 0
    
    def log_probability(self, theta):
        p, bg, bv, ag, av, ax = self.pvec_to_bias(theta)
        (xi_gg_l0, xi_gg_l2), (xi_gu_l1, xi_gu_l3), (xi_uu_l0, xi_uu_l2) = emu.predict(p, bg, bv, ag, av, ax)
        deltaP = np.hstack([ xi_gg_l0, xi_gg_l2, 
                             xi_gu_l1, xi_gu_l3, 
                             xi_uu_l0, xi_uu_l2, 
                             ]) - self._dvec
        chi2 = self._dcov_val @ (deltaP @ self._dcov_vec)**2 
        lp = self.__class__.log_prior(theta[0])
        llp = lp - 0.5 * chi2
        return llp, llp
    
    def func_minmized(self, ps):
        return - self.log_probability(ps)[0]


lossfunc = ModelFitting(mat_cov, vec_dat, opt=ArgOpt)

np.random.seed(42)
result = {"fun":1e30}
for _ in range(1+1*(not is_debug)):
    init_params = np.random.uniform(1, 2, size=lossfunc.Nparam, )
    init_params[0] = 0.8
    result_ = optimize.minimize(
                lossfunc.func_minmized, init_params, method='Powell', 
                options={'maxiter': 300, 'disp': False, } )
    result = result_

p_bestfit = result["x"]

print( "bestfit :", p_bestfit, flush=True, )
print( r"chi^2 / N", result["fun"] / len(vec_dat) , flush=True, )



import emcee

emu.set_rbin( rbin )
ndim = len(p_bestfit)
nwalkers = 4*ndim
nsteps = 30000 //(2000 if is_debug else 1)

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
fn = f"mcmc_corrfit__Opt{ArgOpt}_CovNJK{cat_gv.nsubs}_rmin{rmin}-rmax{rmax}.npz"
if is_debug:
    fn = "debug__" + fn
np.savez( PathSaved + fn, 
        samples = samples, 
        log_like = log_like, 
        p_bestfit = p_bestfit, 
        autocorr_time = tau
        )
print( "save to : "+ PathSaved + fn + "  ... ", flush=True,  )
