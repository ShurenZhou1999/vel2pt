import os, sys
import numpy as np

path_current = os.path.dirname(os.path.abspath(__file__))
sys.path.append( path_current + "/../" )
from cosmology._statistic import ToMultipole


is_debug = False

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
    def __init__(self, fn, is_pk=False, ):
        self.fn = fn
        if is_pk:
            self._load_pk()
        else:
            self._load_xi()
    
    def _load_xi(self, ):
        path_flamingo = "/Users/zhoushuren/_Projects/_26_PeculiarVelocity/data/simu_flamingo/"
        loads = np.load(path_flamingo + self.fn, allow_pickle=True )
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
        err_dd = np.std(simss_dd, axis=1) * np.sqrt(nsubs)
        err_du = np.std(simss_du, axis=1) * np.sqrt(nsubs)
        err_uu = np.std(simss_uu, axis=1) * np.sqrt(nsubs)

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
        rs, simss_dd, simss_du, simss_uu = self.rs, self.simss_dd, self.simss_du, self.simss_uu
        nran, nk = simss_dd.shape[1], simss_dd.shape[2]
        a0 = np.zeros((nran, 0, nk))
        rcut = np.where( (rs > rmin) & (rs < rmax) )
        dat = np.hstack([ 
            ( simss_dd[:2].swapaxes(0, 1) if gg else a0 ), 
            ( simss_du[:2].swapaxes(0, 1) if gv else a0 ),
            ( simss_uu[:2].swapaxes(0, 1) if vv else a0 ),
            #simss_uu[:2].swapaxes(0, 1)
        ])[..., rcut].reshape(nran, -1)

        return np.cov(dat, rowvar=False) * self.nsubs


    def _load_pk(self, ):
        path_flamingo = "/Users/zhoushuren/_Projects/_26_PeculiarVelocity/data/simu_flamingo/"
        Dload = np.load(path_flamingo + self.fn, allow_pickle=True )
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



sys.path.append( path_current + "../")
from emulator.predict import load_emulator
from MLP_emulator import MLP_emulator

_aH = 95.7345140379833     ## H(z) /(1+z), where z=0.093 in Planck 2018 cosmology

emu = MLP_emulator()#.set_rbin(rbin)
range_om, range_s8 = emu.param_ranges


sys.path.append("/Users/zhoushuren/_Projects/_26_PeculiarVelocity/ipynb/")
from _corrfunc_load import ReadResult_gv, ReadResult_Yobs

cat_gv = ReadResult_gv(13**2).apply_cut(18, 200)
datakeys = [ 
    "gg-l0", "gg-l2", 
    "gu-l1", "gu-l3",
    "uu-l0", "uu-l2"
    ]
rbin = cat_gv.r
mat_cov = cat_gv.cov(3, datakeys)
vec_aH = [1, 1, _aH, _aH, _aH**2, _aH**2 ]
vec_aH  = ( np.ones((len(rbin), len(vec_aH))) * vec_aH ).T.reshape(-1)
mat_cov /= vec_aH[None, :] * vec_aH[:, None]


## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------

ArgInSim, ArgInSamp = sys.argv[1], sys.argv[2]
SimName = [ "L1_m9", "Planck", "LS8" ][ArgInSim]
dl = DataContainer( f"corrfuncs_{SimName}_z75_sample-{ArgInSamp}_JKs.npz" )
ptrue = [ 
    CosmoParams.D3A, 
    CosmoParams.Planck, 
    CosmoParams.LS8, 
]
rsim, sim_dd, sim_du, sim_uu = dl.rs, dl.sim_dd, dl.sim_du, dl.sim_uu

rmin, rmax = 20, 200
indr = (rsim > rmin) & (rsim < rmax)
emu.set_rbin( rsim[indr] )
vec_dat = np.hstack([ 
    sim_dd[0][indr], sim_dd[1][indr], 
    sim_du[0][indr], sim_du[1][indr], 
    sim_uu[0][indr], sim_uu[1][indr], 
    ])

_mat_cov = mat_cov; mat_cov = np.zeros_like(_mat_cov); nm = indr.sum()
for i in range(6): c1 = slice(i*nm, (i+1)*nm); mat_cov[c1, c1] = _mat_cov[c1, c1]
mat_cov[-2*nm:, -2*nm: ] = _mat_cov[-2*nm:, -2*nm: ]

cov_val, cov_vec = np.linalg.eigh(mat_cov)
eigsInd = cov_val > cov_val.max() *1e-15
cov_val_inv = 1 / cov_val[eigsInd]
cov_vec = cov_vec[:, eigsInd]
mat_InvCov = cov_vec @  np.diag(cov_val_inv) @ cov_vec.T



## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------

from scipy import optimize

rmin, rmax = 20, 200
indr = (rsim > rmin) & (rsim < rmax)
emu.set_rbin( rsim[indr] )

def pvec_to_bias(ps):
    r'''
    p, bg, bv, ag, av, ax
    '''
    return ps[:2], ps[2:5], ps[5:6], ps[6:8], ps[8:10], ps[10:12]

def log_prior(p):
    if  p[0] < 1.02*range_om[0] or p[0] > 0.98*range_om[1] or \
        p[1] < 1.02*range_s8[0] or p[1] > 0.98*range_s8[1] : 
        return - np.inf
    return 0

def log_probability(theta):
    p, bg, bv, ag, av, ax = pvec_to_bias(theta)
    (xi_gg_l0, xi_gg_l2), (xi_gu_l1, xi_gu_l3), (xi_uu_l0, xi_uu_l2) = emu.predict(p, bg, bv, ag, av, ax)
    deltaP = np.hstack([ xi_gg_l0, xi_gg_l2, 
                         xi_gu_l1, xi_gu_l3, 
                         xi_uu_l0, xi_uu_l2, 
                         ]) - vec_dat
    chi2 = cov_val_inv @ (deltaP @ cov_vec)**2 
    lp = log_prior(theta)
    return lp - 0.5 * chi2

def func_minmized(ps):
    return - log_probability(ps)

np.random.seed(42)
result = {"fun":1e30}
for _ in range(1+2*(not is_debug)):
    init_params = np.random.uniform(1, 2, size=12, )
    init_params[:2] = [0.3, 0.8]
    result_ = optimize.minimize(
                func_minmized, init_params, method='Powell', 
                options={'maxiter': 300, 'disp': False, } )
    result = result_

p_bestfit = result["x"]

print( r"chi^2 / N", result["fun"] / len(vec_dat) )



## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------

import emcee
rmin, rmax = 20, 200
indr = (rsim > rmin) & (rsim < rmax)
emu.set_rbin( rsim[indr] )

from pathos.multiprocessing import Pool

ndim = len(p_bestfit)
nwalkers = 4*ndim
nsteps = 200 + 8000 *(not is_debug)

initial_scale = np.array([0.01, ]*2 + [0.05, ]*(ndim-2))
initial = p_bestfit + np.random.uniform(-1, 1, (nwalkers, ndim)) * initial_scale[None]
print(log_probability(initial[0]))

nthreads = eval(os.environ.get("OMP_NUM_THREADS", "1") )
pool = Pool(processes=nthreads)
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(), pool=pool)
sampler.run_mcmc(initial, nsteps, progress=True)

samples = sampler.get_chain(discard=int(nsteps * 0), flat=True)


PathSaved = path_current + "/.././data/mcmc_chain/"
fn = f"mcmc_flamingo_{SimName}_sample-{ArgInSamp}.npz"
if is_debug:
    fn = "is_debug__" + fn
np.savez( PathSaved + fn, 
         samples=samples, p_bestfit=p_bestfit, 
         )
