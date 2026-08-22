import os, sys
import numpy as np


is_debug = False
Itask, Ntask = eval(sys.argv[1]), eval(sys.argv[2])
print( f"Task {Itask} / {Ntask} ", flush=True )


## ---------------------------------------------------------------------------
path_current = os.path.dirname(os.path.abspath(__file__))   
sys.path.append(path_current + '/../')
print( "current file path: ", path_current, flush=True )
from cosmology._cosmo import CosmoModel
from cosmology._velocisaurus import PV_Correlations

_pk  = CosmoModel(params={}, z=0.093, )
ks, pk_lin, f_z, fsigma8_z = _pk.ks, _pk.Plin, _pk.f_z, _pk.f_sigma8_z
lpt_pv = PV_Correlations( ks, pk_lin, )


## ---------------------------------------------------------------------------
om_ul = [0.28, 0.34]   ## Omega_m
s8_ul = [0.01, 3.0 ]   ## sigma_8

from scipy.stats import qmc
rng = np.random.default_rng(seed=0)
sampler = qmc.Sobol(d=2, scramble=True, rng=rng)

Nsamples = 2**15
s8_off = 1.2
frac = 0.8
ss1 = sampler.random(n = int(Nsamples*frac) )[:]
ss1[:, 0] = ss1[:, 0] *np.diff(om_ul) + om_ul[0]
ss1[:, 1] = ss1[:, 1] *s8_off + s8_ul[0]
ss2 = sampler.random(n = Nsamples - int(Nsamples*frac) )[:]
ss2[:, 0] = ss2[:, 0] *np.diff(om_ul) + om_ul[0]
ss2[:, 1] = ss2[:, 1] *(np.diff(s8_ul)-s8_off) + s8_ul[0] + s8_off

sobol_samples = np.concatenate([ss1, ss2])
np.random.seed(0)
np.random.shuffle(sobol_samples)


sobol_samples = np.array_split(sobol_samples, Ntask)[Itask]
if is_debug:
    sobol_samples = sobol_samples[:2]

print( sobol_samples.shape )
print( sobol_samples[:, 0].min(), sobol_samples[:, 0].max() )
print( sobol_samples[:, 1].min(), sobol_samples[:, 1].max() )



## ---------------------------------------------------------------------------
class Container:
    def __init__(self, ):
        self.param_input = [ ]
        self.param_f_z   = [ ]
        self.param_fs8_z = [ ]
        self.param_f_0   = [ ]
        self.param_fs8_0 = [ ]
        self.s = None
        self.p0 , self.p2 , self.p4  = [ ], [ ], [ ]
        self.u1 , self.u3 , self.u5  = [ ], [ ], [ ]
        self.uu0, self.uu2, self.uu4 = [ ], [ ], [ ]
        self.xi_real = [ ]

    def fill(self, s, 
             p0, p2, p4, 
             u1, u3, u5, 
             uu0, uu2, uu4, 
             xi_real, ):
        inds = np.where( (s>1) & (s<300) )
        s, p0, p2, p4, u1, u3, u5, uu0, uu2, uu4, xi_real = [
            pk[inds] for pk in [s, p0, p2, p4, u1, u3, u5, uu0, uu2, uu4, xi_real ]
        ]
        self.s = s
        self.p0.append( p0 )
        self.p2.append( p2 )
        self.p4.append( p4 )
        self.u1.append( u1 )
        self.u3.append( u3 )
        self.u5.append( u5 )
        self.uu0.append( uu0 )
        self.uu2.append( uu2 )
        self.uu4.append( uu4 )
        self.xi_real.append( xi_real )
        
    def down(self, ):
        '''
        reduce the size of data by linear sampling in `s`
        '''
        outs = [ #self.s.copy(), \
            np.array(self.p0), np.array(self.p2), np.array(self.p4), \
            np.array(self.u1), np.array(self.u3), np.array(self.u5), \
            np.array(self.uu0), np.array(self.uu2), np.array(self.uu4), \
            np.array(self.xi_real), 
        ]
        s = self.s.copy()
        smin, smax, spoints = 12, 220, 70
        inds = np.unique([
            min((s < i).sum(), s.shape[0]-1) for i in np.linspace( smin, smax, spoints )
        ])
        return [ s[inds], ] + [ out[:, inds, :] for out in outs ]
    

container = Container()

for isample, (omegam, sigma8) in enumerate(sobol_samples):
    print( f"{isample} / {sobol_samples.shape[0]}, {sobol_samples[isample, :]} ", flush=True )
    _pk.set_om_s8(
        omegam = omegam, 
        sigma8 = sigma8, 
    )
    ks, pk_lin = _pk.ks, _pk.Plin
    lpt_pv.update_power_spectrum( pk_lin, )
    f_z, fs8_z, f_0, fs8_0 = _pk.f_z, _pk.f_sigma8_z, _pk.f, _pk.f_sigma8
    
    try:
        s, (basis_p0, basis_p2, basis_p4), (basis_u1, basis_u3, basis_u5), xi_real = lpt_pv.make_multipoles_tables( f = f_z,  )
        s, (basis_uu0, basis_uu2, basis_uu4), = lpt_pv.make_multipoles_tables_u1u2( ells=[0, 2, 4], f = f_z, )
        container.fill(s, basis_p0, basis_p2, basis_p4, basis_u1, basis_u3, basis_u5, basis_uu0, basis_uu2, basis_uu4, xi_real, )
        container.param_input.append( [omegam, sigma8] )
        container.param_f_0.append( f_0 )
        container.param_fs8_0.append( fs8_0 )
        container.param_f_z.append( f_z )
        container.param_fs8_z.append( fs8_z )

    except Exception as e:
        print( f"Error for sample {isample}, {sobol_samples[isample, :]}: {e} " )

#kv, Xi0_0, Xi0_2, Xi0_4, Xi1_1, Xi1_3, pktable_not_rsd = lpt_pv.make_Xi_n_table( f = f_lin, )
print( s.shape, basis_p0.shape, xi_real.shape, basis_uu0.shape, flush=True )


## ---------------------------------------------------------------------------
PathSaved = path_current + "/.././data/many_lpt_pks/"
fnSaved = f"lpt_pv_tables_N{Nsamples}_{Itask}-{Ntask}.npz"
if is_debug:
    fnSaved = "debug__" + fnSaved

s, p0, p2, p4, u1, u3, u5, uu0, uu2, uu4, xi_real = container.down()
np.savez( PathSaved + fnSaved, 
        redshift = _pk.z, 
        s=s, p0=p0, p2=p2, p4=p4, u1=u1, u3=u3, u5=u5, uu0=uu0, uu2=uu2, uu4=uu4, xi_real=xi_real, 
        param_input = np.array(container.param_input), 
        param_range = np.array([om_ul, s8_ul]),
        param_f_z   = np.array(container.param_f_z), 
        param_fs8_z = np.array(container.param_fs8_z), 
        param_f_0   = np.array(container.param_f_0), 
        param_fs8_0 = np.array(container.param_fs8_0),
)


## ---------------------------------------------------------------------------