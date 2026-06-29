import sys
import numpy as np
sys.path.append('/Users/zhoushuren/mysrc/csstemu/')
from CEmulator.Emulator import Pkmm_CEmulator


class CosmoModel:
    ks = np.logspace(-3.8, 0.5, 200)
    gamma_index = 0.55

    def __init__(self, params, z, ):
        self.params = self.params_Planck18
        self.params.update(params)

        self.emu = Pkmm_CEmulator(verbose=False, )
        self.emu.set_cosmos(**self.params )
        
        del(self.params["sigma8"])    ## not using the `sigma8` as Pk-emulator input (not optimized)
        for key in [ "Omegac", "As"]:
            del(self.params[key])
        self.z  = z
        self.aH = 100 * self.emu.Cosmo.get_Ez(z) /(1+z)    ## [km/s/(Mpc/h)]
    
    def set_cosmo(self, **kwargs):
        '''
        accept all parameters, but in form of `Omegac`, `Omegab`
        '''
        self.params.update(kwargs)
        self.emu.set_cosmos(**self.params )
    
    def set_om_As(self, omegam:float , As:float, ):
        self.params["Omegac"] = omegam - self.params["Omegab"]
        self.params["As"] = As
        self.emu.set_cosmos(**self.params )
        for key in [ "Omegac", "As"]:
            del(self.params[key])
    
    @property
    def Omega_nu(self, ):
        return self.params["mnu"]/93.14/(self.params["H0"]/100)**2
    
    @property
    def Plin(self, ):
        return self.emu.get_pklin(z=self.z, k=self.ks, Pcb=False)[0]
    
    @property
    def Pnl(self, ):
        return  self.emu.get_pknl(z=self.z, k=self.ks, Pcb=False)[0]
    
    @property
    def f_lin(self, ):
        return self.emu.Cosmo.get_Omegam(self.z)**self.gamma_index
    
    @property
    def params_Planck18(self, ):
        return {
            "Omegab" : 0.049, 
            "Omegac": 0.26, 
            "H0": 67.66, 
            "As": None, 
            "sigma8": 0.81, 
            "ns": 0.9665, 
            "w": -1.0, 
            "wa": 0.0, 
            "mnu": 0.06, 
        }
    @property
    def params_WMAP_9Y(self, ):
        return {
            "Omegab" : 0.0445, 
            "Omegac": 0.2235, 
            "H0": 71, 
            "As": None, 
            "sigma8": 0.83, 
            "ns": 0.968, 
            "w": -1.0, 
            "wa": 0.0, 
            "mnu": 0.06, 
        }