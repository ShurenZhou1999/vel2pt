import sys
import numpy as np
from classy import Class


class CosmoModel:
    ks = np.logspace(-3.8, 0.5, 200)
    gamma_index = 0.55

    def __init__(self, params, z, ):
        self.params = self.__class__.params_Planck18()
        self.params.update(params)

        params_classy = {
            'output': "mPk dTk vTk", 
            'P_k_max_1/Mpc': 500, 
            "z_max_pk": 1.0,
            "h": self.params["H0"] / 100.0,
            "Omega_b" : self.params["Omegab"] ,
            "Omega_cdm" : self.params["Omegac"] ,
            "Omega_Lambda" : 0.0, 
            "sigma8" : self.params["sigma8"],
            "n_s"    : self.params["ns"],
            'w0_fld' : self.params["w"],
            'wa_fld' : self.params["wa"],
            'N_ur'   : 2.0328 ,
            "N_ncdm" : 1,
            "m_ncdm" : f"{self.params['mnu']:0.2f}",
            'z_pk' : '0, 1',
            'T_cmb': 2.7255,
            'gauge': 'synchronous',
        }
        cosmo = Class()
        cosmo.set(params_classy)
        cosmo.compute()
        self._cosmo_classy = cosmo
        
        self.h0 = self.params["H0"] / 100.0
        self.z  = np.array([z])
        Om = self.params["Omegac"] + self.params["Omegab"] + self.Omega_nu
        H_z = 100 * np.sqrt( Om * (1+z)**3 + 1 - Om )    ## [km/s/Mpc]
        self.aH = H_z / (1+z)    ## [km/s/(Mpc/h)]
    
    def set_classy_cosmo(self, **kwargs):
        '''
        set the cosmological parameters for classy object.
        '''
        self._cosmo_classy.set(kwargs)
        self._cosmo_classy.compute()
        if "H0" in kwargs.keys():
            self.h0 = kwargs["H0"] / 100.0
    
    def set_om_s8(self, omegam:float , sigma8:float, ):
        self.params["Omegac"] = omegam - self.params["Omegab"] - self.Omega_nu
        self.params["sigma8"] = sigma8
        param_update = {
            "Omega_cdm": self.params["Omegac"],
            "sigma8"   : self.params["sigma8"],
        }
        self._cosmo_classy.set(param_update)
        self._cosmo_classy.compute()
    
    @property
    def Omega_nu(self, ):
        return self.params["mnu"]/93.14/(self.params["H0"]/100)**2
    
    @property
    def Plin(self, ):
        return self._cosmo_classy.get_pk_array(
                self.ks*self.h0, self.z, 
                len(self.ks), 1, False, 
                ) *self.h0**3
    
    #@property
    #def Pnl(self, ):
    #    return  self.emu.get_pknl(z=self.z, k=self.ks, Pcb=False)[0]
    
    @property
    def f_z(self, ):
        return self._cosmo_classy.scale_independent_growth_factor_f(self.z[0])
    
    @property
    def f_sigma8_z(self, ):
        return self._cosmo_classy.scale_independent_f_sigma8(self.z[0])
    
    @property
    def f(self, ):
        return self._cosmo_classy.scale_independent_growth_factor_f(0)
    
    @property
    def f_sigma8(self, ):
        return self._cosmo_classy.scale_independent_f_sigma8(0)

    
    @staticmethod
    def params_Planck18( ):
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

    @staticmethod
    def params_WMAP_9Y( ):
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