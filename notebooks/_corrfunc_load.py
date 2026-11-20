import os, sys
import numpy as np
from scipy.special import legendre

PathCurrent = os.path.dirname(os.path.abspath(__file__))



class ToMultipole:
    def __init__(self, Nmu, mumin=-1, mumax=1):
        dmu = (mumax - mumin) /Nmu
        mus = np.linspace(mumin, mumax, Nmu+1)[:-1] + 0.5*dmu
        fac_range = 2. / (mumax - mumin)
        self.to_xi_ell = lambda xi_2d, ell : \
                    (xi_2d*legendre(ell)(mus)).sum(-1) *dmu *(2*ell+1) *0.5 * fac_range
        self.mus = mus

    def __call__(self, xi_2d, ell=2):
        if isinstance(ell, int):
            return self.to_xi_ell(xi_2d, ell=ell)
        elif np.iterable(ell):
            return np.array( [ self.to_xi_ell(xi_2d, ell=l) for l in ell ] )
        else:
            return None
    
    def get_mus(Nmu, mumin=-1, mumax=1) : 
        return np.linspace(mumin, mumax, Nmu+1)[:-1] + 0.5*(mumax - mumin) /Nmu



class _Header:
    #path0 = "/Users/zhoushuren/_Projects/_26_PeculiarVelocity/data/"
    path0 = PathCurrent + "/.././data/corrfunc_measures/"
    zranges = [
        [0.02, 0.08], 
        [0.08, 0.14], 
        [0.14, 0.20], 
        [0.02, 0.20],
    ]
    f_sky = 6813 *(np.pi/180)**2 / (4*np.pi)
    ## 4 z-bins: \sum_i w_i; \sum_i w_i^2; (\sum_i w_i)^2 / (\sum_i w_i^2)
    weight_sum = np.array([
            [8848075.141002268, 471208413.085576, 166143.96417112433],
            [38522057.93331797, 8448414941.931811, 175648.20828729164],
            [83393856.60363619, 108772222683.092, 63936.684823384385],
            [130763989.67795642, 117691846038.10938, 145288.06856304943]
        ])
    n_eff = weight_sum[:, 2] /(4*np.pi)
    
    def __init__(self, ):
        #self._bins_r = None
        #self._r = None
        self._cut  = slice(None)
        self._cute = slice(None)
    
    def apply_cut(self, rmin=0, rmax=np.inf, ):
        if rmin is None : return self
        self._cut  = (self._r > rmin) & (self._r < rmax)
        self._cute = slice( (self._r<rmin).sum() , (self._r<rmax).sum()+1 ) 
        return self
    
    @property
    def r_edges(self, ):
        return self._bins_r[self._cute]
        
    @property
    def r(self, ):
        return self._r[self._cut]
    


class ReadResult_gv(_Header):
    def __init__(self, 
            NJK = 20**2, 
            zbin = None, 
            subtract_shuffle = True, 
            ):
        super().__init__()
        path0, zranges = self.path0, self.zranges
        if isinstance(zbin, int):
            zranges = zranges[zbin:zbin+1]
        self._zbin = zbin
        self._subtract_shuffle = subtract_shuffle

        if NJK < 0:
            self._is_JK = False
            substr = "sub"
            NJK = - NJK
        else:
            self._is_JK = True
            substr = "JK"
        
        outs_gu, subs_gu = [ ], [ ]
        outs_gg_ells, subs_gg_ells = [ ], [ ]
        outs_gu_ells, subs_gu_ells = [ ], [ ]
        outs_uu_ells, subs_uu_ells = [ ], [ ]
        ells = [ 0, 1, 2, 3, ]
        self._loads = [ ]

        for zrange in zranges:
            ## load `gg` and `gv` results
            zstr = f"{zrange[0]:.02f}-{zrange[1]:.02f}_N{substr}{NJK}"
            loads_gg = np.load( path0 + f"MGS_gg/MGS-auto-corrfunc-Dsmu_zrange-{zstr}.npy", allow_pickle=True )[()]
            zstr = f"{zrange[0]:.02f}-{zrange[1]:.02f}_N{substr}{NJK}" #+ "-Nmu24"                        ##################
            loads_gv = np.load( path0 + f"MGS_pv/MGS-PV-corrfunc-Dsmu_zrange-{zstr}.npy", allow_pickle=True )[()]
            if subtract_shuffle:
                zstr = f"{zrange[0]:.02f}-{zrange[1]:.02f}"
                loads_shuffle = np.load( path0 + f"MGS_pv/MGS-PV-corrfunc-Dsmu_zrange-{zstr}__ShuffleRaDec.npy", 
                                        allow_pickle=True )[()]
            
            ## `gg` corrfunc
            Nr  = len(loads_gg["config"]["binfile"]) - 1
            Nmu = loads_gg["config"]["nmu_bins"]
            to_xi_ell = ToMultipole(Nmu, 0, 1, )

            gg2d  = loads_gg['gg-2d'].reshape(Nr, Nmu)
            gg2ds = loads_gg['gg-2d-JKsamples'].reshape(-1, Nr, Nmu)
            outs_gg_ells.append( to_xi_ell(gg2d , ell=ells) )
            subs_gg_ells.append( to_xi_ell(gg2ds, ell=ells) )

            ## `gv` corrfunc
            Nmu_u = loads_gv["config"]["nmubins"]
            to_xi_ell = ToMultipole( Nmu_u, -1, 1, )
            gu2d  = loads_gv["full_data"]["gu"]#.reshape(Nr, Nmu)
            gu2ds = loads_gv["gu" ]#.reshape(-1, Nr, Nmu)
            if subtract_shuffle:
                xi_shuffle = loads_shuffle["gu"].mean(0)
                gu2d  -= xi_shuffle
                gu2ds -= xi_shuffle[None, ...]
            outs_gu_ells.append( to_xi_ell(gu2d , ell=ells) )
            subs_gu_ells.append( to_xi_ell(gu2ds, ell=ells) )
            outs_gu.append( gu2d  )
            subs_gu.append( gu2ds )

            uu2d  = loads_gv["full_data"]["uu"]#.reshape(Nr, Nmu)
            uu2ds = loads_gv["uu"]#.reshape(-1, Nr, Nmu)
            if subtract_shuffle:
                xi_shuffle = loads_shuffle["uu"].mean(0)
                uu2d  -= xi_shuffle
                uu2ds -= xi_shuffle[None, ...]
            outs_uu_ells.append( to_xi_ell(uu2d , ell=ells) )
            subs_uu_ells.append( to_xi_ell(uu2ds, ell=ells) )

            self._loads.append({
                "gg" : loads_gg, "gu" : loads_gv, 
            })
            

        outs_gg_ells, subs_gg_ells, outs_gu_ells, subs_gu_ells, outs_uu_ells, subs_uu_ells \
            = [ np.array(i) for i in 
            [ outs_gg_ells, subs_gg_ells, outs_gu_ells, subs_gu_ells, outs_uu_ells, subs_uu_ells, ] 
            ]
        
        bins_r = loads_gg["config"]["binfile"]
        rs = 0.5 * (bins_r[1:] + bins_r[:-1])
        
        self.nsubs = subs_gu_ells.shape[2]
        self._config = loads_gg["config"]
        self._bins_r = bins_r
        self._r  = rs
        self._xi =  { f"gg-l{ell}": outs_gg_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"gu-l{ell}": outs_gu_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"uu-l{ell}": outs_uu_ells[:, l] for l, ell in enumerate(ells) } 
        self._subs = { f"gg-l{ell}": subs_gg_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"gu-l{ell}": subs_gu_ells[:, l]  for l, ell in enumerate(ells) } | \
                    { f"uu-l{ell}": subs_uu_ells[:, l]  for l, ell in enumerate(ells) } 
        self._stds = { k: np.std(v, axis=1) * ( np.sqrt(self.nsubs) if self._is_JK else 1/np.sqrt(self.nsubs) )
                       for k, v in self._subs.items() }
    
    def _check_zbin(self, zbin):
        if self._zbin is not None and zbin is not None:
            raise ValueError("double setting of `zbin`")
        elif self._zbin is not None:
            return 0
        elif zbin is not None:
            return zbin
        else:
            raise ValueError("`zbin` should be `int`")
        
    def xi(self, key="gg-l0", zbin=None, ):
        zbin = self._check_zbin(zbin)
        return self._xi[key][..., self._cut][zbin]
    
    def subs(self, key="gg-l0", zbin=None ):
        zbin = self._check_zbin(zbin)
        return self._subs[key][..., self._cut][zbin]
    
    def std(self, key="gg-l0", zbin=None ):
        zbin = self._check_zbin(zbin)
        return self._stds[key][..., self._cut][zbin]
    
    def cov(self, 
        keys : int = "gg", 
        zbin : int = None, 
        ):
        if isinstance(keys, str) : keys=[keys]
        subs = np.hstack([self.subs(ik, zbin) for ik in keys])
        return np.cov(subs.T, ddof=0) * ( self.nsubs if self._is_JK else 1/self.nsubs )
    
    


class ReadResult_gv_CoarseRbins(ReadResult_gv):
    def __init__(self, 
            NJK = 20**2, 
            zbin = None, 
            nr_per_bin = 2, 
            ):
        super().__init__()
        path0, zranges = self.path0, self.zranges
        if isinstance(zbin, int):
            zranges = zranges[zbin:zbin+1]
        self._zbin = zbin
        
        outs_gu, subs_gu = [ ], [ ]
        outs_gg_ells, subs_gg_ells = [ ], [ ]
        outs_gu_ells, subs_gu_ells = [ ], [ ]
        outs_uu_ells, subs_uu_ells = [ ], [ ]
        ells = [ 0, 1, 2, 3, ]

        for zrange in zranges:
            ## load `gg` and `gv` results
            zstr = f"{zrange[0]:.02f}-{zrange[1]:.02f}_NJK{NJK}"
            loads_gg = np.load( path0 + f"MGS_gg/MGS-auto-corrfunc-Dsmu_zrange-{zstr}.npy", allow_pickle=True )[()]
            zstr = f"{zrange[0]:.02f}-{zrange[1]:.02f}_NJK{NJK}"
            loads_gv = np.load( path0 + f"MGS_pv/MGS-PV-corrfunc-Dsmu_zrange-{zstr}.npy", allow_pickle=True )[()]

            ## average over the r-bin for the galaxy-velocity
            ## not for galaxy-auto-correlation, given that I do not save the mean value of the fields
            Nr  = len(loads_gg["config"]["binfile"]) - 1
            Nmu   = loads_gg["config"]["nmu_bins"]
            Nmu_u = loads_gv["config"]["nmubins"]
            indexR = np.arange(0, Nr, nr_per_bin)
            mreduce0 = lambda arr : np.add.reduceat( arr, indices=indexR, axis=0 )
            mreduce1 = lambda arr : np.add.reduceat( arr, indices=indexR, axis=1 )

            ## 
            weisum_g, weisum_r = 132163609.46254465, 815965570.5536708
            wdd, wdr, wrr = weisum_g*weisum_g, weisum_g*weisum_r, weisum_r*weisum_r
            DDwa, DRwa, RRwa = [
                mreduce0( ( loads_gg[ikey]["weightavg"] * loads_gg[ikey]["npairs"] ).reshape(Nr, Nmu) )
                for ikey in [ 'gg-DD', 'gg-DR', 'gg-RR' ] ]
            gg2d = (DDwa /wdd - 2*DRwa /wdr + RRwa /wrr) / (RRwa /wrr)
            DDwa, DRwa, RRwa = [
                mreduce1( ( loads_gg[ikey]["weightavg"] * loads_gg[ikey]["npairs"] ).reshape(-1, Nr, Nmu) )
                for ikey in [ 'gg-DD-JKsamples', 'gg-DR-JKsamples', 'gg-RR-JKsamples' ] ]
            gg2ds = (DDwa /wdd - 2*DRwa /wdr + RRwa /wrr) / (RRwa /wrr)

            ## 
            DV1wa, DV2wa, RV1wa, RV2wa, VV1wa, VV2wa = [
                mreduce0( loads_gv["full_data"][ikey]["weightavg"].reshape(Nr, Nmu_u) )
                for ikey in ["DV1", "DV2", "RV1", "RV2", "VV1", "VV2"]
            ]
            gu2d = DV1wa / DV2wa - RV1wa / RV2wa
            uu2d = VV1wa / VV2wa

            ## 
            DV1wa, DV2wa, RV1wa, RV2wa, VV1wa, VV2wa = [
                mreduce1( loads_gv[ikey]["weightavg"].reshape(-1, Nr, Nmu_u) )
                for ikey in ["DV1", "DV2", "RV1", "RV2", "VV1", "VV2"]
            ]
            gu2ds = DV1wa / DV2wa - RV1wa / RV2wa
            uu2ds = VV1wa / VV2wa

            ## `gg` corrfunc
            to_xi_ell = ToMultipole(Nmu, 0, 1, )
            outs_gg_ells.append( to_xi_ell(gg2d , ell=ells) )
            subs_gg_ells.append( to_xi_ell(gg2ds, ell=ells) )

            ## `gv` corrfunc
            to_xi_ell = ToMultipole( Nmu_u, -1, 1, )
            outs_gu_ells.append( to_xi_ell(gu2d , ell=ells) )
            subs_gu_ells.append( to_xi_ell(gu2ds, ell=ells) )
            outs_uu_ells.append( to_xi_ell(uu2d , ell=ells) )
            subs_uu_ells.append( to_xi_ell(uu2ds, ell=ells) )

            self._loads.append({
                "gg" : loads_gg, "gu" : loads_gv, 
            })
            

        outs_gg_ells, subs_gg_ells, outs_gu_ells, subs_gu_ells, outs_uu_ells, subs_uu_ells \
            = [ np.array(i) for i in 
            [ outs_gg_ells, subs_gg_ells, outs_gu_ells, subs_gu_ells, outs_uu_ells, subs_uu_ells, ] 
        ]
        bins_r = loads_gg["config"]["binfile"]
        rs = 0.5 * (bins_r[1:] + bins_r[:-1])
        rs = mreduce0(rs) / mreduce0(np.ones_like(rs))
        
        self.nsubs = subs_gu_ells.shape[2]
        self._config = loads_gg["config"]
        self._bins_r = None
        self._r  = rs
        self._xi =  { f"gg-l{ell}": outs_gg_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"gu-l{ell}": outs_gu_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"uu-l{ell}": outs_uu_ells[:, l] for l, ell in enumerate(ells) } 
        self._subs = { f"gg-l{ell}": subs_gg_ells[:, l] for l, ell in enumerate(ells) } | \
                    { f"gu-l{ell}": subs_gu_ells[:, l]  for l, ell in enumerate(ells) } | \
                    { f"uu-l{ell}": subs_uu_ells[:, l]  for l, ell in enumerate(ells) } 
        self._stds = { k: np.std(v, axis=1) * np.sqrt(self.nsubs) 
                       for k, v in self._subs.items() }
        





class ReadResult_shear(_Header):
    def __init__(self, 
                 TypeResample : bool = True, 
                 TypeDivide : int = 0, 
                 OptNsubs : int = 4,  
                 OptNrbins : int = 1
        ):
        super().__init__()

        path0 = self.path0 
        if TypeResample : labelJK = "JK"
        else            : labelJK = "sub"
        labelDivide = "__" + [
            "keepAllSources", 
            "keepAllLenses", 
            "dropBoth", 
        ][TypeDivide]
        Nsubs = [3, 5, 7, 10, 15, 20][OptNsubs]
        MoreRbins = [ "", "Nrbins30_" ][OptNrbins]

        loads_gl = np.load( path0 + f"MGS-HSCY3/MGS-HSCY3_galaxylensing_{MoreRbins}N{labelJK}{Nsubs}{labelDivide}.npy", 
                        allow_pickle=True )[()]
        gl_r = loads_gl["r"]
        bins_r = np.logspace( np.log10(0.05), np.log10(80), len(gl_r)+1 )
        outs_gl = loads_gl["xi"]
        subs_gl = loads_gl["subs_xi"]
        nsubs = subs_gl[0].shape[0]
        stds_gl = np.std(subs_gl, axis=1) * np.sqrt(nsubs)
        covs_gl = np.array([ np.cov(i.T) for i in subs_gl ]) * nsubs

        comb_gl = [ ]
        comb_subs = [ ]
        '''
        covs_inv = np.linalg.inv(covs_gl)
        for i in range(4):
            comb_gl  .append( outs_gl[i] @ covs_inv[i]  ) 
            comb_subs.append( subs_gl[i] @ covs_inv[i]  )
        weisum_inv = np.linalg.inv( np.sum(covs_inv, axis=0) )
        comb_gl   = np.sum(comb_gl  , axis=0) @ weisum_inv
        comb_subs = np.sum(comb_subs, axis=0) @ weisum_inv
        comb_cov  = np.cov( comb_subs.T ) * nsubs
        comb_std  = np.sqrt( np.diag(comb_cov) )
        '''
        for i in range(4):
            comb_gl  .append( outs_gl[i] / covs_gl[i].diagonal()  ) 
            comb_subs.append( subs_gl[i] / covs_gl[i].diagonal()  )
        weisum_inv = 1 / np.sum([ 1/icov.diagonal() for icov in covs_gl ], axis=0 )
        comb_gl   = np.sum(comb_gl  , axis=0) *weisum_inv
        comb_subs = np.sum(comb_subs, axis=0) *weisum_inv
        comb_cov  = np.cov( comb_subs.T ) * nsubs
        comb_std  = np.sqrt( np.diag(comb_cov) )

        self.nsubs = nsubs
        self._bins_r = bins_r
        self._r = gl_r
        self._xi = [ outs_gl, comb_gl ]
        self._subs = [ subs_gl, comb_subs ]
        self._covs = [ covs_gl, comb_cov ]
        self._stds = [ stds_gl, comb_std ]
        self.phot_z   = loads_gl["photoz"][0]
        self.phot_pdf = loads_gl["photoz"][1:]
        self.labels   = loads_gl["labels"]
    
    def xi(self, comb=True, ):
        return self._xi[comb][..., self._cut]
    
    def subs(self, comb=True, ):
        return self._subs[comb][..., self._cut]
    
    def std(self, comb=True, ):
        return self._stds[comb][..., self._cut]
    
    def cov(self, comb=True, ):
        return self._covs[comb][..., self._cut][..., self._cut, :]



class Y_Transformation:
    '''
        arXiv:2004.07504 
        Localizing Transformations of the Galaxy-Galaxy Lensing Observable
    '''
    def __init__(self, 
            bins : np.ndarray, 
            Rmax : float = 100, 
            ):
        Nint = (bins < Rmax).sum() - 1
        dlnR = np.diff( np.log(bins) )
        if np.abs( dlnR[0] - dlnR ).sum() > 1e-10:
            raise ValueError("non-uniform binning is not supported")
        dlnR = dlnR[0]   ## uniform in log-coordinate

        localTrans = np.zeros((Nint, Nint))
        localTrans[:, Nint-1] = 1
        localTrans[ np.diag_indices(Nint) ] += -1
        for i in range(Nint-1):
            localTrans[i, i]  += dlnR
            localTrans[i, -1] += dlnR
            localTrans[i, i+1:-1] += 2 * dlnR
        r_Y = 0.5*( bins[:Nint] + bins[1:Nint+1] )
        
        self.Nint = Nint
        self.r_Y = r_Y
        self.T = localTrans
    
    def to_Y(self, xi):
        Y = xi[..., :self.Nint] @ self.T.T
        return Y
    
    def to_CYY(self, cov_xi):
        C_YY = self.T @ cov_xi[..., :self.Nint, :self.Nint] @ self.T.T
        return C_YY




class ReadResult_Yobs(ReadResult_shear):
    def __init__(self, 
            Rmax : int , 
            *args, 
        ):
        super().__init__(*args)
        self.Rmax = Rmax
        self.Ytrans = Y_Transformation( bins=self.r_edges, Rmax=Rmax )
        nr = len(self.Ytrans.r_Y)
        self._bins_r = self._bins_r[:nr+1]
        self._r = self._r[:nr]
    
    def xi(self, comb=True, ):
        xi = self._xi[comb]
        return self.Ytrans.to_Y(xi)[..., self._cut]
    
    def subs(self, comb=True, ):
        subs = self._subs[comb]
        return self.Ytrans.to_Y(subs)[..., self._cut]
    
    def std(self, comb=True, ):
        std = self._stds[comb]
        covs = (std**2)[..., None] * np.eye(std.shape[-1])
        return np.sqrt( 
            self.Ytrans.to_CYY( covs ).diagonal(axis1=-2, axis2=-1)
        )[..., self._cut]
    
    def cov(self, comb=True, ):
        cov = self._covs[comb]
        return self.Ytrans.to_CYY(cov)\
                    [..., self._cut][..., self._cut, :]

