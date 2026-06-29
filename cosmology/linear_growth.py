import numpy as np
from concurrent.futures import ThreadPoolExecutor


def _Omega_m_z(z, om):
    return om * (1+z)**3 / ( om * (1+z)**3 + 1-om )


def _fz_lin(z, om, gamma):
    r'''
    linear growth rate $f(z)$ at z
    '''
    return _Omega_m_z(z, om)**gamma


def _linear_growth_Dz(z, om_list, gamma):
    r'''
    linear growth factor $D(z)$ at z, normalized to 1 at z=0
    '''
    z_int = np.linspace(0, z, max(5, int(50*z)) )   ## a few z-bins is sufficient for the integral at low z
    lna_int = - np.log(1+z_int)
    outs = [ ]
    for om in om_list:
        fz_int = _fz_lin(z_int, om, gamma)
        outs.append(
            np.trapezoid( fz_int, lna_int )
        )
    return np.exp(outs)


def _fsigma8_z(z, om_list, s8_list, gamma, max_workers=4):
    r'''
    calculate $f\sigma_8(z)$ at z, given a list of $\Omega_m$ and $\$sigma_8$ at z=0
    '''
    om_arr = np.atleast_1d(om_list)
    s8_arr = np.atleast_1d(s8_list)
    
    ntot = len(om_arr)
    nsize = max(1, int(np.ceil(ntot / (max_workers * 4)))) # chunk size
    nrun = int(np.ceil(ntot / nsize))
    
    out = np.zeros(ntot)
    
    def process_chunk(i):
        i0, i1 = i * nsize, min((i + 1) * nsize, ntot)
        om_chunk, s8_chunk = om_arr[i0:i1], s8_arr[i0:i1]
        chunk_res = _fz_lin(z, om_chunk, gamma) * _linear_growth_Dz(z, om_chunk, gamma) * s8_chunk
        return i0, i1, chunk_res

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_chunk, i) for i in range(nrun)]
        for future in futures:
            i0, i1, chunk_res = future.result()
            out[i0:i1] = chunk_res
            
    if np.isscalar(om_list) and np.isscalar(s8_list):
        return out[0]
    return out

