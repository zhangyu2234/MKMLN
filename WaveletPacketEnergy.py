
import numpy as np
import pywt
import pywt.data


def WaveletPacketEnergy(inputsignal,level):
    wp = pywt.WaveletPacket(data=inputsignal, wavelet='db1',mode='symmetric',maxlevel=level)
    energy = [] 
    for i in [node.path for node in wp.get_level(level, 'freq')]:
        re=(wp[i].data) 
        energy.append(pow(np.linalg.norm(re,ord=None),2))
    return energy


    