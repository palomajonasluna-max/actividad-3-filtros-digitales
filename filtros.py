"""AF3: comparación reproducible de filtros FIR e IIR."""
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

# Señal de entrada: tres tonos y ruido blanco reproducible.
fs = 1000
t = np.arange(5*fs)/fs
rng = np.random.default_rng(42)
x = sum(np.sin(2*np.pi*f*t) for f in (5,50,120)) + rng.normal(0,.35,t.size)
out = Path(__file__).resolve().parent

def spectrum(y):
    # Se excluye el primer segundo para evitar transitorios.
    y = y[fs:]
    return np.fft.rfftfreq(len(y),1/fs), 2*np.abs(np.fft.rfft(y))/len(y)

# Diseño, aplicación causal y evaluación de seis filtros.
configs = [('Pasa bajos',20,'lowpass'),('Pasa altos',80,'highpass'),('Pasa bandas',[30,70],'bandpass')]
results = []
for name,cut,kind in configs:
    b = signal.firwin(201,cut,fs=fs,pass_zero=kind,window='hamming')
    sos = signal.butter(4,cut,btype=kind,fs=fs,output='sos')
    yf = signal.lfilter(b,[1],x)
    yi = signal.sosfilt(sos,x)
    w,h = signal.freqz(b,fs=fs,worN=4096)
    wi,hi = signal.sosfreqz(sos,fs=fs,worN=4096)
    fig,ax = plt.subplots(3,1,figsize=(9,7),layout='constrained')
    for y,label in [(x,'Entrada'),(yf,'FIR'),(yi,'IIR')]:
        ax[0].plot(t[1000:1400],y[1000:1400],label=label,alpha=.8)
        f,a=spectrum(y); ax[1].plot(f,a,label=label)
    ax[0].set(xlabel='Tiempo (s)',ylabel='Amplitud'); ax[1].set(xlim=(0,160),xlabel='Frecuencia (Hz)',ylabel='Amplitud FFT')
    for freq,gain,label in [(w,h,'FIR'),(wi,hi,'IIR')]:
        ax[2].plot(freq,20*np.log10(np.maximum(abs(gain),1e-8)),label=label)
    ax[2].set(xlim=(0,200),ylim=(-100,5),xlabel='Frecuencia (Hz)',ylabel='Ganancia (dB)')
    for a in ax: a.grid(alpha=.25); a.legend(loc='upper right')
    fig.suptitle(name); fig.savefig(out/(kind+'.png'),dpi=160); plt.close(fig)
    for y,label in [(yf,'FIR'),(yi,'IIR')]:
        f,a=spectrum(y); results.append((name,label,*[float(a[np.argmin(abs(f-k))]) for k in (5,50,120)]))
if __name__=='__main__':
    for r in results: print(r)
