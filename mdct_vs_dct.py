"""
MDCT vs DCT Demonstration
=========================
Demostració de per què la MDCT és important per a àudio però no tant per a JPEG.

La clau està en el "spectral leakage" (fugues espectrals) que apareixen quan
tallem un senyal abruptament. La MDCT utilitza finestres solapades que
eliminen aquestes discontinuïtats entre trames.

Per a ÀUDIO:
- Les freqüències espúries cauen per sota del llindar d'audició
- Model psicoacústic: no cal donar bits a freqüències que no sentim
- La MDCT suavitza les transicions entre trames

Per a JPEG:
- Cada bloc 8x8 és independent
- No hi ha un "llindar de visió per freqüència" tan definit
- La matriu Q de quantificació ja gestiona això de forma diferent
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
from scipy.io import wavfile
import os

# Crear directori per guardar figures
os.makedirs('figures', exist_ok=True)

def mdct(x, N):
    """
    Modified Discrete Cosine Transform
    N = mida del bloc (la finestra serà 2N)
    """
    n = np.arange(2 * N)
    k = np.arange(N)
    
    # Finestra sinusoidal (la més comuna per MDCT)
    window = np.sin(np.pi * (n + 0.5) / (2 * N))
    
    # Aplicar finestra
    x_windowed = x * window
    
    # Calcular MDCT
    X = np.zeros(N)
    for ki in range(N):
        for ni in range(2 * N):
            X[ki] += x_windowed[ni] * np.cos(np.pi / N * (ni + 0.5 + N / 2) * (ki + 0.5))
    
    return X

def imdct(X, N):
    """
    Inverse Modified Discrete Cosine Transform
    """
    n = np.arange(2 * N)
    k = np.arange(N)
    
    # Finestra sinusoidal
    window = np.sin(np.pi * (n + 0.5) / (2 * N))
    
    # Calcular IMDCT
    x = np.zeros(2 * N)
    for ni in range(2 * N):
        for ki in range(N):
            x[ni] += X[ki] * np.cos(np.pi / N * (ni + 0.5 + N / 2) * (ki + 0.5))
    
    x *= 2 / N
    
    # Aplicar finestra
    x *= window
    
    return x

def overlap_add_mdct(signal, N):
    """
    Processa un senyal complet amb MDCT usant overlap-add
    """
    hop = N  # 50% overlap
    num_frames = (len(signal) - N) // hop
    
    reconstructed = np.zeros(len(signal))
    
    for i in range(num_frames):
        start = i * hop
        frame = signal[start:start + 2 * N]
        if len(frame) < 2 * N:
            frame = np.pad(frame, (0, 2 * N - len(frame)))
        
        # MDCT i IMDCT
        X = mdct(frame, N)
        x_rec = imdct(X, N)
        
        # Overlap-add
        reconstructed[start:start + 2 * N] += x_rec
    
    return reconstructed

def block_dct(signal, N):
    """
    Processa un senyal amb DCT per blocs (estil JPEG)
    """
    num_blocks = len(signal) // N
    reconstructed = np.zeros(len(signal))
    
    for i in range(num_blocks):
        start = i * N
        block = signal[start:start + N]
        
        # DCT i IDCT
        X = dct(block, type=2, norm='ortho')
        x_rec = idct(X, type=2, norm='ortho')
        
        reconstructed[start:start + N] = x_rec
    
    return reconstructed

def analyze_spectral_leakage(signal, N, title_prefix=""):
    """
    Analitza i compara el spectral leakage entre DCT i MDCT
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(f'{title_prefix} - Anàlisi de Spectral Leakage: DCT vs MDCT', fontsize=14, fontweight='bold')
    
    # Senyal original
    axes[0, 0].plot(signal[:min(512, len(signal))], 'b-', linewidth=0.8)
    axes[0, 0].set_title('Senyal Original')
    axes[0, 0].set_xlabel('Mostra')
    axes[0, 0].set_ylabel('Amplitud')
    axes[0, 0].grid(True, alpha=0.3)
    
    # DCT per blocs
    dct_reconstructed = block_dct(signal[:len(signal) // N * N], N)
    axes[0, 1].plot(dct_reconstructed[:min(512, len(dct_reconstructed))], 'r-', linewidth=0.8)
    axes[0, 1].set_title(f'Reconstrucció DCT (blocs de {N})')
    axes[0, 1].set_xlabel('Mostra')
    axes[0, 1].set_ylabel('Amplitud')
    axes[0, 1].grid(True, alpha=0.3)
    
    # MDCT amb overlap
    mdct_reconstructed = overlap_add_mdct(signal, N)
    axes[1, 0].plot(mdct_reconstructed[:min(512, len(mdct_reconstructed))], 'g-', linewidth=0.8)
    axes[1, 0].set_title(f'Reconstrucció MDCT (finestra 2×{N}, overlap 50%)')
    axes[1, 0].set_xlabel('Mostra')
    axes[1, 0].set_ylabel('Amplitud')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Error DCT
    error_dct = signal[:len(dct_reconstructed)] - dct_reconstructed
    axes[1, 1].plot(error_dct[:min(512, len(error_dct))], 'r-', linewidth=0.8, alpha=0.7)
    axes[1, 1].set_title(f'Error DCT (MSE: {np.mean(error_dct**2):.2e})')
    axes[1, 1].set_xlabel('Mostra')
    axes[1, 1].set_ylabel('Error')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Espectre del senyal original
    freq_original = np.abs(np.fft.rfft(signal[:512]))
    freq_axis = np.fft.rfftfreq(512)
    axes[2, 0].semilogy(freq_axis, freq_original + 1e-10, 'b-', linewidth=0.8, label='Original')
    axes[2, 0].set_title('Espectre del Senyal Original')
    axes[2, 0].set_xlabel('Freqüència normalitzada')
    axes[2, 0].set_ylabel('Magnitud (log)')
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()
    
    # Comparació d'espectres d'error
    freq_error_dct = np.abs(np.fft.rfft(error_dct[:512]))
    error_mdct = signal[:len(mdct_reconstructed)] - mdct_reconstructed
    freq_error_mdct = np.abs(np.fft.rfft(error_mdct[:512]))
    
    axes[2, 1].semilogy(freq_axis, freq_error_dct + 1e-10, 'r-', linewidth=0.8, alpha=0.7, label='Error DCT')
    axes[2, 1].semilogy(freq_axis, freq_error_mdct + 1e-10, 'g-', linewidth=0.8, alpha=0.7, label='Error MDCT')
    axes[2, 1].set_title('Espectre dels Errors (Spectral Leakage)')
    axes[2, 1].set_xlabel('Freqüència normalitzada')
    axes[2, 1].set_ylabel('Magnitud (log)')
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()
    
    plt.tight_layout()
    return fig, (dct_reconstructed, mdct_reconstructed, error_dct, error_mdct)

def demo_windowing_effect():
    """
    Demostra l'efecte de l'enfinestrament en el spectral leakage
    """
    N = 64
    t = np.arange(2 * N)
    
    # Senyal sinusoidal que NO encaixa exactament en la finestra
    # Això causa spectral leakage
    freq = 7.3  # Freqüència no entera causa més leakage
    signal = np.sin(2 * np.pi * freq * t / (2 * N))
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Efecte de l\'Enfinestrament en el Spectral Leakage', fontsize=14, fontweight='bold')
    
    # Finestres
    rectangular = np.ones(2 * N)
    hann = np.hanning(2 * N)
    mdct_window = np.sin(np.pi * (t + 0.5) / (2 * N))
    
    windows = [('Rectangular (DCT)', rectangular), 
               ('Hann', hann), 
               ('Sinusoidal (MDCT)', mdct_window)]
    
    for idx, (name, window) in enumerate(windows):
        # Senyal enfinestat
        windowed = signal * window
        
        # Temps
        axes[0, idx].plot(t, signal, 'b--', alpha=0.5, label='Original')
        axes[0, idx].plot(t, windowed, 'r-', linewidth=1.5, label='Enfinestrat')
        axes[0, idx].plot(t, window, 'g:', alpha=0.7, label='Finestra')
        axes[0, idx].set_title(f'Finestra {name}')
        axes[0, idx].set_xlabel('Mostra')
        axes[0, idx].set_ylabel('Amplitud')
        axes[0, idx].legend(fontsize=8)
        axes[0, idx].grid(True, alpha=0.3)
        
        # Espectre
        spectrum = np.abs(np.fft.rfft(windowed, n=512))
        freq_axis = np.fft.rfftfreq(512, 1/(2*N))
        
        axes[1, idx].semilogy(freq_axis[:100], spectrum[:100] + 1e-10, 'b-', linewidth=1)
        axes[1, idx].axvline(x=freq, color='r', linestyle='--', alpha=0.7, label=f'Freq real: {freq}')
        axes[1, idx].set_title(f'Espectre amb {name}')
        axes[1, idx].set_xlabel('Freqüència')
        axes[1, idx].set_ylabel('Magnitud (log)')
        axes[1, idx].legend(fontsize=8)
        axes[1, idx].grid(True, alpha=0.3)
        
        # Calcular energia fora de la freqüència principal
        main_bin = int(freq)
        leakage_energy = np.sum(spectrum**2) - np.sum(spectrum[main_bin-1:main_bin+2]**2)
        total_energy = np.sum(spectrum**2)
        leakage_ratio = leakage_energy / total_energy * 100
        axes[1, idx].text(0.5, 0.95, f'Leakage: {leakage_ratio:.1f}%', 
                         transform=axes[1, idx].transAxes, fontsize=10,
                         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat'))
    
    plt.tight_layout()
    return fig

def demo_block_boundary_artifacts():
    """
    Demostra els artefactes a les fronteres de bloc
    """
    N = 32
    num_blocks = 8
    total_samples = N * num_blocks
    
    # Senyal suau que creua múltiples blocs
    t = np.arange(total_samples)
    signal = np.sin(2 * np.pi * 3.7 * t / total_samples) + 0.5 * np.sin(2 * np.pi * 11.2 * t / total_samples)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle('Artefactes a les Fronteres de Bloc: DCT vs MDCT', fontsize=14, fontweight='bold')
    
    # Senyal original amb línies de frontera de bloc
    axes[0].plot(t, signal, 'b-', linewidth=1.5, label='Senyal original')
    for i in range(1, num_blocks):
        axes[0].axvline(x=i*N, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_title('Senyal Original amb Fronteres de Bloc')
    axes[0].set_xlabel('Mostra')
    axes[0].set_ylabel('Amplitud')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # DCT per blocs - quantització agressiva
    dct_coeffs_all = []
    dct_reconstructed = np.zeros(total_samples)
    
    for i in range(num_blocks):
        start = i * N
        block = signal[start:start + N]
        coeffs = dct(block, type=2, norm='ortho')
        
        # Quantització: eliminem coeficients petits (simulant compressió)
        coeffs_quant = np.where(np.abs(coeffs) > 0.1, coeffs, 0)
        dct_coeffs_all.append(coeffs_quant)
        
        dct_reconstructed[start:start + N] = idct(coeffs_quant, type=2, norm='ortho')
    
    axes[1].plot(t, signal, 'b--', alpha=0.5, label='Original')
    axes[1].plot(t, dct_reconstructed, 'r-', linewidth=1.5, label='DCT reconstruït')
    for i in range(1, num_blocks):
        axes[1].axvline(x=i*N, color='gray', linestyle='--', alpha=0.5)
    
    # Marcar discontinuïtats
    for i in range(1, num_blocks):
        boundary = i * N
        if boundary < total_samples:
            jump = abs(dct_reconstructed[boundary] - dct_reconstructed[boundary-1])
            if jump > 0.05:
                axes[1].annotate(f'Salt: {jump:.3f}', 
                               xy=(boundary, dct_reconstructed[boundary]),
                               xytext=(boundary+5, dct_reconstructed[boundary]+0.3),
                               fontsize=8, color='red',
                               arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))
    
    dct_error = np.mean((signal - dct_reconstructed)**2)
    axes[1].set_title(f'DCT per Blocs (quantització) - MSE: {dct_error:.4f}')
    axes[1].set_xlabel('Mostra')
    axes[1].set_ylabel('Amplitud')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # MDCT amb overlap - quantització similar
    mdct_reconstructed = np.zeros(total_samples + N)  # Extra space for overlap
    hop = N
    num_frames = (total_samples - N) // hop + 1
    
    for i in range(num_frames):
        start = i * hop
        frame = signal[start:min(start + 2*N, total_samples)]
        if len(frame) < 2 * N:
            frame = np.pad(frame, (0, 2*N - len(frame)))
        
        coeffs = mdct(frame, N)
        # Quantització similar
        coeffs_quant = np.where(np.abs(coeffs) > 0.1, coeffs, 0)
        
        x_rec = imdct(coeffs_quant, N)
        mdct_reconstructed[start:start + 2*N] += x_rec
    
    mdct_reconstructed = mdct_reconstructed[:total_samples]
    
    axes[2].plot(t, signal, 'b--', alpha=0.5, label='Original')
    axes[2].plot(t, mdct_reconstructed, 'g-', linewidth=1.5, label='MDCT reconstruït')
    for i in range(1, num_blocks):
        axes[2].axvline(x=i*N, color='gray', linestyle='--', alpha=0.5)
    
    mdct_error = np.mean((signal - mdct_reconstructed)**2)
    axes[2].set_title(f'MDCT amb Overlap (quantització) - MSE: {mdct_error:.4f}')
    axes[2].set_xlabel('Mostra')
    axes[2].set_ylabel('Amplitud')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, dct_error, mdct_error

def demo_jpeg_context():
    """
    Demostra per què JPEG no necessita MDCT
    """
    # Crear una imatge sintètica simple
    size = 64
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    
    # Gradient suau
    image = (np.sin(2 * np.pi * x / 20) * np.cos(2 * np.pi * y / 15) + 1) / 2 * 255
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle('Per Què JPEG No Necessita MDCT', fontsize=14, fontweight='bold')
    
    # Imatge original
    axes[0, 0].imshow(image, cmap='gray', vmin=0, vmax=255)
    axes[0, 0].set_title('Imatge Original')
    axes[0, 0].axis('off')
    
    # DCT per blocs 8x8 (estil JPEG)
    block_size = 8
    dct_image = np.zeros_like(image)
    
    for i in range(0, size, block_size):
        for j in range(0, size, block_size):
            block = image[i:i+block_size, j:j+block_size]
            # DCT 2D
            dct_block = dct(dct(block.T, type=2, norm='ortho').T, type=2, norm='ortho')
            # Quantització simple
            dct_block = np.round(dct_block / 10) * 10
            # IDCT 2D
            idct_block = idct(idct(dct_block.T, type=2, norm='ortho').T, type=2, norm='ortho')
            dct_image[i:i+block_size, j:j+block_size] = idct_block
    
    axes[0, 1].imshow(dct_image, cmap='gray', vmin=0, vmax=255)
    axes[0, 1].set_title('DCT 8×8 (Estil JPEG)')
    axes[0, 1].axis('off')
    
    # Diferència
    diff = np.abs(image - dct_image)
    axes[0, 2].imshow(diff, cmap='hot')
    axes[0, 2].set_title(f'Diferència (MSE: {np.mean(diff**2):.2f})')
    axes[0, 2].axis('off')
    
    # Mostrar fronteres de bloc
    axes[1, 0].imshow(dct_image, cmap='gray', vmin=0, vmax=255)
    for i in range(block_size, size, block_size):
        axes[1, 0].axhline(y=i-0.5, color='red', linewidth=0.5, alpha=0.7)
        axes[1, 0].axvline(x=i-0.5, color='red', linewidth=0.5, alpha=0.7)
    axes[1, 0].set_title('Fronteres de Bloc Visibles')
    axes[1, 0].axis('off')
    
    # Perfil horitzontal
    row = size // 2
    axes[1, 1].plot(image[row, :], 'b-', label='Original', linewidth=1.5)
    axes[1, 1].plot(dct_image[row, :], 'r--', label='DCT', linewidth=1.5, alpha=0.8)
    for i in range(block_size, size, block_size):
        axes[1, 1].axvline(x=i, color='gray', linestyle=':', alpha=0.5)
    axes[1, 1].set_title(f'Perfil Horitzontal (fila {row})')
    axes[1, 1].set_xlabel('Píxel')
    axes[1, 1].set_ylabel('Intensitat')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Explicació textual
    explanation = """
    Per Què JPEG Usa DCT i No MDCT:
    
    1. JPEG processa blocs 8×8 independents
       - No hi ha concepte de "transició suau entre trames"
       - Cada bloc és una unitat independent
    
    2. No hi ha llindar de visió per freqüència
       - A diferència de l'oïda, la visió no té
         llindars de percepció tan definits per freqüència
       - La matriu Q de quantificació gestiona això
    
    3. Artefactes de bloc
       - Són acceptables visualment fins cert punt
       - Es poden mitigar amb post-processament
       - L'MDCT afegiria complexitat sense benefici clar
    
    4. Eficiència computacional
       - DCT 8×8 és molt eficient (separable)
       - MDCT requeriria overlap = més memòria i càlcul
    """
    axes[1, 2].text(0.1, 0.9, explanation, transform=axes[1, 2].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].axis('off')
    axes[1, 2].set_title('Conclusions')
    
    plt.tight_layout()
    return fig

def demo_psychoacoustic_masking():
    """
    Demostra com el spectral leakage afecta la percepció en àudio
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Psicoacústic i Spectral Leakage', fontsize=14, fontweight='bold')
    
    # Llindar d'audició simplificat (corba ATH - Absolute Threshold of Hearing)
    freq = np.linspace(20, 20000, 1000)
    # Aproximació de la corba ATH
    ath = 3.64 * (freq/1000)**(-0.8) - 6.5 * np.exp(-0.6 * ((freq/1000 - 3.3)**2)) + 1e-3 * (freq/1000)**4
    ath = np.clip(ath, -10, 80)
    
    axes[0, 0].semilogx(freq, ath, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Freqüència (Hz)')
    axes[0, 0].set_ylabel('Llindar (dB SPL)')
    axes[0, 0].set_title('Llindar Absolut d\'Audició (ATH)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim([20, 20000])
    axes[0, 0].fill_between(freq, -10, ath, alpha=0.3, color='blue', label='Zona inaudible')
    axes[0, 0].legend()
    
    # Exemple de masking
    freq_discrete = np.arange(0, 512)
    signal_spectrum = np.zeros(512)
    # To principal a 1kHz (bin ~23 assumint 44.1kHz i 512 mostres)
    signal_spectrum[23] = 60  # dB
    
    # Spectral leakage de DCT (exagerat per demostració)
    leakage_dct = np.zeros(512)
    for i in range(512):
        if i != 23:
            leakage_dct[i] = 20 / (1 + abs(i - 23))  # Leakage decreixent
    
    # Spectral leakage de MDCT (molt menor)
    leakage_mdct = leakage_dct * 0.1
    
    # Corba de masking (simplificada)
    masking = np.zeros(512)
    masking[23] = 60
    for i in range(512):
        if i != 23:
            # El masking decreix amb la distància
            distance = abs(i - 23)
            masking[i] = max(0, 60 - 15 * np.log2(distance + 1))
    
    axes[0, 1].bar(freq_discrete, signal_spectrum, width=1, alpha=0.7, label='Senyal')
    axes[0, 1].plot(freq_discrete, leakage_dct, 'r-', linewidth=2, label='Leakage DCT')
    axes[0, 1].plot(freq_discrete, leakage_mdct, 'g-', linewidth=2, label='Leakage MDCT')
    axes[0, 1].plot(freq_discrete, masking, 'k--', linewidth=1.5, alpha=0.7, label='Llindar de masking')
    axes[0, 1].set_xlabel('Bin de freqüència')
    axes[0, 1].set_ylabel('Nivell (dB)')
    axes[0, 1].set_title('Spectral Leakage vs Llindar de Masking')
    axes[0, 1].set_xlim([0, 100])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Bits necessaris
    # Amb DCT: necessitem bits per representar el leakage que supera el masking
    bits_dct = np.sum(leakage_dct > masking)
    bits_mdct = np.sum(leakage_mdct > masking)
    
    axes[1, 0].bar(['DCT', 'MDCT'], [bits_dct, bits_mdct], color=['red', 'green'], alpha=0.7)
    axes[1, 0].set_ylabel('Bins que superen el llindar')
    axes[1, 0].set_title('Components que Requereixen Bits')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    for i, v in enumerate([bits_dct, bits_mdct]):
        axes[1, 0].text(i, v + 1, str(int(v)), ha='center', fontsize=12, fontweight='bold')
    
    # Conclusió visual
    conclusion = """
    CONCLUSIÓ:

    Amb MDCT:
    ✓ El spectral leakage és MOLT menor
    ✓ Menys components superen el llindar de masking
    ✓ Es necessiten menys bits per codificar
    ✓ Millor eficiència de compressió

    Per això MP3, AAC, Vorbis, Opus...
    TOTS usen MDCT!

    En canvi, per JPEG:
    ✗ No hi ha llindar psicoacústic equivalent
    ✗ L'estalvi de bits no justifica la complexitat
    ✗ DCT és suficient i més simple
    """
    axes[1, 1].text(0.1, 0.9, conclusion, transform=axes[1, 1].transAxes,
                   fontsize=11, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Resum')
    
    plt.tight_layout()
    return fig

def generate_data_comparison():
    """
    Genera dades numèriques comparatives
    """
    results = {
        'test_case': [],
        'dct_mse': [],
        'mdct_mse': [],
        'dct_leakage_energy': [],
        'mdct_leakage_energy': [],
        'improvement_factor': []
    }
    
    N = 64
    test_signals = [
        ('Sinusoide pura', lambda t: np.sin(2 * np.pi * 5.3 * t / (2*N))),
        ('Sinusoide + harmònic', lambda t: np.sin(2 * np.pi * 5.3 * t / (2*N)) + 0.5 * np.sin(2 * np.pi * 10.7 * t / (2*N))),
        ('Chirp', lambda t: np.sin(2 * np.pi * t * t / (4*N*N) * 20)),
        ('Square-ish', lambda t: np.sign(np.sin(2 * np.pi * 3 * t / (2*N)))),
        ('Transient', lambda t: np.exp(-t/20) * np.sin(2 * np.pi * 8 * t / (2*N)) * (t < N)),
    ]
    
    t = np.arange(2 * N * 4)  # 4 frames
    
    for name, signal_func in test_signals:
        signal = signal_func(t)
        
        # DCT per blocs
        dct_rec = block_dct(signal, N)
        dct_error = signal[:len(dct_rec)] - dct_rec
        dct_mse = np.mean(dct_error**2)
        dct_leakage = np.sum(np.abs(np.fft.rfft(dct_error[:256]))**2)
        
        # MDCT
        mdct_rec = overlap_add_mdct(signal, N)
        mdct_error = signal[:len(mdct_rec)] - mdct_rec
        mdct_mse = np.mean(mdct_error**2)
        mdct_leakage = np.sum(np.abs(np.fft.rfft(mdct_error[:256]))**2)
        
        results['test_case'].append(name)
        results['dct_mse'].append(dct_mse)
        results['mdct_mse'].append(mdct_mse)
        results['dct_leakage_energy'].append(dct_leakage)
        results['mdct_leakage_energy'].append(mdct_leakage)
        results['improvement_factor'].append(dct_leakage / (mdct_leakage + 1e-10))
    
    return results

def print_data_table(results):
    """
    Imprimeix una taula amb els resultats
    """
    print("\n" + "="*100)
    print("RESULTATS COMPARATIUS: DCT vs MDCT")
    print("="*100)
    print(f"{'Cas de Test':<25} {'DCT MSE':<15} {'MDCT MSE':<15} {'DCT Leakage':<15} {'MDCT Leakage':<15} {'Millora':<10}")
    print("-"*100)
    
    for i in range(len(results['test_case'])):
        print(f"{results['test_case'][i]:<25} "
              f"{results['dct_mse'][i]:<15.2e} "
              f"{results['mdct_mse'][i]:<15.2e} "
              f"{results['dct_leakage_energy'][i]:<15.2e} "
              f"{results['mdct_leakage_energy'][i]:<15.2e} "
              f"{results['improvement_factor'][i]:<10.1f}x")
    
    print("="*100)
    print("\nNOTA: 'Millora' = Factor de reducció del spectral leakage amb MDCT respecte DCT")
    print("      Valors més alts = MDCT molt millor que DCT\n")

def demo_audio_transient():
    """
    Demostra l'avantatge de MDCT amb transients d'àudio
    """
    N = 128
    total_samples = N * 8
    t = np.arange(total_samples)
    
    # Simular un atac de tambor seguit de decay
    transient_pos = N * 2
    signal = np.zeros(total_samples)
    
    # Atac brusc
    attack = np.exp(-np.arange(N*4) / 50)
    signal[transient_pos:transient_pos+N*4] = attack * np.sin(2 * np.pi * 5 * np.arange(N*4) / N)
    
    # Afegir un to de fons
    signal += 0.3 * np.sin(2 * np.pi * 3 * t / N)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    fig.suptitle('Transients d\'Àudio: DCT vs MDCT', fontsize=14, fontweight='bold')
    
    # Senyal original
    axes[0].plot(t, signal, 'b-', linewidth=1)
    axes[0].set_title('Senyal Original (Transient + To de Fons)')
    axes[0].set_xlabel('Mostra')
    axes[0].set_ylabel('Amplitud')
    axes[0].axvline(x=transient_pos, color='red', linestyle='--', alpha=0.5, label='Inici transient')
    for i in range(1, 8):
        axes[0].axvline(x=i*N, color='gray', linestyle=':', alpha=0.3)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # DCT amb quantització
    dct_rec = np.zeros(total_samples)
    for i in range(8):
        start = i * N
        block = signal[start:start+N]
        coeffs = dct(block, type=2, norm='ortho')
        # Quantització: mantenir només els 10 coeficients més grans
        sorted_idx = np.argsort(np.abs(coeffs))[::-1]
        coeffs_quant = np.zeros_like(coeffs)
        coeffs_quant[sorted_idx[:10]] = coeffs[sorted_idx[:10]]
        dct_rec[start:start+N] = idct(coeffs_quant, type=2, norm='ortho')
    
    axes[1].plot(t, signal, 'b--', alpha=0.5, label='Original')
    axes[1].plot(t, dct_rec, 'r-', linewidth=1, label='DCT 10 coefs/bloc')
    axes[1].axvline(x=transient_pos, color='red', linestyle='--', alpha=0.5)
    for i in range(1, 8):
        axes[1].axvline(x=i*N, color='gray', linestyle=':', alpha=0.3)
    dct_mse = np.mean((signal - dct_rec)**2)
    axes[1].set_title(f'Reconstrucció DCT (MSE: {dct_mse:.4f})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # MDCT amb quantització similar
    mdct_rec = np.zeros(total_samples + N)
    hop = N
    num_frames = (total_samples - N) // hop + 1
    
    for i in range(num_frames):
        start = i * hop
        frame = signal[start:min(start+2*N, total_samples)]
        if len(frame) < 2*N:
            frame = np.pad(frame, (0, 2*N - len(frame)))
        
        coeffs = mdct(frame, N)
        # Quantització: mantenir només els 10 coeficients més grans
        sorted_idx = np.argsort(np.abs(coeffs))[::-1]
        coeffs_quant = np.zeros_like(coeffs)
        coeffs_quant[sorted_idx[:10]] = coeffs[sorted_idx[:10]]
        
        x_rec = imdct(coeffs_quant, N)
        mdct_rec[start:start+2*N] += x_rec
    
    mdct_rec = mdct_rec[:total_samples]
    
    axes[2].plot(t, signal, 'b--', alpha=0.5, label='Original')
    axes[2].plot(t, mdct_rec, 'g-', linewidth=1, label='MDCT 10 coefs/frame')
    axes[2].axvline(x=transient_pos, color='red', linestyle='--', alpha=0.5)
    for i in range(1, 8):
        axes[2].axvline(x=i*N, color='gray', linestyle=':', alpha=0.3)
    mdct_mse = np.mean((signal - mdct_rec)**2)
    axes[2].set_title(f'Reconstrucció MDCT (MSE: {mdct_mse:.4f})')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Errors
    error_dct = signal - dct_rec
    error_mdct = signal - mdct_rec
    
    axes[3].plot(t, error_dct, 'r-', linewidth=1, alpha=0.7, label=f'Error DCT (RMS: {np.sqrt(dct_mse):.4f})')
    axes[3].plot(t, error_mdct, 'g-', linewidth=1, alpha=0.7, label=f'Error MDCT (RMS: {np.sqrt(mdct_mse):.4f})')
    axes[3].axvline(x=transient_pos, color='red', linestyle='--', alpha=0.5)
    for i in range(1, 8):
        axes[3].axvline(x=i*N, color='gray', linestyle=':', alpha=0.3)
    axes[3].set_title('Comparació d\'Errors')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, dct_mse, mdct_mse

def main():
    print("="*70)
    print("DEMOSTRACIÓ: MDCT vs DCT")
    print("Per Què MDCT és Important per Àudio però No per JPEG")
    print("="*70)
    print()
    
    # 1. Efecte de l'enfinestrament
    print("1. Generant figura: Efecte de l'Enfinestrament...")
    fig1 = demo_windowing_effect()
    fig1.savefig('figures/01_windowing_effect.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("   ✓ Guardat: figures/01_windowing_effect.png")
    
    # 2. Artefactes a les fronteres de bloc
    print("2. Generant figura: Artefactes de Bloc...")
    fig2, dct_err, mdct_err = demo_block_boundary_artifacts()
    fig2.savefig('figures/02_block_boundary_artifacts.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"   ✓ Guardat: figures/02_block_boundary_artifacts.png")
    print(f"   DCT MSE: {dct_err:.6f}, MDCT MSE: {mdct_err:.6f}")
    
    # 3. Context JPEG
    print("3. Generant figura: Context JPEG...")
    fig3 = demo_jpeg_context()
    fig3.savefig('figures/03_jpeg_context.png', dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print("   ✓ Guardat: figures/03_jpeg_context.png")
    
    # 4. Model psicoacústic
    print("4. Generant figura: Model Psicoacústic...")
    fig4 = demo_psychoacoustic_masking()
    fig4.savefig('figures/04_psychoacoustic_masking.png', dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print("   ✓ Guardat: figures/04_psychoacoustic_masking.png")
    
    # 5. Transients d'àudio
    print("5. Generant figura: Transients d'Àudio...")
    fig5, _, _ = demo_audio_transient()
    fig5.savefig('figures/05_audio_transient.png', dpi=150, bbox_inches='tight')
    plt.close(fig5)
    print("   ✓ Guardat: figures/05_audio_transient.png")
    
    # 6. Generar senyal de prova i anàlisi complet
    print("6. Generant anàlisi amb senyal de prova...")
    N = 64
    t = np.arange(512)
    test_signal = (np.sin(2 * np.pi * 5.3 * t / (2*N)) + 
                   0.5 * np.sin(2 * np.pi * 12.7 * t / (2*N)) +
                   0.3 * np.random.randn(512) * (t < 128))  # Soroll només al principi
    
    fig6, _ = analyze_spectral_leakage(test_signal, N, "Senyal Complex")
    fig6.savefig('figures/06_spectral_analysis.png', dpi=150, bbox_inches='tight')
    plt.close(fig6)
    print("   ✓ Guardat: figures/06_spectral_analysis.png")
    
    # 7. Generar dades comparatives
    print("7. Generant dades comparatives...")
    results = generate_data_comparison()
    print_data_table(results)
    
    # Guardar resultats en CSV
    import csv
    with open('figures/comparison_data.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Test Case', 'DCT MSE', 'MDCT MSE', 'DCT Leakage', 'MDCT Leakage', 'Improvement Factor'])
        for i in range(len(results['test_case'])):
            writer.writerow([
                results['test_case'][i],
                results['dct_mse'][i],
                results['mdct_mse'][i],
                results['dct_leakage_energy'][i],
                results['mdct_leakage_energy'][i],
                results['improvement_factor'][i]
            ])
    print("   ✓ Guardat: figures/comparison_data.csv")
    
    print()
    print("="*70)
    print("TOTES LES FIGURES GENERADES CORRECTAMENT!")
    print("="*70)
    print()
    print("Resum de fitxers generats:")
    print("- figures/01_windowing_effect.png")
    print("- figures/02_block_boundary_artifacts.png")
    print("- figures/03_jpeg_context.png")
    print("- figures/04_psychoacoustic_masking.png")
    print("- figures/05_audio_transient.png")
    print("- figures/06_spectral_analysis.png")
    print("- figures/comparison_data.csv")
    print()

if __name__ == "__main__":
    main()
