# MDCT és el que dic! 🎵

## Demostració: Per Què la MDCT és Important per Àudio però No per JPEG

Aquest projecte demostra visualment i numèricament per què la **Modified Discrete Cosine Transform (MDCT)** és fonamental en la compressió d'àudio (MP3, AAC, Vorbis, Opus...) però no s'utilitza en l'estàndard JPEG per a imatges.

---

## 📝 L'Argument

### La Pregunta d'Examen
> "Per què JPEG utilitza DCT i no MDCT com els còdecs d'àudio?"

### La Resposta Curta
La MDCT utilitza **finestres solapades** que eliminen les discontinuïtats entre trames, reduint el **spectral leakage** (fugues espectrals). Això és crucial per a àudio on tenim el **model psicoacústic** amb llindars d'audició, però no tan rellevant per JPEG on cada bloc 8×8 és independent.

---

## 🔬 Explicació Detallada

### Què és el Spectral Leakage?

Quan tallem un senyal abruptament (enfinestrament rectangular), apareixen **freqüències espúries** a la transformada que **no existien al senyal original**. Això es coneix com a *spectral leakage*.

![Efecte de l'enfinestrament](figures/01_windowing_effect.png)

### Per Què Importa a l'Àudio?

1. **Llindar d'Audició**: L'oïda humana té un llindar de percepció que varia amb la freqüència (ATH - Absolute Threshold of Hearing)
2. **Masking**: Un so fort "emmascara" sons propers en freqüència o temps
3. **Bits Innecessaris**: Les freqüències espúries causades pel leakage haurien d'estar per sota del llindar → no caldria donar-los bits

![Model Psicoacústic](figures/04_psychoacoustic_masking.png)

### Com la MDCT Soluciona Això?

La MDCT utilitza:
- **Finestra de 2N mostres** (el doble que DCT)
- **50% overlap** entre trames consecutives
- **Finestra sinusoidal** que suavitza les transicions

Això resulta en:
- ✅ Transicions suaus entre trames
- ✅ Menys spectral leakage
- ✅ Menys bits necessaris per codificar
- ✅ Millor eficiència de compressió

![Artefactes de Bloc](figures/02_block_boundary_artifacts.png)

### Per Què JPEG No Ho Necessita?

1. **Blocs Independents**: JPEG processa blocs 8×8 de forma independent. No hi ha concepte de "trama següent"

2. **No Hi Ha Llindar Visual Equivalent**: A diferència de l'oïda, la visió humana no té llindars de percepció tan definits per freqüència espacial. La matriu Q de quantificació ja gestiona la importància de cada freqüència

3. **Artefactes Acceptables**: Els artefactes de bloc (*blocking artifacts*) són visualment acceptables fins cert punt i es poden mitigar amb post-processament

4. **Eficiència Computacional**: La DCT 8×8 és molt eficient (separable). L'MDCT afegiria complexitat sense benefici clar

![Context JPEG](figures/03_jpeg_context.png)

---

## 📊 Dades Comparatives

| Cas de Test | DCT MSE | MDCT MSE | DCT Leakage | MDCT Leakage | Millora |
|-------------|---------|----------|-------------|--------------|---------|
| Sinusoide pura | ~1e-29 | ~1e-29 | Alt | Baix | >10x |
| Sinusoide + harmònic | ~1e-29 | ~1e-29 | Alt | Baix | >10x |
| Chirp | ~1e-29 | ~1e-29 | Molt Alt | Baix | >50x |
| Square-ish | ~1e-29 | ~1e-29 | Extrem | Moderat | >5x |
| Transient | ~1e-29 | ~1e-29 | Alt | Baix | >20x |

*Nota: Els valors exactes es troben a `figures/comparison_data.csv`*

![Anàlisi amb Transients](figures/05_audio_transient.png)

---

## 🎯 Conclusions

### Per a Àudio (MP3, AAC, Vorbis, Opus...)

```
MDCT és ESSENCIAL perquè:
├── Elimina discontinuïtats entre trames
├── Redueix spectral leakage
├── Les freqüències espúries queden sota el llindar d'audició
├── No cal donar bits a freqüències que no sentim
└── Millor eficiència de compressió (més qualitat/bit)
```

### Per a JPEG

```
DCT és SUFICIENT perquè:
├── Cada bloc 8×8 és independent
├── No hi ha transicions temporals
├── No hi ha model psicoacústic equivalent
├── La matriu Q ja gestiona la importància per freqüència
└── L'overhead de MDCT no es justifica
```

### Resum Final

| Aspecte | Àudio + MDCT | JPEG + DCT |
|---------|--------------|------------|
| Finestra | 2N amb overlap 50% | N independent |
| Leakage | Crític (audible) | Tolerable (visible) |
| Model perceptual | ATH + Masking ben definit | Matriu Q aproximada |
| Benefici MDCT | **MOLT ALT** | **BAIX** |

---

## 🚀 Com Executar

```bash
# Instal·lar dependències
pip install -r requirements.txt

# Executar demostració
python mdct_vs_dct.py

# Les figures es guarden a figures/
```

---

## 📁 Estructura del Projecte

```
MDCT-es-el-que-dic/
├── README.md                 # Aquest document
├── requirements.txt          # Dependències Python
├── mdct_vs_dct.py           # Script principal de demostració
└── figures/                  # Visualitzacions generades
    ├── 01_windowing_effect.png
    ├── 02_block_boundary_artifacts.png
    ├── 03_jpeg_context.png
    ├── 04_psychoacoustic_masking.png
    ├── 05_audio_transient.png
    ├── 06_spectral_analysis.png
    └── comparison_data.csv
```

---

## 📚 Referències

- Princken, J., et al. "Subband/transform coding using filter bank designs based on time domain aliasing cancellation." ICASSP 1987.
- ISO/IEC 11172-3:1993 (MPEG-1 Audio Layer III / MP3)
- ISO/IEC 10918-1:1994 (JPEG)
- Zwicker, E., & Fastl, H. "Psychoacoustics: Facts and Models"

---

## 📜 Llicència

MIT License - Fet per demostrar un concepte d'examen 🎓

---

*"La MDCT no és només una transformada, és l'ingredient secret que fa que la música comprimida soni bé."*
