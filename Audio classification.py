import librosa


audio_file = ""  
y, sr = librosa.load(audio_file, sr=None)  # y = audio samples, sr = sample rate
print("Sample rate:", sr)

mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
print("MFCCs")
for i in range(5):
    print([round(mfccs[j][i], 2) for j in range(5)])


chroma = librosa.feature.chroma_stft(y=y, sr=sr)
print("Chroma")
for i in range(5):
    print([round(chroma[j][i], 2) for j in range(5)])


contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
print("Spectral Contrast")
for i in range(5):
    print([round(contrast[j][i], 2) for j in range(5)])
