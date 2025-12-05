# 얼굴 ROI의 RGB 시계열 → POS 알고리즘을 통해 rPPG(BVP) 신호 추출
# band-pass filtering 포함
# Amplitude 계산 함수 포함


import numpy as np
import cv2
from scipy.signal import butter, filtfilt


def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def bandpass_filter(signal, lowcut, highcut, fs, order=3):
    if len(signal) < (order * 3 + 1):
        return signal - np.mean(signal)
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    filtered = filtfilt(b, a, signal)
    return filtered - np.mean(filtered)


class POSRPPGExtractor:
    def __init__(self, fs=30, lowcut=0.7, highcut=4.0):
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut

    def extract(self, rgb_ts):
        X = rgb_ts.astype(np.float64)
        X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)

        S = np.zeros(len(X))
        for i in range(len(X)):
            r, g, b = X[i]
            S[i] = g - b

        S = bandpass_filter(S, self.lowcut, self.highcut, self.fs)
        S = (S - np.mean(S)) / (np.std(S) + 1e-8)
        return S


def compute_window_amplitude(bvp_window):
    if bvp_window.size == 0:
        return 0.0
    amp_pp = np.max(bvp_window) - np.min(bvp_window)
    rms = np.sqrt(np.mean(bvp_window ** 2))
    return 0.5 * amp_pp + 0.5 * rms
