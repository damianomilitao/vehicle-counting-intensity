"""Decoded presentation timestamp of every frame of each recording.

The frames are read in the same order as in the signal extraction (OpenCV, FFmpeg back end) and the
timestamp of each decoded frame (CAP_PROP_POS_MSEC) is stored in ts/<name>.npy, in seconds from the
first frame. All event times of the article (annotations and detections) are taken from these arrays.
Usage: python timestamps.py [name ...]
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import V, E


def decode_times(path):
    cap = cv2.VideoCapture(path)
    t = []
    while cap.grab():
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    t = np.asarray(t, float) / 1000.0
    return t - t[0]


if __name__ == '__main__':
    names = sys.argv[1:] or list(V)
    os.makedirs(E + 'ts', exist_ok=True)
    for n in names:
        t = decode_times(E + 'videos/' + V[n][0])
        np.save(E + f'ts/{n}.npy', t)
        dt = np.diff(t)
        print(n, len(t), 'frames', f'{t[-1]:.3f} s', 'mean rate %.4f' % ((len(t) - 1) / t[-1]),
              'min/max interval %.4f/%.4f s' % (dt.min(), dt.max()), flush=True)
