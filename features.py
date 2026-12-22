import numpy as np
import pandas as pd

def add_features(X):
    X = X.copy()
    # RGB -> CIELAB (lebih dekat dengan persepsi warna manusia)
    rgb = X[['R','G','B']].to_numpy(float) / 255.0
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16/116)
    X['L'] = 116 * f[:,1] - 16
    X['a'] = 500 * (f[:,0] - f[:,1])
    X['b_lab'] = 200 * (f[:,1] - f[:,2])
    # ITA: indeks tingkat kecerahan kulit
    b_aman = X['b_lab'].where(X['b_lab'].abs() > 1e-6, 1e-6)
    X['ITA'] = np.degrees(np.arctan((X['L'] - 50) / b_aman))
    X['filteredRatio'] = X['pixelsFiltered'] / X['pixelsAnalyzed'].clip(lower=1)
    X['logPixels'] = np.log1p(X['pixelsAnalyzed'])
    X['gap12'] = X['dist2'] - X['dist1']
    X['gap13'] = X['dist3'] - X['dist1']
    X['undertoneSama'] = (X['undertone'] == X['matchUndertone']).astype(int)
    return X.drop(columns=['pixelsAnalyzed','pixelsFiltered'])
