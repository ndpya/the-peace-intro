import numpy as np

def normalize_landmarks_array(coords):
    # center on wrist (landmark 0) and scale by hand size
    coords = coords.copy().astype(float)
    
    # translate by subtracting
    wrist = coords[0].copy()
    coords -= wrist
    
    # scale by dividing distance from wrist to middle finger (landmark 9)
    scale = np.linalg.norm(coords[9])
    if scale > 1e-6:
        coords /= scale
        
    return coords.flatten()