"""Image preprocessing variants applied at 224x224 (same as M2)."""
import cv2

def raw(a): return a

def bengraham(a):
    """Ben Graham (2015): 4*I - 4*G_sigma*I + 128, sigma = 224/30."""
    return cv2.addWeighted(a, 4, cv2.GaussianBlur(a, (0,0), 224/30), -4, 128)

PP = {"raw": raw, "bengraham": bengraham}
