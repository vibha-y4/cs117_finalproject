import numpy as np
import cv2
from pathlib import Path


def decode(imprefix, start, threshold):
    """
    Decode a 10-bit Gray code sequence into per-pixel decimal values.

    Reads 20 images (10 normal/inverted pairs) named {imprefix}{N:02d}.png
    and returns both the decoded value (0-1023) and a validity mask.

    Parameters
    ----------
    imprefix  : str   - path prefix including directory, e.g. 'data/david/grab_0/frame_C0_'
    start     : int   - starting image index (0 for horizontal, 20 for vertical)
    threshold : float - minimum abs difference between a pair to trust that bit (0.02 works well)

    Returns
    -------
    code : (H, W) float array - decoded values in range [0, 1023]
    mask : (H, W) bool array  - True where all 10 bits decoded reliably
    """
    nbits = 10
    bits = []
    mask = None

    for i in range(nbits):
        # each bit has a normal image and its inverse
        idx_pos = start + 2 * i
        idx_neg = start + 2 * i + 1
        fname_pos = f"{imprefix}{idx_pos:02d}_u.png"
        fname_neg = f"{imprefix}{idx_neg:02d}_u.png"

        img_pos = cv2.imread(fname_pos).astype(float) / 255.0
        img_neg = cv2.imread(fname_neg).astype(float) / 255.0

        # convert to grayscale if color
        if img_pos.ndim == 3:
            img_pos = 0.2126*img_pos[...,2] + 0.7152*img_pos[...,1] + 0.0722*img_pos[...,0]
            img_neg = 0.2126*img_neg[...,2] + 0.7152*img_neg[...,1] + 0.0722*img_neg[...,0]

        # initialize mask on first iteration
        if mask is None:
            mask = np.ones(img_pos.shape, dtype=bool)

        # mark pixels where contrast is too low to trust this bit
        diff = np.abs(img_pos - img_neg)
        mask &= (diff >= threshold)

        # decode bit: 1 if normal > inverted, else 0
        bits.append((img_pos > img_neg).astype(np.uint16))

    # convert Gray code bits to standard binary (XOR chain from MSB)
    bcd = [None] * nbits
    bcd[0] = bits[0].copy()
    for i in range(1, nbits):
        bcd[i] = bcd[i-1] ^ bits[i]

    # convert binary to decimal value
    code = np.zeros(mask.shape, dtype=float)
    for i in range(nbits):
        code += bcd[i].astype(float) * (2 ** (nbits - 1 - i))

    return code, mask