import numpy as np
from skimage.metrics import structural_similarity


def score(prediction, target, border=2):
    """RGB [0,1], shave 2 HR pixels, per-image PSNR and Gaussian-window SSIM."""
    prediction = prediction.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    target = target.detach().cpu().permute(1, 2, 0).numpy()
    if border:
        prediction, target = prediction[border:-border, border:-border], target[border:-border, border:-border]
    mse = float(np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2))
    psnr = float(-10 * np.log10(max(mse, 1e-15)))
    ssim = float(structural_similarity(target, prediction, data_range=1.0, channel_axis=2,
                                      gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
    return {"psnr": psnr, "ssim": ssim, "mse": mse}
