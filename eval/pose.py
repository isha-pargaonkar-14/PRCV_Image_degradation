"""Camera pose metrics. All poses are 4x4 camera-to-world in OpenCV axes."""
import numpy as np


def w2c_to_c2w(extrinsic):
    """(N, 3, 4) or (N, 4, 4) world-to-camera -> (N, 4, 4) camera-to-world."""
    N = extrinsic.shape[0]
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, :3, :4] = extrinsic[:, :3, :4]
    return np.linalg.inv(T)


def umeyama(src, dst, with_scale=True):
    """Find s, R, t minimising ||dst - (s R src + t)||. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(Y.T @ X / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (X ** 2).sum(1).mean() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def sim3_matrix(s, R, t):
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return M


def rot_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def align_poses(c2w_pred, c2w_gt):
    """Sim(3)-align predicted camera centres to GT. Returns aligned c2w and (s, R, t)."""
    s, R, t = umeyama(c2w_pred[:, :3, 3], c2w_gt[:, :3, 3])
    aligned = c2w_pred.copy()
    aligned[:, :3, :3] = R @ c2w_pred[:, :3, :3]
    aligned[:, :3, 3] = (s * (R @ c2w_pred[:, :3, 3].T)).T + t
    return aligned, (s, R, t)


def pose_metrics(c2w_pred, c2w_gt):
    """
    ATE: RMSE of camera centres after Sim(3) alignment (GT units).
    RPE: mean error of consecutive relative motions (translation in GT units, rotation in deg).
    RRA@15 / RTA@15: fraction of ALL frame pairs with relative rotation / translation-direction
                     error under 15 deg (scale-free, as in VGGT's evaluation).
    AUC@30: mean accuracy of max(rot_err, trans_err) over thresholds 1..30 deg.
    """
    aligned, (s, R, t) = align_poses(c2w_pred, c2w_gt)
    ate = np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - c2w_gt[:, :3, 3]) ** 2, 1)))

    rpe_t, rpe_r = [], []
    for i in range(len(c2w_gt) - 1):
        rel_p = np.linalg.inv(aligned[i]) @ aligned[i + 1]
        rel_g = np.linalg.inv(c2w_gt[i]) @ c2w_gt[i + 1]
        E = np.linalg.inv(rel_g) @ rel_p
        rpe_t.append(np.linalg.norm(E[:3, 3]))
        rpe_r.append(rot_angle_deg(E[:3, :3]))

    rot_errs, trans_errs = [], []
    N = len(c2w_gt)
    for i in range(N):
        for j in range(i + 1, N):
            rp = np.linalg.inv(c2w_pred[i]) @ c2w_pred[j]
            rg = np.linalg.inv(c2w_gt[i]) @ c2w_gt[j]
            rot_errs.append(rot_angle_deg(rp[:3, :3].T @ rg[:3, :3]))
            tp, tg = rp[:3, 3], rg[:3, 3]
            denom = np.linalg.norm(tp) * np.linalg.norm(tg)
            cos = np.dot(tp, tg) / denom if denom > 1e-12 else 1.0
            trans_errs.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    rot_errs, trans_errs = np.array(rot_errs), np.array(trans_errs)
    worst = np.maximum(rot_errs, trans_errs)
    auc30 = np.mean([np.mean(worst < th) for th in range(1, 31)])

    return {
        "ATE": float(ate),
        "RPE_trans": float(np.mean(rpe_t)),
        "RPE_rot_deg": float(np.mean(rpe_r)),
        "RRA@15": float(np.mean(rot_errs < 15)),
        "RTA@15": float(np.mean(trans_errs < 15)),
        "AUC@30": float(auc30),
        "sim3_scale": float(s),
    }
