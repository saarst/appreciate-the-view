import torch

SIGMA = 10.0
GAMMA = 1 / (2 * SIGMA**2)
SCALE = 10.0


@torch.no_grad()
def compute_mmd(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-12,
):
    """
    Unbiased estimator of MMD (Gretton et al.) using an RBF kernel:
        k(a,b) = exp(-gamma * ||a-b||^2)

    x: [N, D], y: [M, D]
    """
    assert x.dim() == 2 and y.dim() == 2, "x and y must be [N,D] and [M,D]"
    N, D = x.shape
    M, Dy = y.shape
    assert D == Dy, "x and y must have same feature dimension"
    assert N > 1 and M > 1, "unbiased estimator needs at least 2 samples in each set"

    # Squared norms
    x_sq = (x * x).sum(dim=1)  # [N]
    y_sq = (y * y).sum(dim=1)  # [M]

    # Pairwise squared distances
    xx = x @ x.T               # [N, N]
    yy = y @ y.T               # [M, M]
    xy = x @ y.T               # [N, M]

    dxx = (-2 * xx + x_sq[:, None] + x_sq[None, :])  # [N, N]
    dyy = (-2 * yy + y_sq[:, None] + y_sq[None, :])  # [M, M]
    dxy = (-2 * xy + x_sq[:, None] + y_sq[None, :])  # [N, M]

    Kxx = torch.exp(-GAMMA * dxx)
    Kyy = torch.exp(-GAMMA * dyy)
    Kxy = torch.exp(-GAMMA * dxy)

    # Unbiased: remove diagonal (i=i) terms
    sum_Kxx = Kxx.sum() - Kxx.diag().sum()
    sum_Kyy = Kyy.sum() - Kyy.diag().sum()

    k_xx = sum_Kxx / (N * (N - 1))
    k_yy = sum_Kyy / (M * (M - 1))
    k_xy = Kxy.mean()  # already unbiased (no diagonal notion across sets)

    mmd2 = (k_xx + k_yy - 2.0 * k_xy).clamp_min(0.0)
    return SCALE * torch.sqrt(mmd2 + eps)
