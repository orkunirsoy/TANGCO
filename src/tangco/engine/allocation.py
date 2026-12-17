import numpy as np
import torch

def make_base_logits(S_base, budget_B, tau, device, eps=1e-12):
    """
    Convert a baseline allocation S_base into logits such that
    softmax(logits / tau) * B recovers S_base (up to normalisation).
    """
    S0 = np.maximum(np.asarray(S_base, dtype=np.float64), 0.0)
    s_sum = float(S0.sum())
    if s_sum <= 0:
        S0 = np.full_like(S0, budget_B / S0.size)
    else:
        S0 = S0 / s_sum * budget_B

    logS = np.log(S0 + eps)
    logS -= logS.mean()
    base = (tau * logS).astype(np.float32)
    return torch.from_numpy(base).to(device)


def allocation_from_logits(mu_delta, base_logits, budget_B, tau=1.0, sigma=0.2, device="cpu"):
    """
    Residual softmax allocation around a fixed baseline.

    Samples z ~ N(mu_delta, sigma^2 I), then:
        S = B * softmax((base_logits + z_centred) / tau)

    The score-function log-prob is computed with z treated as fixed (detached).

    Returns
    -------
    S_np      : numpy array of allocations summing to B
    z_centred : centred action tensor (detached)
    logprob   : REINFORCE log-probability (attached to graph via mu_delta)
    """
    dev = torch.device(device)
    mu_delta = mu_delta.to(dev)
    base_logits = base_logits.to(dev)

    if sigma <= 0:
        z_det = mu_delta.detach() - mu_delta.detach().mean()
        logits = (base_logits + z_det) / tau
        S = budget_B * torch.softmax(logits, dim=0)
        return S.detach().cpu().numpy(), z_det, torch.tensor(0.0, device=dev)

    sigma_eff = max(float(sigma), 1e-8)
    raw = mu_delta + sigma_eff * torch.randn_like(mu_delta)
    raw_det = raw.detach()
    z_det = raw_det - raw_det.mean()

    logits = (base_logits + z_det) / tau
    S = budget_B * torch.softmax(logits, dim=0)

    logprob = (
        -0.5 * (((raw_det - mu_delta) / sigma_eff) ** 2).sum()
        - mu_delta.numel() * torch.log(torch.tensor(sigma_eff, device=dev))
    )
    return S.detach().cpu().numpy(), z_det, logprob
