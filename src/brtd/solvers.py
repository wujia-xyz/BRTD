"""Minimum-norm measurement correction with fixed-order linear products."""
import torch

@torch.no_grad()
def cgme(x, y, op, steps=32, return_trace=False):
    """Classical CG on A A.T, with a minimum-norm image correction.

    This is a comparator / terminal correction, not claimed as our invention.
    """
    output_dtype=x.dtype
    compute_dtype=getattr(op,'compute_dtype',x.dtype)
    x=x.to(compute_dtype)
    y=y.to(compute_dtype)
    r = op.forward(x) - y
    p = r.clone()
    rr = r.double().square().sum()
    trace = []
    for _ in range(steps):
        d = op.transpose(p)
        denom = d.double().square().sum()
        if float(denom) < 1e-25 or float(rr) < 1e-25:
            break
        alpha = rr / denom
        x = x - alpha.to(x.dtype) * d
        r = r - alpha.to(r.dtype) * op.forward(d)
        rr_next = r.double().square().sum()
        if return_trace:
            trace.append({'predicted_sse_gain':float(alpha * rr),
                          'recursive_residual_norm':float(rr_next.sqrt())})
        p = r + (rr_next / rr).to(p.dtype) * p
        rr = rr_next
    x=x.to(output_dtype)
    return (x, trace) if return_trace else x
