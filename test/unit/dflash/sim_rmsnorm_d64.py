"""Simulator check: attention_block_tkg._rms_norm_inplace for d_head < 128 (partition dim 64) and 128 (unchanged)."""
import sys

import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl

sys.path.insert(0, "/local/home/jburtoft/Documents/opencode/working/gpt_oss_trn2/tmp/nkwt/src")
from nkilib_src.nkilib.core.utils.allocator import SbufManager  # noqa: E402
from nkilib_src.nkilib.experimental.transformer.attention_block_tkg import _rms_norm_inplace  # noqa: E402


def make_kernel(d, n, eps):
    @nki.jit
    def k(x_hbm, w_hbm):
        out = nl.ndarray((d, n), dtype=x_hbm.dtype, buffer=nl.shared_hbm)
        sbm = SbufManager(0, 24 * 1024 * 1024 // 128, use_auto_alloc=True)
        sbm.open_scope()
        x_sb = sbm.alloc_stack((d, n), dtype=x_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(x_sb, x_hbm)
        _rms_norm_inplace(x_sb, eps, n_d_tiles=1, w=w_hbm, sbm=sbm)
        nisa.dma_copy(out, x_sb)
        sbm.close_scope()
        return out

    return k


def ref(x, w, eps):
    xf = x.astype(np.float32)
    r = 1.0 / np.sqrt((xf**2).mean(0, keepdims=True) + eps)
    return xf * r * w.reshape(-1, 1)


ok = True
for d, n in [(64, 96), (64, 600), (128, 96)]:
    rng = np.random.default_rng(d + n)
    x = rng.standard_normal((d, n)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal((1, d))).astype(np.float32)
    y = nki.simulate(make_kernel(d, n, 1e-5))(x, w)
    e = np.abs(np.asarray(y) - ref(x, w, 1e-5)).max()
    print(f"d={d} n={n} max_abs_err={e:.2e}", "OK" if e < 1e-4 else "FAIL")
    ok &= e < 1e-4
print("ALL_OK" if ok else "FAILED")
