# Copyright Amazon Web Services and its Affiliates. All Rights Reserved.
# ==============================================================================
"""All-expert MoE TKG with tokens stationary and expert weights moving.

The static all-expert path keeps each 128x128 weight tile stationary and moves the T tokens, so the
Tensor Engine pays one LDWEIGHTS (128 cycles) plus one T-column MATMUL per weight tile, for every tile
of every expert. At decode T (16 to 128) that cost grows with T and is larger than the time to stream
the weights from HBM.

This variant keeps the token tile x^T [128 (H rows), T] stationary and moves the weights in
512-column chunks. Gate/up and down then cost about W/128 PE cycles per expert, independent of T,
plus one LDWEIGHTS per K tile. For T <= 64, PE column groups (``tile_position``) contract up to
128 / column_dim K tiles at the same time into partition offsets of one PSUM tile. Vector adds them.

Scope: FP8 ROW-quantized gate/up and down weights (per output channel scales), optional biases,
POST_SCALE affinities, gate/up clamps, LNC 1 or 2 with H sharded across the cores (as in the static
path). Gate/up partial sums are exchanged between the two cores with ``sendrecv``; each core then
computes the down projection for its own H half.

Data layout per core (T <= 128, H_shard = H / n_prgs):
    hidden          [H0=128, T, H1_shard]   SBUF, H-sharded (H0_T_H1), as delivered by moe_block_tkg
    gate_up PSUM    [T, 2 * I]              fp32 (gate columns [0, I), up [I, 2I))
    act             [T, I]                  after SwiGLU, then transposed to act_T [128, I / 128, T]
    down PSUM       [T, H_shard]            fp32
    accumulator     [T, H_shard]            fp32, summed over experts, stored once as io_dtype
"""

import nki.isa as nisa
import nki.language as nl

from ...utils.allocator import SbufManager
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil, get_nl_act_fn_from_type
from ...utils.logging import get_logger
from ...utils.tiled_range import TiledRange
from .mlp_parameters import MLPParameters
from .mlp_tkg_constants import MLPTKGConstants
from .projection_utils import input_norm_load
from ...utils.common_types import ExpertAffinityScaleMode

PSUM_FMAX = 512

import os as _os

_WM_COLGROUPS = _os.environ.get("NKILIB_MOE_WM_COLGROUPS", "0") == "1"
_WM_NBUF = int(_os.environ.get("NKILIB_MOE_WM_NBUF", "2"))


def all_expert_wm_supported(params: MLPParameters, T: int) -> bool:
    """Return True if the weights-moving all-expert path supports these parameters."""
    q = params.quant_params
    if not (q.is_quant_row() and params.down_proj_weights_tensor is not None):
        return False
    if params.expert_params.expert_affinities_scaling_mode != ExpertAffinityScaleMode.POST_SCALE:
        return False
    if params.skip_gate_proj or T > 128 or T < 1:
        return False
    return True


def _col_dim(T: int) -> int:
    """PE column group width for T tokens: 32, 64 or 128 (one group)."""
    if T <= 32:
        return 32
    if T <= 64:
        return 64
    return 128


def _all_expert_moe_tkg_wm(params: MLPParameters, output: nl.NkiTensor) -> nl.NkiTensor:
    """Run the all-expert MoE with tokens stationary and weights moving.

    Args:
        params (MLPParameters): Same parameters as the static all-expert path. Gate/up weights
            [E, H, 2, I] or gate/up-major [E, 2, H, I]; down [E, I, H]; ROW scales gate/up
            [E, 2, I] (or [E, 1, 2I]) and down [E, H] (or [E, 1, H]); biases gate/up [E, 2, I], down [E, H].
        output (nl.NkiTensor): [T, H] in HBM.

    Returns:
        nl.NkiTensor: ``output``.
    """
    dims = MLPTKGConstants.calculate_constants(params)
    T = dims.T
    H0 = dims.H0
    I = dims.I
    E = dims.E
    H1_shard = dims.H1_shard
    H_shard = dims.H_per_shard
    h_base = dims.H1_offset * H0
    n_prg = dims.num_shards
    sid = dims.shard_id
    io_dtype = params.hidden_tensor.dtype
    kernel_assert(T <= 128, f"weights-moving all-expert supports T <= 128, got {T}")
    kernel_assert(I % H0 == 0, f"I must be a multiple of 128, got {I}")
    kernel_assert(H_shard % PSUM_FMAX == 0, f"H_shard must be a multiple of 512, got {H_shard}")
    I1 = I // H0
    GU = 2 * I
    # One accumulation group per 512-column chunk (PE column groups serialized on hardware: no gain).
    cd = _col_dim(T) if _WM_COLGROUPS else 128
    G = H0 // cd

    hidden = params.hidden_tensor
    gu_w = params.gate_proj_weights_tensor
    dn_w = params.down_proj_weights_tensor
    gu_major = gu_w.shape[1] == 2
    gu_b = params.bias_params.gate_proj_bias_tensor
    dn_b = params.bias_params.down_proj_bias_tensor
    gu_s = params.quant_params.gate_w_scale
    dn_s = params.quant_params.down_w_scale
    aff = params.expert_params.expert_affinities
    hidden_h1_dim = dims.hidden_layout.get_h1_dim()
    w_dtype = gu_w.dtype

    sbm = SbufManager(0, 200000, get_logger("all_expert_wm"), use_auto_alloc=True)
    sbm.open_scope()
    alloc = sbm.alloc_stack

    if hidden.buffer != nl.sbuf:
        hid_sb = alloc((H0, T, H1_shard), dtype=io_dtype, buffer=nl.sbuf, name="wm_hidden")
        input_norm_load(hidden, hid_sb, params, dims, sbm=sbm, T_offset=0)
        hidden = hid_sb
        hidden_h1_dim = 2
    acc = alloc((T, H_shard), dtype=nl.float32, buffer=nl.sbuf, name="wm_acc")
    nisa.memset(dst=acc, value=0.0)

    if aff.buffer == nl.sbuf:
        aff_sb = aff
    else:
        aff_sb = alloc((T, E), dtype=aff.dtype, buffer=nl.sbuf, name="wm_aff")
        nisa.dma_copy(dst=aff_sb, src=aff[0:T, 0:E])

    NBUF = _WM_NBUF

    def _load_expert(e, slot):
        """Issue the DMAs for expert e into buffer slot (weights, scales, biases)."""
        bufs = {}
        w_gu = alloc((H0, H1_shard, GU), dtype=w_dtype, buffer=nl.sbuf, name=f"w_gu_s{slot}_e{e}")
        for g in range(2):
            if gu_major:
                src = gu_w.select(dim=0, index=e).select(dim=0, index=g)               # [H, I]
            else:
                src = gu_w.select(dim=0, index=e).select(dim=1, index=g)               # [H, I]
            src = src.slice(dim=0, start=h_base, end=h_base + H_shard).reshape_dim(dim=0, shape=(H0, H1_shard))
            nisa.dma_copy(dst=w_gu[:, :, nl.ds(g * I, I)], src=src, dge_mode=nisa.dge_mode.hwdge)
        w_dn = alloc((H0, I1, H_shard), dtype=w_dtype, buffer=nl.sbuf, name=f"w_dn_s{slot}_e{e}")
        dsrc = dn_w.select(dim=0, index=e).slice(dim=1, start=h_base, end=h_base + H_shard)    # [I, H_shard]
        nisa.dma_copy(dst=w_dn, src=dsrc.reshape_dim(dim=0, shape=(I1, H0)).permute((1, 0, 2)),
                      dge_mode=nisa.dge_mode.hwdge)
        s_gu = alloc((T, GU), dtype=nl.float32, buffer=nl.sbuf, name=f"s_gu_s{slot}_e{e}")
        gs = gu_s.select(dim=0, index=e).reshape((1, GU))
        nisa.dma_copy(dst=s_gu, src=gs.broadcast(dim=0, size=T))
        s_dn = alloc((T, H_shard), dtype=nl.float32, buffer=nl.sbuf, name=f"s_dn_s{slot}_e{e}")
        ds_ = dn_s.select(dim=0, index=e).reshape((1, dn_s.shape[-1])).slice(dim=1, start=h_base, end=h_base + H_shard)
        nisa.dma_copy(dst=s_dn, src=ds_.broadcast(dim=0, size=T))
        b_gu = b_dn = None
        if gu_b is not None:
            b_gu = alloc((T, GU), dtype=gu_b.dtype, buffer=nl.sbuf, name=f"b_gu_s{slot}_e{e}")
            nisa.dma_copy(dst=b_gu, src=gu_b.select(dim=0, index=e).reshape((1, GU)).broadcast(dim=0, size=T))
        if dn_b is not None:
            b_dn = alloc((T, H_shard), dtype=dn_b.dtype, buffer=nl.sbuf, name=f"b_dn_s{slot}_e{e}")
            nisa.dma_copy(dst=b_dn, src=dn_b.select(dim=0, index=e).reshape((1, dn_b.shape[-1]))
                          .slice(dim=1, start=h_base, end=h_base + H_shard).broadcast(dim=0, size=T))
        return w_gu, w_dn, s_gu, s_dn, b_gu, b_dn

    loaded = {}
    for e in range(min(NBUF, E)):
        loaded[e] = _load_expert(e, e % NBUF)

    for e in range(E):
        sbm.set_name_prefix(f"wm_e{e}_")
        w_gu, w_dn, s_gu, s_dn, b_gu, b_dn = loaded.pop(e)

        # ---- gate/up: PSUM [T(+groups), GU] in chunks of 512 columns ----
        gu_sb = alloc((T, GU), dtype=nl.float32, buffer=nl.sbuf, name="gu_sb")
        # K outer, 512-column chunks inner: the x^T tile stays loaded for all chunks (one LDWEIGHTS per K tile).
        gu_chunks = list(TiledRange(GU, PSUM_FMAX))
        gu_ps = [nl.ndarray((H0, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum, name=f"wm_e{e}_gu_ps_{c.index}")
                 for c in gu_chunks]
        for k0 in range(0, H1_shard, G):
            for g in range(min(G, H1_shard - k0)):
                k = k0 + g
                for c in gu_chunks:
                    nisa.nc_matmul(
                        dst=gu_ps[c.index][nl.ds(cd * g, T), 0:c.size],
                        stationary=hidden.select(dim=hidden_h1_dim, index=k),
                        moving=w_gu[:, k, nl.ds(c.start_offset, c.size)],
                        tile_position=(0, cd * g) if G > 1 else (),
                        tile_size=(H0, cd) if G > 1 else (),
                    )
        if e + NBUF < E:
            loaded[e + NBUF] = _load_expert(e + NBUF, (e + NBUF) % NBUF)
        for c in gu_chunks:
            ps = gu_ps[c.index]
            dst = gu_sb[:, nl.ds(c.start_offset, c.size)]
            if gu_b is not None and sid == 0:
                # dst = psum * scale + bias  (one pass; bias only on core 0 before the cross-core add)
                nisa.tensor_tensor(dst=dst, data1=ps[0:T, 0:c.size], data2=s_gu[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
                nisa.tensor_tensor(dst=dst, data1=dst, data2=b_gu[:, nl.ds(c.start_offset, c.size)], op=nl.add)
            else:
                nisa.tensor_tensor(dst=dst, data1=ps[0:T, 0:c.size], data2=s_gu[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
            for g in range(1, min(G, H1_shard)):
                tmp = alloc((T, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf, name=f"gu_tmp_{c.index}_{g}")
                nisa.tensor_tensor(dst=tmp[:, 0:c.size], data1=ps[nl.ds(cd * g, T), 0:c.size],
                                   data2=s_gu[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
                nisa.tensor_tensor(dst=dst, data1=dst, data2=tmp[:, 0:c.size], op=nl.add)
        if n_prg > 1:
            recv = alloc((T, GU), dtype=nl.float32, buffer=nl.sbuf, name="gu_recv")
            nisa.sendrecv(src=gu_sb, dst=recv, send_to_rank=1 - sid, recv_from_rank=1 - sid, pipe_id=0)
            nisa.tensor_tensor(dst=gu_sb, data1=gu_sb, data2=recv, op=nl.add)

        # ---- SwiGLU (GPT-OSS clamps), [T, I] ----
        gate = gu_sb[:, 0:I]
        up = gu_sb[:, nl.ds(I, I)]
        if params.gate_clamp_upper_limit is not None:
            nisa.tensor_scalar(dst=gate, data=gate, op0=nl.minimum, operand0=params.gate_clamp_upper_limit)
        if params.gate_clamp_lower_limit is not None:
            nisa.tensor_scalar(dst=gate, data=gate, op0=nl.maximum, operand0=params.gate_clamp_lower_limit)
        nisa.activation(dst=gate, op=get_nl_act_fn_from_type(params.activation_fn), data=gate, scale=1.0)
        if params.up_clamp_upper_limit is not None:
            nisa.tensor_scalar(dst=up, data=up, op0=nl.minimum, operand0=params.up_clamp_upper_limit)
        if params.up_clamp_lower_limit is not None:
            nisa.tensor_scalar(dst=up, data=up, op0=nl.maximum, operand0=params.up_clamp_lower_limit)
        act = alloc((T, I), dtype=io_dtype, buffer=nl.sbuf, name="act")
        nisa.tensor_tensor(dst=act, data1=gate, data2=up, op=nl.multiply)

        # ---- transpose act [T, I] -> act_T [128, I1, T] ----
        act_T = alloc((H0, I1, T), dtype=io_dtype, buffer=nl.sbuf, name="act_T")
        for i in range(I1):
            tp = nl.ndarray((H0, T), dtype=io_dtype, buffer=nl.psum, name=f"wm_e{e}_act_tp_{i}")
            nisa.nc_transpose(dst=tp, data=act[:, nl.ds(i * H0, H0)])
            nisa.tensor_copy(dst=act_T[:, i, :], src=tp)

        # ---- down: PSUM [T, H_shard] in chunks of 512 columns ----
        a_e = aff_sb[0:T, nl.ds(e, 1)]
        Gd = min(G, I1)
        dn_chunks = list(TiledRange(H_shard, PSUM_FMAX))
        dn_ps = [nl.ndarray((H0, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum, name=f"wm_e{e}_dn_ps_{c.index}")
                 for c in dn_chunks]
        for k0 in range(0, I1, Gd):
            for g in range(min(Gd, I1 - k0)):
                k = k0 + g
                for c in dn_chunks:
                    nisa.nc_matmul(
                        dst=dn_ps[c.index][nl.ds(cd * g, T), 0:c.size],
                        stationary=act_T[:, k, :],
                        moving=w_dn[:, k, nl.ds(c.start_offset, c.size)],
                        tile_position=(0, cd * g) if Gd > 1 else (),
                        tile_size=(H0, cd) if Gd > 1 else (),
                    )
        for c in dn_chunks:
            ps = dn_ps[c.index]
            y = alloc((T, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf, name=f"dn_y_{c.index}")
            nisa.tensor_tensor(dst=y[:, 0:c.size], data1=ps[0:T, 0:c.size],
                               data2=s_dn[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
            for g in range(1, Gd):
                tmp = alloc((T, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf, name=f"dn_tmp_{c.index}_{g}")
                nisa.tensor_tensor(dst=tmp[:, 0:c.size], data1=ps[nl.ds(cd * g, T), 0:c.size],
                                   data2=s_dn[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
                nisa.tensor_tensor(dst=y[:, 0:c.size], data1=y[:, 0:c.size], data2=tmp[:, 0:c.size], op=nl.add)
            if dn_b is not None:
                nisa.tensor_tensor(dst=y[:, 0:c.size], data1=y[:, 0:c.size],
                                   data2=b_dn[:, nl.ds(c.start_offset, c.size)], op=nl.add)
            # acc += affinity[t, e] * y   (per-partition scalar)
            nisa.scalar_tensor_tensor(dst=acc[:, nl.ds(c.start_offset, c.size)], data=y[:, 0:c.size],
                                      op0=nl.multiply, operand0=a_e, op1=nl.add,
                                      operand1=acc[:, nl.ds(c.start_offset, c.size)])
        sbm.increment_section()

    out_sb = alloc((T, H_shard), dtype=output.dtype, buffer=nl.sbuf, name="wm_out")
    nisa.tensor_copy(dst=out_sb, src=acc)
    nisa.dma_copy(dst=output[0:T, nl.ds(h_base, H_shard)], src=out_sb)
    sbm.close_scope()
    return output
