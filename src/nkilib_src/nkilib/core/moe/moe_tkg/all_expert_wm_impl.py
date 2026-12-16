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
_WM_NBUF = int(_os.environ.get("NKILIB_MOE_WM_NBUF", "3"))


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
        # Scales / biases: one row per expert from HBM ([1, C]); replicated over the T partitions
        # on chip when used (_bcast_rows), not by stride-0 DMA (which reads the row T times).
        r_gu = alloc((1, GU), dtype=nl.float32, buffer=nl.sbuf, name=f"r_gu_s{slot}_e{e}")
        nisa.dma_copy(dst=r_gu, src=gu_s.select(dim=0, index=e).reshape((1, GU)))
        r_dn = alloc((1, H_shard), dtype=nl.float32, buffer=nl.sbuf, name=f"r_dn_s{slot}_e{e}")
        nisa.dma_copy(dst=r_dn, src=dn_s.select(dim=0, index=e).reshape((1, dn_s.shape[-1]))
                      .slice(dim=1, start=h_base, end=h_base + H_shard))
        rb_gu = rb_dn = None
        if gu_b is not None:
            rb_gu = alloc((1, GU), dtype=gu_b.dtype, buffer=nl.sbuf, name=f"rb_gu_s{slot}_e{e}")
            nisa.dma_copy(dst=rb_gu, src=gu_b.select(dim=0, index=e).reshape((1, GU)))
        if dn_b is not None:
            rb_dn = alloc((1, H_shard), dtype=dn_b.dtype, buffer=nl.sbuf, name=f"rb_dn_s{slot}_e{e}")
            nisa.dma_copy(dst=rb_dn, src=dn_b.select(dim=0, index=e).reshape((1, dn_b.shape[-1]))
                          .slice(dim=1, start=h_base, end=h_base + H_shard))
        return w_gu, w_dn, r_gu, r_dn, rb_gu, rb_dn

    ones_row = alloc((1, T), dtype=nl.float32, buffer=nl.sbuf, name="wm_ones")
    nisa.memset(dst=ones_row, value=1.0)

    def _bcast_rows(e, tag, rows, C):
        """[1, C] SBUF rows -> list of [T, C] fp32 SBUF tiles (ones [1, T] stationary, row moving)."""
        outs = []
        for r_i, row in enumerate(rows):
            if row is None:
                outs.append(None); continue
            if row.dtype != nl.float32:
                rf = alloc((1, C), dtype=nl.float32, buffer=nl.sbuf, name=f"bc_{tag}{r_i}_f_e{e}")
                nisa.tensor_copy(dst=rf, src=row)
                row = rf
            dst = alloc((T, C), dtype=nl.float32, buffer=nl.sbuf, name=f"bc_{tag}{r_i}_e{e}")
            for c in TiledRange(C, PSUM_FMAX):
                ps = nl.ndarray((H0, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum, name=f"wm_e{e}_bc_{tag}{r_i}_{c.index}")
                nisa.nc_matmul(dst=ps[0:T, 0:c.size], stationary=ones_row, moving=row[:, nl.ds(c.start_offset, c.size)])
                nisa.tensor_copy(dst=dst[:, nl.ds(c.start_offset, c.size)], src=ps[0:T, 0:c.size])
            outs.append(dst)
        return outs

    loaded = {}
    for e in range(min(NBUF, E)):
        loaded[e] = _load_expert(e, e % NBUF)

    def _gate_up_partial(e, bufs):
        """Stage A: this core's partial gate/up [T, 2I] (H-half contraction, dequant, bias on core 0)."""
        w_gu, w_dn, r_gu, r_dn, rb_gu, rb_dn = bufs
        s_gu, b_gu = _bcast_rows(e, "gu", [r_gu, rb_gu if sid == 0 else None], GU)
        gu_sb = alloc((T, GU), dtype=nl.float32, buffer=nl.sbuf, name=f"gu_sb_e{e}")
        gu_chunks = list(TiledRange(GU, PSUM_FMAX))
        gu_ps = [nl.ndarray((H0, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum, name=f"wm_e{e}_gu_ps_{c.index}")
                 for c in gu_chunks]
        for k in range(H1_shard):
            for c in gu_chunks:
                nisa.nc_matmul(dst=gu_ps[c.index][0:T, 0:c.size],
                               stationary=hidden.select(dim=hidden_h1_dim, index=k),
                               moving=w_gu[:, k, nl.ds(c.start_offset, c.size)])
        for c in gu_chunks:
            dst = gu_sb[:, nl.ds(c.start_offset, c.size)]
            nisa.tensor_tensor(dst=dst, data1=gu_ps[c.index][0:T, 0:c.size],
                               data2=s_gu[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
            if b_gu is not None and sid == 0:
                nisa.tensor_tensor(dst=dst, data1=dst, data2=b_gu[:, nl.ds(c.start_offset, c.size)], op=nl.add)
        recv = None
        if n_prg > 1:
            recv = alloc((T, GU), dtype=nl.float32, buffer=nl.sbuf, name=f"gu_recv_e{e}")
            nisa.sendrecv(src=gu_sb, dst=recv, send_to_rank=1 - sid, recv_from_rank=1 - sid, pipe_id=e % 2)
        return gu_sb, recv

    def _finish(e, bufs, gu_sb, recv):
        """Stage B: cross-core add, SwiGLU, transpose, down projection, affinity-weighted accumulate."""
        w_gu, w_dn, r_gu, r_dn, rb_gu, rb_dn = bufs
        s_dn, b_dn = _bcast_rows(e, "dn", [r_dn, rb_dn], H_shard)
        if recv is not None:
            nisa.tensor_tensor(dst=gu_sb, data1=gu_sb, data2=recv, op=nl.add)
        gate = gu_sb[:, 0:I]
        up = gu_sb[:, nl.ds(I, I)]
        if params.gate_clamp_upper_limit is not None:
            nisa.tensor_scalar(dst=gate, data=gate, op0=nl.minimum, operand0=params.gate_clamp_upper_limit)
        if params.gate_clamp_lower_limit is not None:
            nisa.tensor_scalar(dst=gate, data=gate, op0=nl.maximum, operand0=params.gate_clamp_lower_limit)
        nisa.activation(dst=gate, op=get_nl_act_fn_from_type(params.activation_fn), data=gate, scale=1.0)
        if params.up_clamp_upper_limit is not None or params.up_clamp_lower_limit is not None:
            hi = params.up_clamp_upper_limit
            lo = params.up_clamp_lower_limit
            if hi is not None and lo is not None:
                nisa.tensor_scalar(dst=up, data=up, op0=nl.minimum, operand0=hi, op1=nl.maximum, operand1=lo)
            elif hi is not None:
                nisa.tensor_scalar(dst=up, data=up, op0=nl.minimum, operand0=hi)
            else:
                nisa.tensor_scalar(dst=up, data=up, op0=nl.maximum, operand0=lo)
        act = alloc((T, I), dtype=io_dtype, buffer=nl.sbuf, name=f"act_e{e}")
        nisa.tensor_tensor(dst=act, data1=gate, data2=up, op=nl.multiply)
        act_T = alloc((H0, I1, T), dtype=io_dtype, buffer=nl.sbuf, name=f"act_T_e{e}")
        for i in range(I1):
            tp = nl.ndarray((H0, T), dtype=io_dtype, buffer=nl.psum, name=f"wm_e{e}_act_tp_{i}")
            nisa.nc_transpose(dst=tp, data=act[:, nl.ds(i * H0, H0)])
            nisa.tensor_copy(dst=act_T[:, i, :], src=tp)
        a_e = aff_sb[0:T, nl.ds(e, 1)]
        dn_chunks = list(TiledRange(H_shard, PSUM_FMAX))
        dn_ps = [nl.ndarray((H0, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum, name=f"wm_e{e}_dn_ps_{c.index}")
                 for c in dn_chunks]
        for k in range(I1):
            for c in dn_chunks:
                nisa.nc_matmul(dst=dn_ps[c.index][0:T, 0:c.size], stationary=act_T[:, k, :],
                               moving=w_dn[:, k, nl.ds(c.start_offset, c.size)])
        for c in dn_chunks:
            y = alloc((T, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf, name=f"dn_y_e{e}_{c.index}")
            nisa.tensor_tensor(dst=y[:, 0:c.size], data1=dn_ps[c.index][0:T, 0:c.size],
                               data2=s_dn[:, nl.ds(c.start_offset, c.size)], op=nl.multiply)
            if b_dn is not None:
                nisa.tensor_tensor(dst=y[:, 0:c.size], data1=y[:, 0:c.size],
                                   data2=b_dn[:, nl.ds(c.start_offset, c.size)], op=nl.add)
            nisa.scalar_tensor_tensor(dst=acc[:, nl.ds(c.start_offset, c.size)], data=y[:, 0:c.size],
                                      op0=nl.multiply, operand0=a_e, op1=nl.add,
                                      operand1=acc[:, nl.ds(c.start_offset, c.size)])

    # Software pipeline: stage A of expert e+1 is issued before stage B of expert e, so the gate/up
    # matmuls of the next expert run while this expert waits for the cross-core exchange.
    pending = None
    for e in range(E):
        sbm.set_name_prefix(f"wm_e{e}_")
        bufs = loaded.pop(e)
        part = _gate_up_partial(e, bufs)
        if e + NBUF < E:
            loaded[e + NBUF] = _load_expert(e + NBUF, (e + NBUF) % NBUF)
        if pending is not None:
            _finish(*pending)
        pending = (e, bufs) + part
    _finish(*pending)

    out_sb = alloc((T, H_shard), dtype=output.dtype, buffer=nl.sbuf, name="wm_out")
    nisa.tensor_copy(dst=out_sb, src=acc)
    nisa.dma_copy(dst=output[0:T, nl.ds(h_base, H_shard)], src=out_sb)
    sbm.close_scope()
    return output
