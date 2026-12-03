# SPDX-License-Identifier: Apache-2.0
"""Building blocks shared by the layer and drafter megakernels.

Plain Python helpers traced inside a `@nki.jit` body: none of them is a kernel
on its own. Every helper is written for the two physical cores of a logical
NeuronCore (LNC=2): a helper either takes the row/column range the calling core
owns, or says in its docstring that it runs on both cores unchanged.

Numerics mirror the shipped per-op kernels (`blockquant`, `hc_in`, `hc_attn_out`,
`sparse_attn`), which were validated token for token against the checkpoint's
reference: the values written to the KV caches round-trip through `_qdq_fp8`
(FP8_PEAK = 224), the quantized GEMMs stage their inputs through the same round
trip and multiply bf16 weights on the tensor engine (`mk_gemm`), fp32 PSUM
accumulation, bf16 roundings at the same points as the torch path.

Ported from the Trainium3 megakernels; the one helper that needed the trn3
tensor engine -- `attn_token_body_ti`, which selects keys through tensor
indirection (`.indirect`, NeuronCore-v4 only) -- is not here, so every attention
runs `attn_token_body`, the per-token gather + PE-transpose path.
"""

import nki.isa as nisa
import nki.language as nl

from ...blockquant import (  # noqa: F401 - re-exported for the megakernels
    BLK,
    PT,
    _gemm,
    _qdq_fp8,
    _stage_rows,
)

#: `rms_norm_eps`, `hc_sinkhorn_iters`, `hc_eps` -- the config's.
NORM_EPS = 1e-20
SINKHORN_ITERS = 20
HC_EPS = 1e-06
#: RoPE: adjacent element pairs over the last `ROPE_DIM` columns of a head.
ROPE_DIM = 64
ROPE_HALF = ROPE_DIM // 2
#: `sparse_attn`'s empty-slot bias and the slot-tile width it gathers in.
NEG_BOUND = -1.0e30
KTILE = 128
#: A psum bank: 512 fp32 per partition.
PSUM_FP32 = 512


def cdiv(n, d):
    return (n + d - 1) // d


def pad_to(n, m):
    return cdiv(n, m) * m


def tiles_of(rows, pid, cores=2):
    """`(r0, nr)` for the 128-row tiles of `rows` that core `pid` owns (tile `i`
    to core `i % cores`). The partial last tile goes to its owner like any other.
    """
    out = []
    for i in range(cdiv(rows, PT)):
        if i % cores == pid:
            r0 = i * PT
            out.append((r0, min(PT, rows - r0)))
    return out


def rsqrt_newton(m):
    """`1 / sqrt(m)` with one Newton step, as `kernels.rmsnorm` does it."""
    y = nl.rsqrt(m)
    corr = nl.add(nl.multiply(nl.multiply(m, nl.multiply(y, y)), -0.5), 1.5)
    return nl.multiply(y, corr)


def sum_squares(dst, src, nr, width, chunk):
    """`dst[0:nr] = sum(src[0:nr, 0:width]^2)` in fp32 on the scalar engine."""
    junk = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
    nchunks = width // chunk
    for c in range(nchunks):
        last = c == nchunks - 1
        nisa.activation(
            dst=junk[0:nr, 0:chunk],
            op=nl.square,
            data=src[0:nr, c * chunk : (c + 1) * chunk],
            reduce_op=nl.add,
            reduce_cmd=nisa.reduce_cmd.reset_reduce if c == 0 else nisa.reduce_cmd.reduce,
            reduce_res=dst[0:nr, 0:1] if last else None,
        )


def bcast_row(hbm_row, n, nr, dtype=nl.float32):
    """`hbm_row[0:1, 0:n]` broadcast to `nr` partitions as an SBUF tile."""
    return nl.broadcast_to(nl.load(hbm_row[0:1, 0:n], dtype=dtype), (nr, n))


# --------------------------------------------------------------------------- hyper-connections


def sinkhorn(t2, nr, hc):
    """`softmax(rows) + eps`, then the 20 alternating normalizations of `kernels.hc_in`."""

    # Each normalization is a few whole-matrix instructions (`[nr, hc, hc]` views,
    # the per-row / per-column reciprocals broadcast), the same arithmetic per
    # element as one instruction a row of the matrix.
    def m3(t):
        return t[0:nr, :].reshape_dim(1, (hc, hc))

    def rowsum_div(src, dst):
        s = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s[0:nr, :], data=m3(src), op=nl.add, axis=2)
        # `nl.reciprocal` is this activation; writing its result in place saves a copy
        # 1 / (s + eps): the eps add is the activation's own bias
        r = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=r[0:nr, :], op=nl.reciprocal, data=s[0:nr, :], bias=HC_EPS)
        nisa.tensor_tensor(dst=m3(dst), data1=m3(src),
                           data2=r[0:nr, :].expand_dim(2).broadcast(2, hc), op=nl.multiply)

    def colsum_div(src, dst):
        # column sums as one reduce over the transposed view
        s = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s[0:nr, :], data=m3(src).permute((0, 2, 1)), op=nl.add, axis=2)
        d = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=d[0:nr, :], op=nl.reciprocal, data=s[0:nr, :], bias=HC_EPS)
        nisa.tensor_tensor(dst=m3(dst), data1=m3(src),
                           data2=d[0:nr, :].expand_dim(1).broadcast(1, hc), op=nl.multiply)

    a = nl.ndarray((PT, hc * hc), dtype=nl.float32, buffer=nl.sbuf)
    b = nl.ndarray((PT, hc * hc), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(hc):
        lo, hi = i * hc, (i + 1) * hc
        mx = nl.max(t2[0:nr, lo:hi], axis=1, keepdims=True)
        e = nl.exp(nl.subtract(t2[0:nr, lo:hi], nl.broadcast_to(mx, (nr, hc))))
        s = nl.sum(e, axis=1, keepdims=True)
        nisa.tensor_scalar(
            dst=a[0:nr, lo:hi], data=e,
            op0=nl.multiply, operand0=nl.reciprocal(s), op1=nl.add, operand1=HC_EPS,
        )
    colsum_div(a, b)
    for _ in range(SINKHORN_ITERS - 1):
        rowsum_div(b, a)
        colsum_div(a, b)
    return b


def hc_in_tile(r0, nr, x2, pre_mix, fnT, base, scale, norm_w, hc, dim, mix,
               normed, pre, post, comb, sq_chunk=1024, out_chunk=1024, part="all",
               defer_comb=False):
    """One 128-row tile of the hyper-connection sublayer-in (`kernels.hc_in`).

    Reads `x2[r0:r0+nr]` (`[T, hc*dim]` bf16 HBM) and `pre_mix`, writes
    `normed[r0:r0+nr]` (bf16) and the fp32 coefficients `pre`/`post`/`comb`.
    `fnT` is the resident `(PT, nk, mix)` fp32 SBUF copy of `fn.T`. The two
    halves are independent: `part="mix"` computes only the coefficients (`fnT`,
    `pre`, `post`, `comb`), `part="norm"` only `normed` (from `pre_mix`).
    """
    do_mix = part in ("all", "mix")
    do_norm = part in ("all", "norm")
    if part == "norm" and HC_NORM_PACK and _seg_split(nr, dim) >= 2:
        _hc_norm_packed(r0, nr, x2, pre_mix, norm_w, hc, dim, normed, sq_chunk)
        return None
    xg = []
    for g in range(hc):
        xg.append(nl.ndarray((PT, dim), dtype=nl.bfloat16, buffer=nl.sbuf))
    for g in range(hc):
        nisa.dma_copy(dst=xg[g][0:nr, :], src=x2[r0 : r0 + nr, g * dim : (g + 1) * dim])
    fin = None
    if do_mix:
        fin = _hc_mix(r0, nr, xg, fnT, base, scale, hc, dim, mix, pre, post, comb, sq_chunk,
                      defer_comb, x2=x2)
    if do_norm:
        _hc_norm(r0, nr, xg, pre_mix, norm_w, hc, dim, normed, sq_chunk, out_chunk)
    # `defer_comb`: the caller runs the sinkhorn + `comb` store later with this
    return fin


#: `hc_in_tile(part="norm")` for few rows spreads each row over the partitions.
HC_NORM_PACK = True
#: Small latency-critical DMAs: hardware DGE on the Activation queue (the Sync
#: queue sits behind the GEMM weight prefetches' buffer waits).
ACT_Q = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _hc_norm_packed(r0, nr, x2, pre_mix, norm_w, hc, dim, normed, sq_chunk):
    """`_hc_norm` for a few rows, the same arithmetic per element: each row's `dim`
    columns split into `S` segments of `W`, one a partition (`t*S + s` when
    `nr <= S`, else `s*nr + t`; one DMA a row or a segment). Only the sum of
    squares runs on the row layout (its fp32 order is the reference's), from a
    copy of the bf16 sum bounced through HBM."""
    width = hc * dim
    S = _seg_split(nr, dim)
    W = dim // S
    P = nr * S
    rowm = nr <= S
    inv_dim = 1.0 / dim
    ostride = normed.shape[1]

    def _dq(hw=True, **kw):
        # hardware DGE on the Activation queue only for plain (multi-partition,
        # no broadcast) patterns
        # (the narrow-segment patterns of a few rows do not lower to it: software
        # DGE then, also off Sync)
        if hw and nr > 1 and W >= 512:
            nisa.dma_copy(**kw, **ACT_Q)
        else:
            nisa.dma_copy(**kw, dge_mode=nisa.dge_mode.swdge)

    def ld_rows(dst, hbm, rstride, off, inner, n_inner):
        """packed `dst[P, ...]` <- per-row data `hbm[r0 + t, off + ...]` (`inner` the
        AP of one segment; `n_inner` its element count a segment)."""
        if rowm:
            for t in range(nr):
                _dq(dst=dst[t * S : (t + 1) * S],
                              src=hbm.ap(pattern=[[W, S]] + inner, offset=(r0 + t) * rstride + off))
        else:
            for sg in range(S):
                _dq(hw=nr > 1, dst=dst[sg * nr : (sg + 1) * nr],
                              src=hbm.ap(pattern=[[rstride, nr]] + inner,
                                         offset=r0 * rstride + off + sg * W))

    def ld_scal(dst, hbm, n):
        """packed `dst[P, n]` <- row `t`'s scalars `hbm[r0 + t, 0:n]`."""
        if rowm:
            for t in range(nr):
                _dq(hw=False, dst=dst[t * S : (t + 1) * S, :],
                              src=hbm.ap(pattern=[[0, S], [1, n]], offset=(r0 + t) * n))
        else:
            for sg in range(S):
                _dq(hw=nr > 1, dst=dst[sg * nr : (sg + 1) * nr, :], src=hbm[r0 : r0 + nr, 0:n])

    def st_rows(hbm, rbase, rstride, src):
        """per-row `hbm[rbase + t, 0:dim]` <- packed `src[P, W]`."""
        if rowm:
            for t in range(nr):
                _dq(dst=hbm.ap(pattern=[[W, S], [1, W]], offset=(rbase + t) * rstride),
                              src=src[t * S : (t + 1) * S, :])
        else:
            for sg in range(S):
                _dq(hw=nr > 1, dst=hbm[rbase : rbase + nr, sg * W : (sg + 1) * W],
                              src=src[sg * nr : (sg + 1) * nr, :])

    xp = nl.ndarray((PT, hc, W), dtype=nl.bfloat16, buffer=nl.sbuf)
    ld_rows(xp, x2, width, 0, [[dim, hc], [1, W]], hc * W)
    pm = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    ld_scal(pm, pre_mix, hc)
    wv = nl.ndarray((PT, W), dtype=nl.float32, buffer=nl.sbuf)
    if rowm:
        for t in range(nr):
            _dq(dst=wv[t * S : (t + 1) * S, :],
                          src=norm_w.ap(pattern=[[W, S], [1, W]], offset=0))
    else:
        for sg in range(S):
            _dq(hw=False, dst=wv[sg * nr : (sg + 1) * nr, :],
                          src=norm_w.ap(pattern=[[0, nr], [1, W]], offset=sg * W))

    acc = nl.ndarray((PT, W), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=acc[0:P, :], data=xp[0:P, 0, :], op0=nl.multiply,
        operand0=pm[0:P, 0:1], engine=nisa.engine.vector,
    )
    for g in range(1, hc):
        nisa.scalar_tensor_tensor(
            dst=acc[0:P, :], data=xp[0:P, g, :], op0=nl.multiply,
            operand0=pm[0:P, g : g + 1], op1=nl.add, operand1=acc[0:P, :],
        )
    y16 = nl.ndarray((PT, W), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y16[0:P, :], src=acc[0:P, :])

    # the sum of squares on the row layout
    yh = nl.ndarray((nr, dim), dtype=nl.bfloat16, buffer=nl.private_hbm)
    st_rows(yh, 0, dim, y16)
    yr = nl.ndarray((PT, dim), dtype=nl.bfloat16, buffer=nl.sbuf)
    _dq(hw=nr > 1, dst=yr[0:nr, :], src=yh[0:nr, 0:dim])
    ss2 = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    sum_squares(ss2, yr, nr, dim, sq_chunk)
    rstd = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    rstd[0:nr, :] = rsqrt_newton(nl.add(nl.multiply(ss2[0:nr, 0:1], inv_dim), NORM_EPS))
    rh = nl.ndarray((nr, 1), dtype=nl.float32, buffer=nl.private_hbm)
    _dq(hw=False, dst=rh[0:nr, 0:1], src=rstd[0:nr, :])
    rp = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    if rowm:
        for t in range(nr):
            _dq(hw=False, dst=rp[t * S : (t + 1) * S, :],
                          src=rh.ap(pattern=[[0, S], [1, 1]], offset=t))
    else:
        for sg in range(S):
            _dq(hw=False, dst=rp[sg * nr : (sg + 1) * nr, :], src=rh[0:nr, 0:1])

    yv = nl.ndarray((PT, W), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=yv[0:P, :], op=nl.copy, data=y16[0:P, :], scale=rp[0:P, 0:1])
    nisa.tensor_tensor(dst=yv[0:P, :], data1=yv[0:P, :], data2=wv[0:P, :], op=nl.multiply)
    o16 = nl.ndarray((PT, W), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o16[0:P, :], src=yv[0:P, :])
    st_rows(normed, r0, ostride, o16)


def _hc_norm(r0, nr, xg, pre_mix, norm_w, hc, dim, normed, sq_chunk, out_chunk):
    """`hc_in_tile`'s `normed` half: the `pre_mix`-weighted sum of the streams, RMSNorm."""
    inv_dim = 1.0 / dim
    pm = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pm[0:nr, :], src=pre_mix[r0 : r0 + nr, 0:hc])

    acc = nl.ndarray((PT, dim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=acc[0:nr, :], data=xg[0][0:nr, :], op0=nl.multiply,
        operand0=pm[0:nr, 0:1], engine=nisa.engine.vector,
    )
    for g in range(1, hc):
        nisa.scalar_tensor_tensor(
            dst=acc[0:nr, :], data=xg[g][0:nr, :], op0=nl.multiply,
            operand0=pm[0:nr, g : g + 1], op1=nl.add, operand1=acc[0:nr, :],
        )
    y16 = nl.ndarray((PT, dim), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y16[0:nr, :], src=acc[0:nr, :])

    ss2 = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    sum_squares(ss2, y16, nr, dim, sq_chunk)
    rstd = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    rstd[0:nr, :] = rsqrt_newton(nl.add(nl.multiply(ss2[0:nr, 0:1], inv_dim), NORM_EPS))
    for c in range(dim // out_chunk):
        lo, hi = c * out_chunk, (c + 1) * out_chunk
        wj = bcast_row(norm_w[0:1, lo:hi], out_chunk, nr)
        yv = nl.ndarray((PT, out_chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=yv[0:nr, :], op=nl.copy, data=y16[0:nr, lo:hi], scale=rstd[0:nr, 0:1])
        nisa.tensor_tensor(dst=yv[0:nr, :], data1=yv[0:nr, :], data2=wj, op=nl.multiply)
        o16 = nl.ndarray((PT, out_chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o16[0:nr, :], src=yv[0:nr, :])
        nisa.dma_copy(dst=normed[r0 : r0 + nr, lo:hi], src=o16[0:nr, :])


#: `_hc_mix` transposes few rows' k-tiles packed on partitions (`_hc_mix_xT`).
HC_PACK = False


def _hc_pack_cb(nr, nkt):
    """k-tiles a packed transpose block takes for `nr` rows (`nr * cb <= 128`, `cb`
    divides `nkt`), or 0 when packing does not pay."""
    if not HC_PACK:
        return 0
    best = 0
    for cb in range(1, nkt + 1):
        if nkt % cb == 0 and nr * cb <= PT:
            best = cb
    return best if best >= 2 else 0


def _hc_mix_xT(x2, r0, nr, width):
    """`xT[p, kb, m] = x2[r0 + m, kb*128 + p]` (fp32 SBUF) for a few rows: each row's
    k-tiles go on their own partitions (`cb` a block, `nr * cb <= 128`), so one
    transpose a block of `cb` k-tiles replaces `cb` row transposes."""
    nkt = width // PT
    cb = _hc_pack_cb(nr, nkt)
    nb = nkt // cb
    npk = nr * cb
    # pk[m*cb + cl, b, :] = x2[r0 + m, (b*cb + cl)*128 : +128]: one DMA a row
    pk = nl.ndarray((PT, nb, PT), dtype=nl.bfloat16, buffer=nl.sbuf)
    for m in range(nr):
        nisa.dma_copy(dst=pk[m * cb : (m + 1) * cb, :, :],
                      src=x2.ap(pattern=[[PT, cb], [cb * PT, nb], [1, PT]],
                                offset=(r0 + m) * x2.shape[1]))
    xT = nl.ndarray((PT, nkt, nr), dtype=nl.float32, buffer=nl.sbuf)
    # blocks a PSUM bank (2 KiB of bf16 a partition)
    bpb = max(1, min(nb, 1024 // npk))
    for b0 in range(0, nb, bpb):
        nbc = min(bpb, nb - b0)
        tps = nl.ndarray((PT, bpb, npk), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(nbc):
            nisa.nc_transpose(dst=tps[0:PT, j, 0:npk], data=pk[0:npk, b0 + j, :])
        # tps[p, j, m*cb + cl] -> xT[p, (b0+j)*cb + cl, m]
        for j in range(nbc):
            b = b0 + j
            nisa.tensor_copy(dst=xT[0:PT, b * cb : (b + 1) * cb, 0:nr],
                             src=tps[0:PT, j, 0:npk].reshape_dim(1, (nr, cb)).permute((0, 2, 1)))
    return xT


def _hc_mix(r0, nr, xg, fnT, base, scale, hc, dim, mix, pre, post, comb, sq_chunk,
            defer_comb=False, x2=None):
    """`hc_in_tile`'s coefficient half: `x @ fn.T` scaled by the stream RMS, `pre`,
    `post`, sinkhorn `comb`."""
    width = hc * dim
    kpg = dim // PT
    inv_width = 1.0 / width
    ss = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    junk = nl.ndarray((PT, sq_chunk), dtype=nl.float32, buffer=nl.sbuf)
    nsq = dim // sq_chunk
    for g in range(hc):
        for c in range(nsq):
            first = g == 0 and c == 0
            last = g == hc - 1 and c == nsq - 1
            nisa.activation(
                dst=junk[0:nr, :], op=nl.square,
                data=xg[g][0:nr, c * sq_chunk : (c + 1) * sq_chunk],
                reduce_op=nl.add,
                reduce_cmd=nisa.reduce_cmd.reset_reduce if first else nisa.reduce_cmd.reduce,
                reduce_res=ss[0:nr, 0:1] if last else None,
            )

    mixp = nl.ndarray((PT, mix), dtype=nl.float32, buffer=nl.psum)
    if x2 is not None and _hc_pack_cb(nr, width // PT):
        # few rows: the k-tiles of every row packed on partitions, a block a transpose
        xTp = _hc_mix_xT(x2, r0, nr, width)
        for kb in range(width // PT):
            nisa.nc_matmul(dst=mixp[0:nr, 0:mix], stationary=xTp[0:PT, kb, 0:nr],
                           moving=fnT[0:PT, kb, 0:mix], accumulate=(kb > 0))
    # `tg` k-tiles transposed into one PSUM bank, then widened in one copy
    # (PSUM `nc_transpose` dst stride must be 4-byte aligned, so pad odd `nr` to even)
    nr_p = pad_to(nr, 2)
    tg = max(1, min(kpg, 1024 // nr_p))
    for g in range(hc if not (x2 is not None and _hc_pack_cb(nr, width // PT)) else 0):
        for c0 in range(0, kpg, tg):
            nc = min(tg, kpg - c0)
            tps = nl.ndarray((PT, tg, nr_p), dtype=nl.bfloat16, buffer=nl.psum)
            for j in range(nc):
                c = c0 + j
                nisa.nc_transpose(dst=tps[0:PT, j, 0:nr], data=xg[g][0:nr, c * PT : (c + 1) * PT])
            xT = nl.ndarray((PT, tg, nr_p), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xT[0:PT, 0:nc, 0:nr], src=tps[0:PT, 0:nc, 0:nr])
            for j in range(nc):
                kb = g * kpg + c0 + j
                nisa.nc_matmul(
                    dst=mixp[0:nr, 0:mix], stationary=xT[0:PT, j, 0:nr],
                    moving=fnT[0:PT, kb, 0:mix], accumulate=(kb > 0),
                )

    rs = rsqrt_newton(nl.add(nl.multiply(ss[0:nr, 0:1], inv_width), NORM_EPS))
    mixv = nl.ndarray((PT, mix), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mixv[0:nr, :], data=mixp[0:nr, :], op0=nl.multiply, operand0=rs)

    s0 = bcast_row(scale[0:1, 0:1], 1, nr)
    s1 = bcast_row(scale[0:1, 1:2], 1, nr)
    s2 = bcast_row(scale[0:1, 2:3], 1, nr)
    b0 = bcast_row(base[0:1, 0:hc], hc, nr)
    b1 = bcast_row(base[0:1, hc : 2 * hc], hc, nr)
    b2 = bcast_row(base[0:1, 2 * hc : 2 * hc + hc * hc], hc * hc, nr)

    t0 = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=t0[0:nr, :], data=mixv[0:nr, 0:hc], op0=nl.multiply, operand0=s0,
        op1=nl.add, operand1=b0,
    )
    pre_t = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    pre_t[0:nr, :] = nl.add(nl.sigmoid(t0[0:nr, :]), HC_EPS)
    nisa.dma_copy(dst=pre[r0 : r0 + nr, 0:hc], src=pre_t[0:nr, :])

    t1 = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=t1[0:nr, :], data=mixv[0:nr, hc : 2 * hc], op0=nl.multiply, operand0=s1,
        op1=nl.add, operand1=b1,
    )
    post_t = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    post_t[0:nr, :] = nl.multiply(nl.sigmoid(t1[0:nr, :]), 2.0)
    nisa.dma_copy(dst=post[r0 : r0 + nr, 0:hc], src=post_t[0:nr, :])

    t2 = nl.ndarray((PT, hc * hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=t2[0:nr, :], data=mixv[0:nr, 2 * hc : 2 * hc + hc * hc],
        op0=nl.multiply, operand0=s2, op1=nl.add, operand1=b2,
    )

    def finish():
        comb_t = sinkhorn(t2, nr, hc)
        nisa.dma_copy(dst=comb[r0 : r0 + nr, 0 : hc * hc], src=comb_t[0:nr, :])

    if defer_comb:
        return finish
    finish()
    return None


def load_fn_t(fn_t, width, mix):
    """`fn.T` (`[hc*dim, mix]` fp32 HBM) resident as `(PT, nk, mix)` fp32 SBUF."""
    nk = width // PT
    fnT = nl.ndarray((PT, nk, mix), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fnT, src=fn_t.ap(pattern=[[mix, PT], [PT * mix, nk], [1, mix]]),
                  dge_mode=nisa.dge_mode.hwdge)
    return fnT


def hc_out_tile(r0, nr, x_hbm, res_hbm, post_hbm, comb_hbm, y_hbm, hc, dim, chunk=1024,
                x_dtype=nl.float32):
    """One 128-row tile of `hc_post` (`kernels.hc_attn_out`):
    `y[t, j, :] = post[t, j] * x[t, :] + sum_i comb[t, i, j] * res[t, i, :]`.

    `x_hbm` is the sublayer output `[T, dim]` (fp32 or bf16 -- it is widened to fp32
    for the products either way, matching `out.to(x.dtype)` followed by the fp32
    kernel math when `x_dtype` is bf16 and the all-reduced fp32 partial when fp32),
    `res_hbm` the `[T, hc*dim]` bf16 residual stream, `y_hbm` the `[T, hc*dim]` bf16 output.
    """
    post = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=post[0:nr, :], src=post_hbm[r0 : r0 + nr, 0:hc])
    comb = nl.ndarray((PT, hc * hc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=comb[0:nr, :], src=comb_hbm[r0 : r0 + nr, 0 : hc * hc])
    for c in range(dim // chunk):
        col0 = c * chunk
        xg = nl.ndarray((PT, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xg[0:nr, :], src=x_hbm[r0 : r0 + nr, col0 : col0 + chunk])
        rg = nl.ndarray((PT, hc, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
        for i in range(hc):
            nisa.dma_copy(
                dst=rg[0:nr, i, :],
                src=res_hbm[r0 : r0 + nr, i * dim + col0 : i * dim + col0 + chunk],
            )
        og = nl.ndarray((PT, hc, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
        acc = nl.ndarray((PT, hc, chunk), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(hc):
            nisa.tensor_scalar(
                dst=acc[0:nr, j, :], data=rg[0:nr, 0, :], op0=nl.multiply,
                operand0=comb[0:nr, j : j + 1], engine=nisa.engine.scalar,
            )
            for i in range(1, hc):
                col = i * hc + j
                nisa.scalar_tensor_tensor(
                    dst=acc[0:nr, j, :], data=rg[0:nr, i, :], op0=nl.multiply,
                    operand0=comb[0:nr, col : col + 1], op1=nl.add, operand1=acc[0:nr, j, :],
                )
            nisa.scalar_tensor_tensor(
                dst=og[0:nr, j, :], data=xg[0:nr, :], op0=nl.multiply,
                operand0=post[0:nr, j : j + 1], op1=nl.add, operand1=acc[0:nr, j, :],
            )
        for j in range(hc):
            nisa.dma_copy(
                dst=y_hbm[r0 : r0 + nr, j * dim + col0 : j * dim + col0 + chunk],
                src=og[0:nr, j, :],
            )


def _seg_split(rows, n):
    """`S`: the most segments `<= 128 // rows` that divide `n` (so `rows * S` rows of
    `n / S` columns fill the partitions)."""
    s = max(1, PT // rows)
    while n % s:
        s -= 1
    return s


#: `hc_out_dec` lays out rows-major (one DMA a row) when there are fewer rows than segments.
HC_OUT_ROWM = True


def hc_out_dec(T, x_hbm, res_hbm, post_hbm, comb_hbm, y_hbm, hc, dim, pid, cores=2, chunk=1024):
    """`hc_out_tile` for a decode step (`T <= 128` rows), the same arithmetic per
    element, laid out over the partitions: core `pid` takes its `dim / cores`
    columns, split into `S` segments of `W` columns, partition `s * T + t` holding
    row `t`'s segment `s` (with row `t`'s `post` / `comb` scalars; one DMA a
    segment). `x_hbm` is the `[T, dim]` sublayer output (fp32 or bf16; rounded to
    bf16 as it is loaded, as `cast_rows` does), `res_hbm` / `y_hbm` the
    `[T, hc*dim]` bf16 streams."""
    half = dim // cores
    c0 = pid * half
    S = _seg_split(T, half)
    W = half // S
    P = T * S
    nch = cdiv(W, chunk)
    while W % nch:
        nch += 1
    wc = W // nch
    res3 = res_hbm.reshape((T, hc, dim))
    y3 = y_hbm.reshape((T, hc, dim))
    # fewer rows than segments: partition `t * S + s` instead, one DMA a row
    rowm = HC_OUT_ROWM and T < S
    xs = x_hbm.shape[1]
    post = nl.ndarray((PT, hc), dtype=nl.float32, buffer=nl.sbuf)
    comb = nl.ndarray((PT, hc * hc), dtype=nl.float32, buffer=nl.sbuf)
    if rowm:
        for t in range(T):
            nisa.dma_copy(dst=post[t * S : (t + 1) * S, :],
                          src=post_hbm.ap(pattern=[[0, S], [1, hc]], offset=t * hc))
            nisa.dma_copy(dst=comb[t * S : (t + 1) * S, :],
                          src=comb_hbm.ap(pattern=[[0, S], [1, hc * hc]], offset=t * hc * hc))
    else:
        for sg in range(S):
            nisa.dma_copy(dst=post[sg * T : (sg + 1) * T, :], src=post_hbm[0:T, 0:hc])
            nisa.dma_copy(dst=comb[sg * T : (sg + 1) * T, :], src=comb_hbm[0:T, 0 : hc * hc])
    for k in range(nch):
        xg = nl.ndarray((PT, wc), dtype=nl.bfloat16, buffer=nl.sbuf)
        rg = nl.ndarray((PT, hc, wc), dtype=nl.bfloat16, buffer=nl.sbuf)
        if rowm:
            for t in range(T):
                nisa.dma_copy(dst=xg[t * S : (t + 1) * S, :],
                              src=x_hbm.ap(pattern=[[W, S], [1, wc]], offset=t * xs + c0 + k * wc))
                nisa.dma_copy(dst=rg[t * S : (t + 1) * S, :, :],
                              src=res_hbm.ap(pattern=[[W, S], [dim, hc], [1, wc]],
                                             offset=t * hc * dim + c0 + k * wc))
        for sg in range(S if not rowm else 0):
            col0 = c0 + sg * W + k * wc
            nisa.dma_copy(dst=xg[sg * T : (sg + 1) * T, :], src=x_hbm[0:T, col0 : col0 + wc])
            nisa.dma_copy(dst=rg[sg * T : (sg + 1) * T, :, :], src=res3[0:T, 0:hc, col0 : col0 + wc])
        og = nl.ndarray((PT, hc, wc), dtype=nl.bfloat16, buffer=nl.sbuf)
        acc = nl.ndarray((PT, hc, wc), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(hc):
            nisa.tensor_scalar(
                dst=acc[0:P, j, :], data=rg[0:P, 0, :], op0=nl.multiply,
                operand0=comb[0:P, j : j + 1], engine=nisa.engine.scalar,
            )
            for i in range(1, hc):
                col = i * hc + j
                nisa.scalar_tensor_tensor(
                    dst=acc[0:P, j, :], data=rg[0:P, i, :], op0=nl.multiply,
                    operand0=comb[0:P, col : col + 1], op1=nl.add, operand1=acc[0:P, j, :],
                )
            nisa.scalar_tensor_tensor(
                dst=og[0:P, j, :], data=xg[0:P, :], op0=nl.multiply,
                operand0=post[0:P, j : j + 1], op1=nl.add, operand1=acc[0:P, j, :],
            )
        if rowm:
            for t in range(T):
                nisa.dma_copy(dst=y_hbm.ap(pattern=[[W, S], [dim, hc], [1, wc]],
                                           offset=t * hc * dim + c0 + k * wc),
                              src=og[t * S : (t + 1) * S, :, :])
        for sg in range(S if not rowm else 0):
            col0 = c0 + sg * W + k * wc
            nisa.dma_copy(dst=y3[0:T, 0:hc, col0 : col0 + wc], src=og[sg * T : (sg + 1) * T, :, :])


# --------------------------------------------------------------------------- norms, rope, quant


def norm_rows(src_hbm, w_hbm, dst_hbm, tiles, n, qdq, chunk=None):
    """RMSNorm of `src_hbm[r0:r0+nr, 0:n]` (bf16) into `dst_hbm` (bf16) for the given
    row tiles, optionally followed by the fp8 activation round trip (`qdq`).
    """
    chunk = chunk or n
    inv_n = 1.0 / n
    for r0, nr in tiles:
        t = nl.ndarray((PT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[0:nr, :], src=src_hbm[r0 : r0 + nr, 0:n])
        ss = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
        sum_squares(ss, t, nr, n, chunk)
        rstd = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rstd[0:nr, :] = rsqrt_newton(nl.add(nl.multiply(ss[0:nr, 0:1], inv_n), NORM_EPS))
        y16 = nl.ndarray((PT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        if qdq and nr < PT:
            nisa.memset(y16, 0.0)
        for c in range(n // chunk):
            lo, hi = c * chunk, (c + 1) * chunk
            wj = bcast_row(w_hbm[0:1, lo:hi], chunk, nr)
            yv = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=yv[0:nr, :], op=nl.copy, data=t[0:nr, lo:hi], scale=rstd[0:nr, 0:1])
            nisa.tensor_tensor(dst=yv[0:nr, :], data1=yv[0:nr, :], data2=wj, op=nl.multiply)
            nisa.tensor_copy(dst=y16[0:nr, lo:hi], src=yv[0:nr, :])
        if qdq:
            out = _qdq_fp8(y16, PT, n)
            nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, 0:n], src=out[0:nr, :])
        else:
            nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, 0:n], src=y16[0:nr, :])


def load_freqs(freqs_hbm, row_pos_hbm, r0, nr):
    """`(cos, sin)` fp32 `(PT, 32)` tiles for rows `r0..r0+nr`, gathered from the
    `[max_pos, 64]` (cos | sin) table at the rows' absolute positions.
    """
    pos = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
    # software DGE, in the GpSimd queue with the gather that reads it (the Sync queue
    # is held up by the GEMM weight prefetches)
    nisa.dma_copy(dst=pos[0:nr, :], src=row_pos_hbm[r0 : r0 + nr, 0:1],
                  dge_mode=nisa.dge_mode.swdge)
    cs = nl.ndarray((PT, 2 * ROPE_HALF), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=cs[0:nr, :],
        src=freqs_hbm.ap(
            pattern=[[2 * ROPE_HALF, nr], [1, 2 * ROPE_HALF]],
            vector_offset=pos[0:nr, 0:1], indirect_dim=0,
        ),
    )
    return cs[0:nr, 0:ROPE_HALF], cs[0:nr, ROPE_HALF : 2 * ROPE_HALF]


def rope_inplace(tile, nr, col0, cos, sin, inverse):
    """Rotate the `ROPE_DIM` columns at `col0` of the bf16 SBUF `tile` in place,
    adjacent pairs as complex numbers (`model.apply_rotary_emb`). `cos`/`sin` are
    `(nr, 32)` fp32. All four products are formed before either half is written
    back, because `a`/`b` are stride-2 views of the columns being rewritten.
    """
    seg = tile[0:nr, col0 : col0 + ROPE_DIM].reshape((nr, ROPE_HALF, 2))
    a = seg[0:nr, 0:ROPE_HALF, 0]
    b = seg[0:nr, 0:ROPE_HALF, 1]

    def mulf(x, z):
        r = nl.ndarray((PT, ROPE_HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r[0:nr, :], data1=x, data2=z, op=nl.multiply)
        return r

    ac = mulf(a, cos)
    bs = mulf(b, sin)
    as_ = mulf(a, sin)
    bc = mulf(b, cos)
    o = nl.ndarray((PT, ROPE_HALF, 2), dtype=nl.bfloat16, buffer=nl.sbuf)
    if inverse:
        nisa.tensor_tensor(dst=o[0:nr, :, 0], data1=ac[0:nr, :], data2=bs[0:nr, :], op=nl.add)
        nisa.tensor_tensor(dst=o[0:nr, :, 1], data1=bc[0:nr, :], data2=as_[0:nr, :], op=nl.subtract)
    else:
        nisa.tensor_tensor(dst=o[0:nr, :, 0], data1=ac[0:nr, :], data2=bs[0:nr, :], op=nl.subtract)
        nisa.tensor_tensor(dst=o[0:nr, :, 1], data1=as_[0:nr, :], data2=bc[0:nr, :], op=nl.add)
    nisa.tensor_copy(dst=tile[0:nr, col0 : col0 + ROPE_DIM], src=o[0:nr].reshape((nr, ROPE_DIM)))


def rope_heads(tile, nr, nheads, head, cos, sin, inverse):
    """`rope_inplace` of every head's trailing `ROPE_DIM` columns at once: the same
    products and sums, as `[nr, nheads, 32]` views (`cos`/`sin` broadcast over the
    heads)."""
    seg = tile[0:nr, 0 : nheads * head].reshape_dim(1, (nheads, head))
    seg = seg[0:nr, 0:nheads, head - ROPE_DIM : head]
    seg4 = seg.reshape_dim(2, (ROPE_HALF, 2))
    a = seg4[0:nr, 0:nheads, 0:ROPE_HALF, 0]
    b = seg4[0:nr, 0:nheads, 0:ROPE_HALF, 1]
    cb = cos.expand_dim(1).broadcast(1, nheads)
    sb = sin.expand_dim(1).broadcast(1, nheads)

    def mulf(x, z):
        r = nl.ndarray((PT, nheads, ROPE_HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r[0:nr], data1=x, data2=z, op=nl.multiply)
        return r

    ac = mulf(a, cb)
    bs = mulf(b, sb)
    as_ = mulf(a, sb)
    bc = mulf(b, cb)
    o = nl.ndarray((PT, nheads, ROPE_HALF, 2), dtype=nl.bfloat16, buffer=nl.sbuf)
    if inverse:
        nisa.tensor_tensor(dst=o[0:nr, :, :, 0], data1=ac[0:nr], data2=bs[0:nr], op=nl.add)
        nisa.tensor_tensor(dst=o[0:nr, :, :, 1], data1=bc[0:nr], data2=as_[0:nr], op=nl.subtract)
    else:
        nisa.tensor_tensor(dst=o[0:nr, :, :, 0], data1=ac[0:nr], data2=bs[0:nr], op=nl.subtract)
        nisa.tensor_tensor(dst=o[0:nr, :, :, 1], data1=as_[0:nr], data2=bc[0:nr], op=nl.add)
    nisa.tensor_copy(dst=seg, src=o[0:nr].reshape((nr, nheads, ROPE_DIM)))


def rope_rows(src_hbm, dst_hbm, tiles, width, head, nheads, freqs_hbm, row_pos_hbm,
              inverse, qdq=False, cs=None):
    """Rope the last `ROPE_DIM` columns of each of `nheads` heads of width `head`
    in `src_hbm[rows, width]` (bf16), optionally fp8-round-trip the rows, and write
    `dst_hbm`. `src_hbm` and `dst_hbm` may be the same tensor.

    `qdq` is False, True (`_qdq_fp8`, the GEMM-input round trip) or a function
    `(tile, rows, width) -> tile` (the reference-exact `mk_compress.fp8_qdq_exact_tile`
    the KV-cache writes use). `cs`, when given, is `load_freqs` of the one tile
    `(0, nr)` loaded ahead (decode).
    """
    for r0, nr in tiles:
        t = nl.ndarray((PT, width), dtype=nl.bfloat16, buffer=nl.sbuf)
        if qdq and nr < PT:
            nisa.memset(t, 0.0)
        nisa.dma_copy(dst=t[0:nr, :], src=src_hbm[r0 : r0 + nr, 0:width])
        if cs is not None:
            assert r0 == 0, "preloaded freqs cover the first row tile only"
            cos, sin = cs[0][0:nr, :], cs[1][0:nr, :]
        else:
            cos, sin = load_freqs(freqs_hbm, row_pos_hbm, r0, nr)
        if nheads > 1:
            rope_heads(t, nr, nheads, head, cos, sin, inverse)
        else:
            rope_inplace(t, nr, head - ROPE_DIM, cos, sin, inverse)
        if qdq is True:
            t = _qdq_fp8(t, PT, width)
        elif qdq:
            t = qdq(t, nr, width)
        nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, 0:width], src=t[0:nr, :])


# --------------------------------------------------------------------------- GEMMs (fp32 router)


def gemm_fp32(x_hbm, w_t_hbm, out_hbm, tiles, k, n, c0=0, c1=None):
    """`out[rows, c0:c1] = x[rows, k] (bf16) @ w_t[k, c0:c1] (fp32)` with **fp32
    operands** on the tensor engine (the router's `matmul(x.float(), w.float().t())`).
    `w_t` (`[k, n]`) is staged resident as `(PT, k//PT, c1 - c0)`; `c1 - c0 <= 512`.
    """
    c1 = n if c1 is None else c1
    nw = c1 - c0
    nk = k // PT
    wT = nl.ndarray((PT, nk, nw), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wT, src=w_t_hbm.ap(pattern=[[n, PT], [PT * n, nk], [1, nw]], offset=c0))
    for r0, nr in tiles:
        x = nl.ndarray((PT, k), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x[0:nr, :], src=x_hbm[r0 : r0 + nr, 0:k])
        acc = nl.ndarray((PT, nw), dtype=nl.float32, buffer=nl.psum)
        # `tg` k-tiles transposed into one PSUM bank, then widened in one copy
        nr_p = pad_to(nr, 2)
        tg = max(1, min(nk, 1024 // nr_p))
        for k0 in range(0, nk, tg):
            nc = min(tg, nk - k0)
            tps = nl.ndarray((PT, tg, nr_p), dtype=nl.bfloat16, buffer=nl.psum)
            for j in range(nc):
                kb = k0 + j
                nisa.nc_transpose(dst=tps[0:PT, j, 0:nr], data=x[0:nr, kb * PT : (kb + 1) * PT])
            xT = nl.ndarray((PT, tg, nr_p), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xT[0:PT, 0:nc, 0:nr], src=tps[0:PT, 0:nc, 0:nr])
            for j in range(nc):
                kb = k0 + j
                nisa.nc_matmul(dst=acc[0:nr, 0:nw], stationary=xT[0:PT, j, 0:nr],
                               moving=wT[0:PT, kb, 0:nw], accumulate=(kb > 0))
        o = nl.ndarray((PT, nw), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o[0:nr, :], src=acc[0:nr, :])
        nisa.dma_copy(dst=out_hbm[r0 : r0 + nr, c0:c1], src=o[0:nr, :])


# --------------------------------------------------------------------------- gathers / scatters


def scatter_rows(src_hbm, slots_hbm, cache_hbm, tiles, n):
    """`cache[slots[r]] = src[r]` for the rows of `tiles` (bf16, `n` columns)."""
    for r0, nr in tiles:
        t = nl.ndarray((PT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[0:nr, :], src=src_hbm[r0 : r0 + nr, 0:n])
        ix = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ix[0:nr, :], src=slots_hbm[r0 : r0 + nr, 0:1])
        nisa.dma_copy(
            dst=cache_hbm.ap(pattern=[[n, nr], [1, n]], vector_offset=ix[0:nr, 0:1], indirect_dim=0),
            src=t[0:nr, :],
        )


def gather_rows(cache_hbm, slots_hbm, dst_hbm, tiles, n, dtype=nl.bfloat16):
    """`dst[r] = cache[slots[r]]` for the rows of `tiles` (`n` columns)."""
    for r0, nr in tiles:
        ix = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ix[0:nr, :], src=slots_hbm[r0 : r0 + nr, 0:1])
        t = nl.ndarray((PT, n), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=t[0:nr, :],
            src=cache_hbm.ap(pattern=[[n, nr], [1, n]], vector_offset=ix[0:nr, 0:1], indirect_dim=0),
        )
        nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, 0:n], src=t[0:nr, :])


# --------------------------------------------------------------------------- sparse attention


def _load_col_f32(col_hbm, r0, nr):
    """An int32 `[T, 1]` host column as an fp32 `(PT, 1)` SBUF tile (rows r0..r0+nr)."""
    ci = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ci[0:nr, :], src=col_hbm[r0 : r0 + nr, 0:1])
    cf = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cf[0:nr, :], src=ci[0:nr, :])
    return cf


def attn_index_table(idx_hbm, tiles, twin, wv, win, cbase, topk_hbm, topk, kpad):
    """Build the per-row slot index table `idx_hbm[T, kpad]` (int32, -1 = empty):

        idx[r, j]         = twin[r] + j         if wv[r] + j >= 0 else -1   (j < win)
        idx[r, win + j]   = cbase[r] + topk[r, j]  if topk[r, j] >= 0 else -1
        idx[r, win+topk:] = -1

    `twin`, `wv`, `cbase` are `[T, 1]` int32 host columns (table row of the first
    window slot, window validity base, table row of the first compressed slot).
    """
    for r0, nr in tiles:
        row = nl.ndarray((PT, kpad), dtype=nl.float32, buffer=nl.sbuf)
        j = nl.ndarray((PT, win), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=j[0:nr, :], pattern=[[1, win]], offset=0, channel_multiplier=0)
        jf = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=jf[0:nr, :], src=j[0:nr, :])
        tw = _load_col_f32(twin, r0, nr)
        wvc = _load_col_f32(wv, r0, nr)
        # valid = (j + wv >= 0) as 0/1
        valid = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid[0:nr, :], data=jf[0:nr, :], op0=nl.add, operand0=wvc[0:nr, 0:1],
                           op1=nl.greater_equal, operand1=0.0)
        # idx = (j + tw) * valid + (valid - 1)
        base = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=base[0:nr, :], data=jf[0:nr, :], op0=nl.add, operand0=tw[0:nr, 0:1])
        nisa.tensor_tensor(dst=base[0:nr, :], data1=base[0:nr, :], data2=valid[0:nr, :], op=nl.multiply)
        vm1 = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=vm1[0:nr, :], data=valid[0:nr, :], op0=nl.add, operand0=-1.0)
        nisa.tensor_tensor(dst=row[0:nr, 0:win], data1=base[0:nr, :], data2=vm1[0:nr, :], op=nl.add)
        if topk:
            tki = nl.ndarray((PT, topk), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tki[0:nr, :], src=topk_hbm[r0 : r0 + nr, 0:topk])
            tk = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tk[0:nr, :], src=tki[0:nr, :])
            cb = _load_col_f32(cbase, r0, nr)
            tv = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=tv[0:nr, :], data=tk[0:nr, :], op0=nl.greater_equal, operand0=0.0)
            tb = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=tb[0:nr, :], data=tk[0:nr, :], op0=nl.add, operand0=cb[0:nr, 0:1])
            nisa.tensor_tensor(dst=tb[0:nr, :], data1=tb[0:nr, :], data2=tv[0:nr, :], op=nl.multiply)
            tm1 = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=tm1[0:nr, :], data=tv[0:nr, :], op0=nl.add, operand0=-1.0)
            nisa.tensor_tensor(dst=row[0:nr, win : win + topk], data1=tb[0:nr, :], data2=tm1[0:nr, :], op=nl.add)
        if kpad > win + topk:
            nisa.memset(row[0:nr, win + topk : kpad], -1.0)
        irow = nl.ndarray((PT, kpad), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=irow[0:nr, :], src=row[0:nr, :])
        nisa.dma_copy(dst=idx_hbm[r0 : r0 + nr, 0:kpad], src=irow[0:nr, :])


def attn_slot_table(sid_hbm, nr, twin, wv, cbase, topk_hbm, win_slots, cmp_slots, nspans, nwin,
                    read_len, win, topk, kpad, spans=None):
    """`attn_index_table` for a decode tile (rows `0..nr`, `nr <= 128`, span `b` the
    rows `[b*L, (b+1)*L)`), with each entry the **cache slot** instead of the table
    row (-1 = empty): window columns `win_slots[b*nwin + twin - cbase + nwin + j]`
    (`cbase - nwin` is the span's first table row), compressed ones
    `cmp_slots[b*read_len + topk[r, j]]` -- what the table row held. Each row's
    span slots are broadcast to its partition and picked by `nc_n_gather`.
    `spans=(b0, b1)` builds only those spans' rows (the two cores split a step's spans).
    (`tuned/c1_decode`'s, without its batched-gather order.)
    """
    L = nr // nspans
    b0, b1 = spans if spans is not None else (0, nspans)
    r0, m = b0 * L, (b1 - b0) * L
    wsl = nl.ndarray((PT, nwin), dtype=nl.int32, buffer=nl.sbuf)
    csl = nl.ndarray((PT, read_len), dtype=nl.int32, buffer=nl.sbuf)
    # one partition-broadcast DMA per span and table (not one per row)
    for b in range(b0, b1):
        r = (b - b0) * L
        nisa.dma_copy(dst=wsl[r : r + L, 0:nwin],
                      src=win_slots.ap(pattern=[[0, L], [1, nwin]], offset=b * nwin))
        nisa.dma_copy(dst=csl[r : r + L, 0:read_len],
                      src=cmp_slots.ap(pattern=[[0, L], [1, read_len]], offset=b * read_len))
    row = nl.ndarray((PT, kpad), dtype=nl.float32, buffer=nl.sbuf)
    # window: local index twin - cbase + nwin + j, valid where j + wv >= 0
    j = nl.ndarray((PT, win), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=j[0:m, :], pattern=[[1, win]], offset=0, channel_multiplier=0)
    jf = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf[0:m, :], src=j[0:m, :])
    tw = _load_col_f32(twin, r0, m)
    wvc = _load_col_f32(wv, r0, m)
    cb = _load_col_f32(cbase, r0, m)
    loc0 = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=loc0[0:m, :], data1=tw[0:m, :], data2=cb[0:m, :], op=nl.subtract)
    nisa.tensor_scalar(dst=loc0[0:m, :], data=loc0[0:m, :], op0=nl.add, operand0=float(nwin))
    valid = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=valid[0:m, :], data=jf[0:m, :], op0=nl.add, operand0=wvc[0:m, 0:1],
                       op1=nl.greater_equal, operand1=0.0)
    wl = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=wl[0:m, :], data=jf[0:m, :], op0=nl.add, operand0=loc0[0:m, 0:1],
                       op1=nl.maximum, operand1=0.0)
    nisa.tensor_scalar(dst=wl[0:m, :], data=wl[0:m, :], op0=nl.minimum, operand0=float(nwin - 1))
    wli = nl.ndarray((PT, win), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wli[0:m, :], src=wl[0:m, :])
    ws = nl.ndarray((PT, win), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=ws[0:m, :], data=wsl[0:m, :], indices=wli[0:m, :])
    wsf = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wsf[0:m, :], src=ws[0:m, :])
    # slot * valid + (valid - 1)
    nisa.tensor_tensor(dst=wsf[0:m, :], data1=wsf[0:m, :], data2=valid[0:m, :], op=nl.multiply)
    vm1 = nl.ndarray((PT, win), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vm1[0:m, :], data=valid[0:m, :], op0=nl.add, operand0=-1.0)
    nisa.tensor_tensor(dst=row[0:m, 0:win], data1=wsf[0:m, :], data2=vm1[0:m, :], op=nl.add)
    if topk:
        tki = nl.ndarray((PT, topk), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tki[0:m, :], src=topk_hbm[r0 : r0 + m, 0:topk])
        tk = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tk[0:m, :], src=tki[0:m, :])
        tv = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tv[0:m, :], data=tk[0:m, :], op0=nl.greater_equal, operand0=0.0)
        tl = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tl[0:m, :], data=tk[0:m, :], op0=nl.maximum, operand0=0.0,
                           op1=nl.minimum, operand1=float(read_len - 1))
        tli = nl.ndarray((PT, topk), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tli[0:m, :], src=tl[0:m, :])
        cs = nl.ndarray((PT, topk), dtype=nl.int32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=cs[0:m, :], data=csl[0:m, :], indices=tli[0:m, :])
        csf = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=csf[0:m, :], src=cs[0:m, :])
        nisa.tensor_tensor(dst=csf[0:m, :], data1=csf[0:m, :], data2=tv[0:m, :], op=nl.multiply)
        tm1 = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tm1[0:m, :], data=tv[0:m, :], op0=nl.add, operand0=-1.0)
        nisa.tensor_tensor(dst=row[0:m, win : win + topk], data1=csf[0:m, :], data2=tm1[0:m, :],
                           op=nl.add)
    if kpad > win + topk:
        nisa.memset(row[0:m, win + topk : kpad], -1.0)
    irow = nl.ndarray((PT, kpad), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=irow[0:m, :], src=row[0:m, :])
    nisa.dma_copy(dst=sid_hbm[r0 : r0 + m, 0:kpad], src=irow[0:m, :])


def _ktile(k):
    """The widest score tile (`<= PSUM_FP32`, a multiple of 64) that divides `k`."""
    if k <= PSUM_FP32:
        return k
    for cand in range(PSUM_FP32, PT - 1, -64):
        if k % cand == 0:
            return cand
    return PT


def _align16(n):
    return -(-n // 16) * 16


def _row_ap(hbm, pattern, base, i, row):
    """`hbm.ap(pattern)` at `base + i * row`: `i` a loop register (a dynamic
    offset) or a Python int (static)."""
    if isinstance(i, int):
        return hbm.ap(pattern=pattern, offset=base + i * row)
    return hbm.ap(pattern=pattern, offset=base, scalar_offset=i, indirect_dim=0)


def _row_dge(i):
    """A static row load (unrolled token loop) goes on the hardware DGE, leaving the
    GpSimd queue to the indirect gathers."""
    return nisa.dge_mode.hwdge if isinstance(i, int) else nisa.dge_mode.unknown


def attn_window_rows(window_kv_cache, win_slots, b, nwin, d):
    """Span `b`'s `nwin` window rows (`PT <= nwin < 2 * PT`), gathered once from the window
    cache: `wa` rows `0..PT`, `wb` rows `PT..nwin` (`(PT, d)` bf16 SBUF), and their
    transpose `gtw` `(PT, d // PT, 2 * PT)` (`gtw[k, c, r]` = row `r`'s dim `c * PT + k`).
    The span's token `t` reads window rows `t .. t + PT` (`attn_token_body`'s `wshare`)."""
    dchunks = d // PT
    nb = nwin - PT
    wa = nl.ndarray((PT, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    wb = nl.ndarray((PT, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    for dst, r0, n in ((wa, 0, PT), (wb, PT, nb)):
        ix = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ix[0:n, :], src=win_slots[b * nwin + r0 : b * nwin + r0 + n, 0:1])
        nisa.dma_copy(
            dst=dst[0:n, 0:d],
            src=window_kv_cache.ap(pattern=[[d, n], [1, d]], offset=0,
                                   vector_offset=ix[0:n, 0:1], indirect_dim=0),
        )
    gtw = nl.ndarray((PT, dchunks, 2 * PT), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h, (src, n) in enumerate(((wa, PT), (wb, nb))):
        tps = nl.ndarray((PT, dchunks, PT), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(dchunks):
            nisa.nc_transpose(dst=tps[0:PT, c, 0:n], data=src[0:n, c * PT : (c + 1) * PT])
        nisa.tensor_copy(dst=gtw[0:PT, 0:dchunks, h * PT : h * PT + n], src=tps[0:PT, 0:dchunks, 0:n])
    return gtw, wa, wb


def span_membership_bias(bias_hbm, topk_hbm, nr, read_len, topk, pid, cores=2):
    """`bias_hbm[r, j]` (fp32, rows `0..nr`, `nr <= 128`): 0 where column `j` is one of row
    `r`'s top-k picks (`topk_hbm[r, 0:topk]`, -1 = none), NEG_BOUND elsewhere. Each row is
    its column numbers with the picks replaced by -1 (`nc_match_replace8`, 8 a pass; the
    numbers are unique and -1 matches none). The cores take halves of the columns."""
    w = cdiv(read_len, cores)
    c0 = pid * w
    w = min(w, read_len - c0)
    tki = nl.ndarray((PT, topk), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tki[0:nr, :], src=topk_hbm[0:nr, 0:topk])
    tkf = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tkf[0:nr, :], src=tki[0:nr, :])
    ji = nl.ndarray((PT, w), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=ji[0:nr, :], pattern=[[1, w]], offset=c0, channel_multiplier=0)
    m = nl.ndarray((PT, w), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m[0:nr, :], src=ji[0:nr, :])
    for k in range(topk // 8):
        nisa.nc_match_replace8(dst=m[0:nr, :], data=m[0:nr, :], vals=tkf[0:nr, 8 * k : 8 * k + 8], imm=-1.0)
    b = nl.ndarray((PT, w), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b[0:nr, :], data=m[0:nr, :], op0=nl.greater_equal, operand0=0.0,
                       op1=nl.multiply, operand1=NEG_BOUND)
    nisa.dma_copy(dst=bias_hbm[0:nr, c0 : c0 + w], src=b[0:nr, :])


def attn_span_body(b, L, q_hbm, o_hbm, sink_hbm, wv_hbm, heads, d, scale, wshare, cmp_cache, cmp_slots,
                   read_len, bias_hbm):
    """Sparse attention for span `b`'s `L` tokens at once, `M = L * heads <= 128` query rows
    `(t, h)` (`p = t * heads + h`, the rows of `q_hbm` / `o_hbm` in memory order):

      * window: the span's `nwin` shared rows (`wshare = (gtw, wa, wb, nwin)`,
        `attn_window_rows`); row `(t, h)` sees columns `t .. t + 127` (two affine selects)
        that are past the sequence start (`j + wv[b*L] >= 0`);
      * compressed: the span's whole `read_len` table, gathered and transposed once; row
        `(t, h)` sees its token's top-k columns (`bias_hbm`, `span_membership_bias`).

    One QK and one PV pass over all `nwin + read_len` keys for the `M` rows, instead of a
    gather, transposes, QK and PV a token. The same keys get weight, but the softmax and PV
    sum over a different set and order of terms than `attn_token_body`: CLOSE, not
    IDENTICAL."""
    gtw, wa, wb, nwin = wshare
    H = heads
    M = L * H
    dchunks = d // PT
    nct = read_len // PT
    ncol = nwin + read_len
    # q rows (t, h) -> (PT, dchunks, M)
    qrow = nl.ndarray((PT, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qrow[0:M, :], src=q_hbm.ap(pattern=[[d, M], [1, d]], offset=b * L * H * d))
    qt = nl.ndarray((PT, dchunks, PT), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c in range(dchunks):
        qps = nl.ndarray((PT, PT), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=qps[0:PT, 0:M], data=qrow[0:M, c * PT : (c + 1) * PT])
        nisa.tensor_copy(dst=qt[0:PT, c, 0:M], src=qps[0:PT, 0:M])
    # the span's compressed rows, gathered and transposed once
    cv = nl.ndarray((PT, nct, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    cT = nl.ndarray((PT, dchunks, read_len), dtype=nl.bfloat16, buffer=nl.sbuf)
    for k in range(nct):
        ix = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ix, src=cmp_slots[b * read_len + k * PT : b * read_len + (k + 1) * PT, 0:1])
        nisa.dma_copy(dst=cv[0:PT, k, 0:d],
                      src=cmp_cache.ap(pattern=[[d, PT], [1, d]], offset=0, vector_offset=ix[0:PT, 0:1],
                                       indirect_dim=0))
        tps = nl.ndarray((PT, dchunks, PT), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(dchunks):
            nisa.nc_transpose(dst=tps[0:PT, c, 0:PT], data=cv[0:PT, k, c * PT : (c + 1) * PT])
        nisa.tensor_copy(dst=cT[0:PT, 0:dchunks, k * PT : (k + 1) * PT], src=tps,
                         engine=nisa.engine.scalar if k % 2 == 0 else nisa.engine.vector)
    # scores: window columns, then compressed (scaled; masks added)
    sc = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
    accw = nl.ndarray((PT, nwin), dtype=nl.float32, buffer=nl.psum)
    for c in range(dchunks):
        nisa.nc_matmul(dst=accw[0:M, 0:nwin], stationary=qt[0:PT, c, 0:M], moving=gtw[0:PT, c, 0:nwin],
                       accumulate=(c > 0))
    nisa.tensor_scalar(dst=sc[0:M, 0:nwin], data=accw[0:M, 0:nwin], op0=nl.multiply, operand0=scale)
    # window: past the sequence start (j + wv0 >= 0) ...
    w0 = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w0[0:M, :], src=wv_hbm.ap(pattern=[[0, M], [1, 1]], offset=b * L))
    w0f = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w0f[0:M, :], src=w0[0:M, :])
    ji = nl.ndarray((PT, nwin), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=ji[0:M, :], pattern=[[1, nwin]], offset=0, channel_multiplier=0)
    jf = nl.ndarray((PT, nwin), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf[0:M, :], src=ji[0:M, :])
    vb = nl.ndarray((PT, nwin), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vb[0:M, :], data=jf[0:M, :], op0=nl.add, operand0=w0f[0:M, 0:1],
                       op1=nl.less, operand1=0.0)
    nisa.tensor_scalar(dst=vb[0:M, :], data=vb[0:M, :], op0=nl.multiply, operand0=NEG_BOUND)
    nisa.tensor_tensor(dst=sc[0:M, 0:nwin], data1=sc[0:M, 0:nwin], data2=vb[0:M, :], op=nl.add)
    # ... and inside the row's own band: t <= j (H - p + H*j > 0), j <= t + 127 (p - H*j + 127*H >= 0)
    nisa.affine_select(dst=sc[0:M, 0:nwin], pattern=[[H, nwin]], channel_multiplier=-1, offset=H,
                       on_true_tile=sc[0:M, 0:nwin], on_false_value=NEG_BOUND, cmp_op=nl.greater)
    nisa.affine_select(dst=sc[0:M, 0:nwin], pattern=[[-H, nwin]], channel_multiplier=1, offset=(PT - 1) * H,
                       on_true_tile=sc[0:M, 0:nwin], on_false_value=NEG_BOUND, cmp_op=nl.greater_equal)
    # compressed: membership bias, the token's row repeated over its heads
    cb = nl.ndarray((PT, read_len), dtype=nl.float32, buffer=nl.sbuf)
    # one DMA a token: a (token, head) partition pattern does not lower
    for t in range(L):
        nisa.dma_copy(dst=cb[t * H : (t + 1) * H, :],
                      src=bias_hbm.ap(pattern=[[0, H], [1, read_len]], offset=(b * L + t) * read_len))
    for n0 in range(0, read_len, PSUM_FP32):
        w = min(PSUM_FP32, read_len - n0)
        accc = nl.ndarray((PT, PSUM_FP32), dtype=nl.float32, buffer=nl.psum)
        for c in range(dchunks):
            nisa.nc_matmul(dst=accc[0:M, 0:w], stationary=qt[0:PT, c, 0:M], moving=cT[0:PT, c, n0 : n0 + w],
                           accumulate=(c > 0))
        nisa.scalar_tensor_tensor(dst=sc[0:M, nwin + n0 : nwin + n0 + w], data=accc[0:M, 0:w], op0=nl.multiply,
                                  operand0=scale, op1=nl.add, operand1=cb[0:M, n0 : n0 + w])
    # softmax with the sink
    neg_max = nl.negative(nl.max(sc[0:M, 0:ncol], axis=1, keepdims=True))
    p32 = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
    den = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=p32[0:M, :], op=nl.exp, data=sc[0:M, 0:ncol], bias=neg_max, scale=1.0,
                    reduce_op=nl.add, reduce_res=den[0:M, :])
    sk_in = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(L):
        nisa.dma_copy(dst=sk_in[t * H : (t + 1) * H, :], src=sink_hbm.ap(pattern=[[1, H], [1, 1]], offset=0))
    sk = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sk[0:M, :], op=nl.exp, data=sk_in[0:M, :], bias=neg_max)
    rcp = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rcp[0:M, :], data=nl.add(den[0:M, :], sk[0:M, :]))
    p16 = nl.ndarray((PT, ncol), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p16[0:M, :], src=p32[0:M, :])
    # PV over the window rows (wa, wb) and the compressed tiles
    keys = [(0, PT, wa), (PT, nwin - PT, wb)] + [(nwin + k * PT, PT, cv[0:PT, k, 0:d]) for k in range(nct)]
    acc_o = nl.ndarray((PT, d), dtype=nl.float32, buffer=nl.psum)
    for u, (col0, n, vt) in enumerate(keys):
        ptp = nl.ndarray((PT, PT), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=ptp[0:n, 0:M], data=p16[0:M, col0 : col0 + n])
        pts = nl.ndarray((PT, PT), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pts[0:n, 0:M], src=ptp[0:n, 0:M])
        nisa.nc_matmul(dst=acc_o[0:M, 0:d], stationary=pts[0:n, 0:M], moving=vt[0:n, 0:d], accumulate=(u > 0))
    o16 = nl.ndarray((PT, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o16[0:M, :], data=acc_o[0:M, 0:d], op0=nl.multiply, operand0=rcp[0:M, 0:1])
    nisa.dma_copy(dst=o_hbm.ap(pattern=[[d, M], [1, d]], offset=b * L * H * d), src=o16[0:M, :])


def attn_token_body(i, tok0, q_hbm, kvtab_hbm, idx_hbm, o_hbm, sink_t, heads, d, kpad, scale,
                    caches=None, win=0, wshare=None):
    """Sparse attention for token `tok0 + i` (`i` a loop register): the algorithm of
    `kernels.sparse_attn.gathered_attn_idx`, with the empty-slot bias built here.

    `q_hbm`/`o_hbm` are `[Tp, heads*d]` bf16, `kvtab_hbm` the `[rows, d]` bf16 slot
    table, `idx_hbm` `[Tp, kpad]` int32 (-1 = empty), `sink_t` `(heads, 1)` fp32 SBUF.
    `caches=(window_kv_cache, compress_kv_cache)`: `idx_hbm` holds cache slots
    (`attn_slot_table`), and a tile below `win` columns gathers from the window cache, the
    rest from the compressed one (`win` a multiple of 128); `kvtab_hbm` is then unused.
    `wshare=(gtw, wa, wb, t)` (with `caches`, `win == PT`): the window tile is the span's
    shared rows `t .. t + PT` (`attn_window_rows`) instead of a gather and its transposes --
    the same rows in the same order (masked columns hold another finite row, weighted 0).
    """
    dchunks = d // PT
    ktiles = kpad // PT
    kt = _ktile(kpad)
    ntiles = kpad // kt
    hp = _align16(heads)
    hw = heads * d

    # This token's slot indices, twice: (PT, ktiles) for the gather, (1, kpad) for the bias.
    ids = nl.ndarray((PT, ktiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=_row_ap(idx_hbm, [[1, PT], [PT, ktiles]], tok0 * kpad, i, kpad))
    gidx = nl.ndarray((PT, ktiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gidx, data=ids, op0=nl.maximum, operand0=0.0)
    idrow = nl.ndarray((1, kpad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idrow, src=_row_ap(idx_hbm, [[kpad, 1], [1, kpad]], tok0 * kpad, i, kpad))
    # bias = (idx < 0) * NEG_BOUND, broadcast over the heads.
    brow = nl.ndarray((1, kpad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=brow, data=idrow, op0=nl.less, operand0=0.0,
                       op1=nl.multiply, operand1=NEG_BOUND)
    bias_b = nl.broadcast_to(brow, (heads, kpad))

    # q rows of this token: (heads, d) -> transposed (PT, dchunks, heads) on the PE.
    qrow = nl.ndarray((hp, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=qrow[0:heads, :],
        src=_row_ap(q_hbm, [[d, heads], [1, d]], tok0 * hw, i, hw),
        dge_mode=_row_dge(i),
    )
    qt = nl.ndarray((PT, dchunks, hp), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c in range(dchunks):
        qps = nl.ndarray((PT, hp), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=qps[0:PT, 0:heads], data=qrow[0:heads, c * PT : (c + 1) * PT])
        nisa.tensor_copy(dst=qt[0:PT, c, 0:heads], src=qps[0:PT, 0:heads])

    gt = nl.ndarray((PT, dchunks, kpad), dtype=nl.bfloat16, buffer=nl.sbuf)
    gn = nl.ndarray((PT, ktiles, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kb in range(ktiles):
        if wshare is not None and kb == 0:
            gtw, wa, wb, t = wshare
            nisa.dma_copy(dst=gn[0 : PT - t, kb, 0:d], src=wa[t:PT, 0:d])
            if t:
                nisa.dma_copy(dst=gn[PT - t : PT, kb, 0:d], src=wb[0:t, 0:d])
            nisa.tensor_copy(dst=gt[0:PT, 0:dchunks, 0:PT], src=gtw[0:PT, 0:dchunks, t : t + PT],
                             engine=nisa.engine.scalar)
            continue
        src_hbm = kvtab_hbm
        if caches is not None:
            src_hbm = caches[0] if kb * PT < win else caches[1]
        nisa.dma_copy(
            dst=gn[0:PT, kb, 0:d],
            src=src_hbm.ap(pattern=[[d, PT], [1, d]], offset=0,
                           vector_offset=gidx[0:PT, kb : kb + 1], indirect_dim=0),
        )
        tps = nl.ndarray((PT, dchunks, PT), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(dchunks):
            nisa.nc_transpose(dst=tps[0:PT, c, 0:PT], data=gn[0:PT, kb, c * PT : (c + 1) * PT])
        # alternate the PSUM drains between the Scalar and Vector engines
        nisa.tensor_copy(dst=gt[0:PT, 0:dchunks, kb * PT : (kb + 1) * PT], src=tps,
                         engine=nisa.engine.scalar if kb % 2 == 0 else nisa.engine.vector)

    sc = nl.ndarray((heads, kpad), dtype=nl.float32, buffer=nl.sbuf)
    for nb in range(ntiles):
        acc = nl.ndarray((heads, kt), dtype=nl.float32, buffer=nl.psum)
        for c in range(dchunks):
            nisa.nc_matmul(
                dst=acc, stationary=qt[0:PT, c, 0:heads],
                moving=gt[0:PT, c, nb * kt : (nb + 1) * kt], accumulate=(c > 0),
            )
        nisa.scalar_tensor_tensor(
            dst=sc[0:heads, nb * kt : (nb + 1) * kt], data=acc, op0=nl.multiply, operand0=scale,
            op1=nl.add, operand1=bias_b[0:heads, nb * kt : (nb + 1) * kt],
        )

    neg_max = nl.negative(nl.max(sc[0:heads, 0:kpad], axis=1, keepdims=True))
    p32 = nl.ndarray((heads, kpad), dtype=nl.float32, buffer=nl.sbuf)
    den = nl.ndarray((heads, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=p32, op=nl.exp, data=sc[0:heads, 0:kpad], bias=neg_max, scale=1.0,
                    reduce_op=nl.add, reduce_res=den)
    sk = nl.ndarray((heads, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sk, op=nl.exp, data=sink_t, bias=neg_max)
    rcp = nl.ndarray((heads, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rcp, data=nl.add(den, sk))
    p16 = nl.copy(p32, dtype=nl.bfloat16)

    pt = nl.ndarray((PT, ktiles, hp), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kb in range(ktiles):
        ptps = nl.ndarray((PT, hp), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=ptps[0:PT, 0:heads], data=p16[0:heads, kb * PT : (kb + 1) * PT])
        nisa.tensor_copy(dst=pt[0:PT, kb, 0:heads], src=ptps[0:PT, 0:heads])
    acc_o = nl.ndarray((heads, d), dtype=nl.float32, buffer=nl.psum)
    for kb in range(ktiles):
        nisa.nc_matmul(dst=acc_o, stationary=pt[0:PT, kb, 0:heads], moving=gn[0:PT, kb, 0:d],
                       accumulate=(kb > 0))
    o16 = nl.ndarray((hp, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o16[0:heads, :], data=acc_o, op0=nl.multiply, operand0=rcp)
    nisa.dma_copy(
        dst=_row_ap(o_hbm, [[d, heads], [1, d]], tok0 * hw, i, hw),
        src=o16[0:heads, :],
        dge_mode=_row_dge(i),
    )


def attn_units(B, K, heads, pid, cores=2):
    """The dense draft attention's work units of core `pid`: `(b, t0, nt)` = draft rows
    `b * K + t0 .. + nt` of sequence `b`, at most `PT // heads` tokens a unit (one row
    tile of (token, head) pairs). Sequences are split over the cores; a lone unit is
    split by tokens."""
    tmax = max(1, PT // heads)
    units = [(b, t0, min(tmax, K - t0)) for b in range(B) for t0 in range(0, K, tmax)]
    if len(units) == 1 and units[0][2] > 1:
        b, t0, nt = units[0]
        h = cdiv(nt, 2)
        units = [(b, t0, h), (b, t0 + h, nt - h)]
    n0 = cdiv(len(units), cores)
    return units[0:n0] if pid == 0 else units[n0:]


def attn_sink_rows(attn_sink_hbm, s, heads, ntok):
    """`(ntok * heads, 1)` fp32 SBUF: row `t * heads + h` = the sink of head `h` at stage `s`."""
    sk = nl.ndarray((ntok * heads, 1), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(ntok):
        nisa.dma_copy(dst=sk[t * heads : (t + 1) * heads, 0:1],
                      src=attn_sink_hbm[s, 0:heads, 0:1])
    return sk


def attn_rows_dense(q_hbm, kvtab_hbm, idx_hbm, o_hbm, sinkr, heads, d, kpad, scale, row0, nt, tb):
    """Attention of the `nt` draft rows `row0 ..` of one sequence whose slot table is
    `kvtab_hbm[tb : tb + kpad]` (ported from Trn3 `draft_decode`): the rows' index rows
    are all `idx[row0]` and map column `j` to table row `tb + j` (or -1, empty), so the
    keys / values are read and transposed once for all `nt` tokens with the `(token, head)`
    pairs as one partition tile."""
    dchunks = d // PT
    ktiles = kpad // PT
    n = nt * heads
    assert n <= PT

    id_i32 = nl.ndarray((1, kpad), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_i32, src=idx_hbm[row0 : row0 + 1, 0:kpad])
    idrow = nl.ndarray((1, kpad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idrow, src=id_i32)
    brow = nl.ndarray((1, kpad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=brow, data=idrow, op0=nl.less, operand0=0.0,
                       op1=nl.multiply, operand1=NEG_BOUND)
    bias_b = nl.broadcast_to(brow, (n, kpad))

    # keys transposed: kT[c][d, j] = kvtab[tb + j, c * 128 + d]; values as is
    kTs = []
    for c in range(dchunks):
        kT = nl.ndarray((PT, kpad), dtype=nl.bfloat16, buffer=nl.sbuf)
        for kb in range(ktiles):
            nisa.dma_transpose(
                dst=kT[0:PT, kb * PT : (kb + 1) * PT],
                src=kvtab_hbm[tb + kb * PT : tb + (kb + 1) * PT, c * PT : (c + 1) * PT],
            )
        kTs.append(kT)
    vt = nl.ndarray((PT, ktiles, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kb in range(ktiles):
        nisa.dma_copy(dst=vt[0:PT, kb, 0:d],
                      src=kvtab_hbm[tb + kb * PT : tb + (kb + 1) * PT, 0:d])

    qrow = nl.ndarray((n, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qrow, src=q_hbm.ap(pattern=[[d, n], [1, d]], offset=row0 * heads * d))
    qps = nl.ndarray((PT, dchunks, n), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(dchunks):
        nisa.nc_transpose(dst=qps[0:PT, c, 0:n], data=qrow[0:n, c * PT : (c + 1) * PT])
    qt = nl.ndarray((PT, dchunks, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qt, src=qps)

    acc = nl.ndarray((n, kpad), dtype=nl.float32, buffer=nl.psum)
    for c in range(dchunks):
        nisa.nc_matmul(dst=acc, stationary=qt[0:PT, c, 0:n], moving=kTs[c][0:PT, 0:kpad],
                       accumulate=(c > 0))
    sc = nl.ndarray((n, kpad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=sc, data=acc, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=bias_b,
    )

    neg_max = nl.negative(nl.max(sc[0:n, 0:kpad], axis=1, keepdims=True))
    p32 = nl.ndarray((n, kpad), dtype=nl.float32, buffer=nl.sbuf)
    den = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=p32, op=nl.exp, data=sc[0:n, 0:kpad], bias=neg_max, scale=1.0,
                    reduce_op=nl.add, reduce_res=den)
    sk = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sk, op=nl.exp, data=sinkr[0:n, 0:1], bias=neg_max)
    rcp = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rcp, data=nl.add(den, sk))
    p16 = nl.ndarray((n, kpad), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p16, src=p32)

    ptps = nl.ndarray((PT, ktiles, n), dtype=nl.bfloat16, buffer=nl.psum)
    for kb in range(ktiles):
        nisa.nc_transpose(dst=ptps[0:PT, kb, 0:n], data=p16[0:n, kb * PT : (kb + 1) * PT])
    pt = nl.ndarray((PT, ktiles, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pt, src=ptps)
    acc_o = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.psum)
    for kb in range(ktiles):
        nisa.nc_matmul(dst=acc_o, stationary=pt[0:PT, kb, 0:n], moving=vt[0:PT, kb, 0:d],
                       accumulate=(kb > 0))
    o16 = nl.ndarray((n, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o16, data=acc_o, op0=nl.multiply, operand0=rcp)
    nisa.dma_copy(dst=o_hbm.ap(pattern=[[d, n], [1, d]], offset=row0 * heads * d), src=o16)


# --------------------------------------------------------------------------- MoE routing


def route_topk(scores_hbm, bias_hbm, lo_hbm, tiles, n_experts, topk, n_local, route_scale,
               wexp_hbm, live_hbm=None, targets=False):
    """The router selection: `sqrtsoftplus` of the fp32 logits in `scores_hbm[T, n_experts]`,
    top-`topk` of `score + bias`, raw-score weights normalized to sum 1 and scaled, and
    per-local-expert dense weights `wexp_hbm[T, n_local]` (fp32): the routing weight of
    expert `lo + e` for the row, or 0 when the row did not pick it.

    `live_hbm`, an fp32 `[1, 1]` row count, zeroes the weights of every row at or past
    it: the padding rows of a bucketed step pick no expert, as `model._MOE_LIVE_ROWS`
    keeps them out of the per-op routing.

    `targets`: `lo_hbm` is `[1, n_local]`, column `e`'s expert id (TP8EP8 decode: one
    column a chunk, `kernels/moe_tp8`; -1 never matches) instead of `lo + e`.
    """
    for r0, nr in tiles:
        lg = nl.ndarray((PT, n_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lg[0:nr, :], src=scores_hbm[r0 : r0 + nr, 0:n_experts])
        sp = nl.ndarray((PT, n_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sp[0:nr, :], op=nl.softplus, data=lg[0:nr, :])
        scores = nl.ndarray((PT, n_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=scores[0:nr, :], op=nl.sqrt, data=sp[0:nr, :])
        bb = bcast_row(bias_hbm[0:1, 0:n_experts], n_experts, nr)
        sel = nl.ndarray((PT, n_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel[0:nr, :], data1=scores[0:nr, :], data2=bb, op=nl.add)
        best = nl.ndarray((PT, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=best[0:nr, :], src=sel[0:nr, :])
        idx8 = nl.ndarray((PT, 8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=idx8[0:nr, :], data=sel[0:nr, :], vals=best[0:nr, :])
        picked = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=picked[0:nr, :], data=scores[0:nr, :], indices=idx8[0:nr, 0:topk])
        tot = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot[0:nr, :], op=nl.add, data=picked[0:nr, :], axis=(1,), keepdims=True)
        inv = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
        inv[0:nr, :] = nl.multiply(nl.reciprocal(nl.add(tot[0:nr, :], 1e-20)), route_scale)
        wts = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=wts[0:nr, :], data=picked[0:nr, :], op0=nl.multiply, operand0=inv[0:nr, 0:1])
        idf = nl.ndarray((PT, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idf[0:nr, :], src=idx8[0:nr, 0:topk])
        wexp = nl.ndarray((PT, n_local), dtype=nl.float32, buffer=nl.sbuf)
        # every local expert at once on [nr, n_local, topk] views: (id == lo + e) * w,
        # summed over the picks (at most one nonzero term an expert)
        tgt = nl.ndarray((PT, n_local), dtype=nl.float32, buffer=nl.sbuf)
        if targets:
            nisa.tensor_copy(dst=tgt[0:nr, :], src=bcast_row(lo_hbm[0:1, 0:n_local], n_local, nr))
        else:
            lo = bcast_row(lo_hbm[0:1, 0:1], 1, nr)  # fp32 [1, 1] from the host
            eio = nl.ndarray((PT, n_local), dtype=nl.int32, buffer=nl.sbuf)
            nisa.iota(dst=eio[0:nr, :], pattern=[[1, n_local]], offset=0, channel_multiplier=0)
            nisa.tensor_scalar(dst=tgt[0:nr, :], data=eio[0:nr, :], op0=nl.add,
                               operand0=lo[0:nr, 0:1])
        m3 = nl.ndarray((PT, n_local, topk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m3[0:nr, :, :],
                           data1=idf[0:nr, :].reshape((nr, 1, topk)).broadcast(1, n_local),
                           data2=tgt[0:nr, :].reshape((nr, n_local, 1)).broadcast(2, topk),
                           op=nl.equal)
        nisa.tensor_tensor(dst=m3[0:nr, :, :], data1=m3[0:nr, :, :],
                           data2=wts[0:nr, :].reshape((nr, 1, topk)).broadcast(1, n_local),
                           op=nl.multiply)
        nisa.tensor_reduce(dst=wexp[0:nr, :], op=nl.add, data=m3[0:nr, :, :], axis=(2,))
        if live_hbm is not None:
            ramp = nl.ndarray((PT, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.iota(dst=ramp[0:nr, :], pattern=[[1, 1]], offset=r0, channel_multiplier=1)
            rf = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rf[0:nr, :], src=ramp[0:nr, :])
            lv = bcast_row(live_hbm[0:1, 0:1], 1, nr)
            keep = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=keep[0:nr, :], data1=rf[0:nr, :], data2=lv, op=nl.less)
            nisa.tensor_scalar(dst=wexp[0:nr, :], data=wexp[0:nr, :], op0=nl.multiply, operand0=keep[0:nr, 0:1])
        nisa.dma_copy(dst=wexp_hbm[r0 : r0 + nr, 0:n_local], src=wexp[0:nr, :])


def _swiglu_chunk(inter):
    for cand in (1152, 768, 576, 512, 384, 256, 128, 64, 32):
        if inter % cand == 0:
            return cand
    return inter


def swiglu_rows(gate_hbm, up_hbm, w_hbm, wcol, dst_hbm, tiles, inter, limit, chunk=None):
    """`dst = bf16( silu(min(gate, limit)) * clamp(up, -limit, limit) * w )` for the row
    tiles; `w_hbm[T, n_local]` column `wcol` is the per-row routing weight (or None for
    the shared expert's unit weight). `kernels.swiglu`'s arithmetic.
    """
    chunk = chunk or _swiglu_chunk(inter)
    for r0, nr in tiles:
        if w_hbm is not None:
            w = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=w[0:nr, :], src=w_hbm[r0 : r0 + nr, wcol : wcol + 1])
        for j in range(inter // chunk):
            c0 = j * chunk
            g = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g[0:nr, :], src=gate_hbm[r0 : r0 + nr, c0 : c0 + chunk])
            nisa.tensor_scalar(dst=g[0:nr, :], data=g[0:nr, :], op0=nl.minimum, operand0=limit)
            u = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=u[0:nr, :], src=up_hbm[r0 : r0 + nr, c0 : c0 + chunk])
            nisa.tensor_scalar(dst=u[0:nr, :], data=u[0:nr, :], op0=nl.maximum, operand0=-limit,
                               op1=nl.minimum, operand1=limit)
            sg = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sg[0:nr, :], op=nl.silu, data=g[0:nr, :])
            y = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=y[0:nr, :], data1=sg[0:nr, :], data2=u[0:nr, :], op=nl.multiply)
            if w_hbm is not None:
                nisa.tensor_scalar(dst=y[0:nr, :], data=y[0:nr, :], op0=nl.multiply, operand0=w[0:nr, 0:1])
            y16 = nl.ndarray((PT, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y16[0:nr, :], src=y[0:nr, :])
            nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, c0 : c0 + chunk], src=y16[0:nr, :])


def swiglu_sb(g16, u16, nr, n, dst_hbm, d0, limit, chunk=None):
    """`swiglu_rows` (unit weight) of the bf16 SBUF `g16` / `u16` `[nr, n]` into
    `dst_hbm[0:nr, d0 : d0 + n]`: the same arithmetic, without the HBM round trip."""
    chunk = chunk or _swiglu_chunk(n)
    for j in range(n // chunk):
        c0 = j * chunk
        g = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g[0:nr, :], data=g16[0:nr, c0 : c0 + chunk], op0=nl.minimum,
                           operand0=limit)
        u = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=u[0:nr, :], data=u16[0:nr, c0 : c0 + chunk], op0=nl.maximum,
                           operand0=-limit, op1=nl.minimum, operand1=limit)
        sg = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sg[0:nr, :], op=nl.silu, data=g[0:nr, :])
        y = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y[0:nr, :], data1=sg[0:nr, :], data2=u[0:nr, :], op=nl.multiply)
        y16 = nl.ndarray((PT, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y16[0:nr, :], src=y[0:nr, :])
        nisa.dma_copy(dst=dst_hbm[0:nr, d0 + c0 : d0 + c0 + chunk], src=y16[0:nr, :])


def add_rows(acc_hbm, src_hbm, tiles, n, first, chunk=1024):
    """`acc[rows] (+)= src[rows]` in fp32 (`src` bf16 or fp32); `first` initializes."""
    chunk = min(chunk, n)
    for r0, nr in tiles:
        for c in range(n // chunk):
            lo, hi = c * chunk, (c + 1) * chunk
            s = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=s[0:nr, :], src=src_hbm[r0 : r0 + nr, lo:hi])
            if first:
                nisa.dma_copy(dst=acc_hbm[r0 : r0 + nr, lo:hi], src=s[0:nr, :])
            else:
                a = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=a[0:nr, :], src=acc_hbm[r0 : r0 + nr, lo:hi])
                nisa.tensor_tensor(dst=a[0:nr, :], data1=a[0:nr, :], data2=s[0:nr, :], op=nl.add)
                nisa.dma_copy(dst=acc_hbm[r0 : r0 + nr, lo:hi], src=a[0:nr, :])


def cast_rows(src_hbm, dst_hbm, tiles, n, dtype, chunk=1024):
    """`dst[rows] = dtype(src[rows])`."""
    chunk = min(chunk, n)
    for r0, nr in tiles:
        for c in range(n // chunk):
            lo, hi = c * chunk, (c + 1) * chunk
            s = nl.ndarray((PT, chunk), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=s[0:nr, :], src=src_hbm[r0 : r0 + nr, lo:hi])
            nisa.dma_copy(dst=dst_hbm[r0 : r0 + nr, lo:hi], src=s[0:nr, :])


# --------------------------------------------------------------------------- engram


def engram_gather(ids_hbm, table_hbm, row_start_hbm, emb_hbm, tiles, ncol, hd, row_width):
    """`emb[t, j*hd:(j+1)*hd] = table[ids[t, j] - row_start]` where the row is this rank's,
    else 0 -- this rank's contribution to the n-gram rows (summed across ranks after)."""
    for r0, nr in tiles:
        ids = nl.ndarray((PT, ncol), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids[0:nr, :], src=ids_hbm[r0 : r0 + nr, 0:ncol])
        idf = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idf[0:nr, :], src=ids[0:nr, :])
        rs = bcast_row(row_start_hbm[0:1, 0:1], 1, nr)
        loc = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=loc[0:nr, :], data=idf[0:nr, :], op0=nl.subtract, operand0=rs[0:nr, 0:1])
        # mask = (loc >= 0) * (loc < row_width); clamped = min(max(loc, 0), row_width - 1)
        m0 = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m0[0:nr, :], data=loc[0:nr, :], op0=nl.greater_equal, operand0=0.0)
        m1 = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m1[0:nr, :], data=loc[0:nr, :], op0=nl.less, operand0=float(row_width))
        mask = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mask[0:nr, :], data1=m0[0:nr, :], data2=m1[0:nr, :], op=nl.multiply)
        cl = nl.ndarray((PT, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cl[0:nr, :], data=loc[0:nr, :], op0=nl.maximum, operand0=0.0,
                           op1=nl.minimum, operand1=float(row_width - 1))
        cli = nl.ndarray((PT, ncol), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cli[0:nr, :], src=cl[0:nr, :])
        for j in range(ncol):
            g = nl.ndarray((PT, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=g[0:nr, :], src=table_hbm.ap(pattern=[[hd, nr], [1, hd]],
                                                            vector_offset=cli[0:nr, j : j + 1], indirect_dim=0))
            gf = nl.ndarray((PT, hd), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gf[0:nr, :], data=g[0:nr, :], op0=nl.multiply, operand0=mask[0:nr, j : j + 1])
            g16 = nl.ndarray((PT, hd), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=g16[0:nr, :], src=gf[0:nr, :])
            nisa.dma_copy(dst=emb_hbm[r0 : r0 + nr, j * hd : (j + 1) * hd], src=g16[0:nr, :])


def engram_gate_tile(r0, nr, h_hbm, kv_hbm, w_hbm, out_hbm, hc, dim, chunk=1024):
    """`kernels.engram_gate.gated_add` for one row tile: `h_hbm[T, hc*dim]` bf16 stream,
    `kv_hbm[T, (hc+1)*dim]` bf16 (key | value), `w_hbm[1, hc*dim]` fp32 -> `out_hbm`."""
    width = hc * dim
    nchunks = dim // chunk
    inv_dim = 1.0 / dim
    dim_rsqrt = float(dim) ** -0.5
    vf = []
    for j in range(nchunks):
        v = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=v[0:nr, :], src=kv_hbm[r0 : r0 + nr, width + j * chunk : width + (j + 1) * chunk])
        vf.append(v)
    for c in range(hc):
        base = c * dim
        hf = nl.ndarray((PT, dim), dtype=nl.float32, buffer=nl.sbuf)
        hsq = ksq = dotp = None
        for j in range(nchunks):
            lo = base + j * chunk
            hj = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=hj[0:nr, :], src=h_hbm[r0 : r0 + nr, lo : lo + chunk])
            nisa.tensor_copy(dst=hf[0:nr, j * chunk : (j + 1) * chunk], src=hj[0:nr, :])
            kj = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kj[0:nr, :], src=kv_hbm[r0 : r0 + nr, lo : lo + chunk])
            wj = bcast_row(w_hbm[0:1, lo : lo + chunk], chunk, nr)
            prod = nl.multiply(nl.multiply(hj[0:nr, :], wj), kj[0:nr, :])
            sh = nl.sum(nl.square(hj[0:nr, :]), axis=1, keepdims=True)
            sk = nl.sum(nl.square(kj[0:nr, :]), axis=1, keepdims=True)
            sd = nl.sum(prod, axis=1, keepdims=True)
            hsq = sh if hsq is None else nl.add(hsq, sh)
            ksq = sk if ksq is None else nl.add(ksq, sk)
            dotp = sd if dotp is None else nl.add(dotp, sd)
        rstd = nl.multiply(
            rsqrt_newton(nl.add(nl.multiply(hsq, inv_dim), NORM_EPS)),
            rsqrt_newton(nl.add(nl.multiply(ksq, inv_dim), NORM_EPS)),
        )
        dot = nl.multiply(nl.multiply(dotp, rstd), dim_rsqrt)
        mag = nl.sqrt(nl.maximum(nl.abs(dot), 1e-6))
        sgn = nl.subtract(nl.multiply(nl.copy(nl.greater_equal(dot, 0.0), dtype=nl.float32), 2.0), 1.0)
        gate = nl.ndarray((PT, 1), dtype=nl.float32, buffer=nl.sbuf)
        gate[0:nr, :] = nl.sigmoid(nl.multiply(mag, sgn))
        for j in range(nchunks):
            yv = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=yv[0:nr, :], op=nl.copy, data=vf[j][0:nr, :], scale=gate[0:nr, 0:1])
            nisa.tensor_tensor(dst=yv[0:nr, :], data1=yv[0:nr, :], op=nl.add,
                               data2=hf[0:nr, j * chunk : (j + 1) * chunk])
            y16 = nl.ndarray((PT, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y16[0:nr, :], src=yv[0:nr, :])
            nisa.dma_copy(dst=out_hbm[r0 : r0 + nr, base + j * chunk : base + (j + 1) * chunk], src=y16[0:nr, :])


def tap_tile(r0, nr, stream_hbm, out_hbm, hc, dim, chunk=1024):
    """`out[rows] = mean over the hc copies of stream[rows]` in fp32 (the DSpark tap)."""
    for j in range(dim // chunk):
        acc = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
        for c in range(hc):
            t = nl.ndarray((PT, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t[0:nr, :], src=stream_hbm[r0 : r0 + nr, c * dim + j * chunk : c * dim + (j + 1) * chunk])
            if c == 0:
                nisa.tensor_copy(dst=acc[0:nr, :], src=t[0:nr, :])
            else:
                nisa.tensor_tensor(dst=acc[0:nr, :], data1=acc[0:nr, :], data2=t[0:nr, :], op=nl.add)
        nisa.tensor_scalar(dst=acc[0:nr, :], data=acc[0:nr, :], op0=nl.multiply, operand0=1.0 / hc)
        nisa.dma_copy(dst=out_hbm[r0 : r0 + nr, j * chunk : (j + 1) * chunk], src=acc[0:nr, :])
