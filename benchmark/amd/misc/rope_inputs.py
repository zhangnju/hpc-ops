"""Input builder for the rope drivers (g_rope.py): random qkv rows, paged KV cache, cos/sin cache."""

import torch

BF = torch.bfloat16
dev = "cuda"


def cos_sin_cache(max_pos, d, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))
    f = torch.outer(torch.arange(max_pos).float(), inv)
    return torch.cat([f.cos(), f.sin()], -1).to(dev)


def make_rope(num_req, is_prefill, seq, nq, nkv, d=128, blk=64, tpr=1):
    """Prefill: each req has `seq` new tokens, no cached prefix. Decode: `seq` cached + tpr new."""
    hidden = (nq + 2 * nkv) * d
    if is_prefill:
        qlen, total = seq, seq
    else:
        qlen, total = tpr, seq + tpr
    rows = num_req * qlen
    nb = (total + blk - 1) // blk
    perm = torch.randperm(num_req * nb, device=dev, dtype=torch.int32)
    kv_idx = torch.full((num_req, nb + 4), -1, dtype=torch.int32, device=dev)
    kv_idx[:, :nb] = perm.view(num_req, nb)
    qkv = torch.randn(rows, hidden, device=dev, dtype=BF)
    num_seqlen = torch.full((num_req,), total, dtype=torch.int32, device=dev)
    q_index = torch.arange(0, (num_req + 1) * qlen, qlen, dtype=torch.int32, device=dev)
    kc = torch.randn(num_req * nb, blk, nkv, d, device=dev, dtype=BF)
    vc = torch.randn(num_req * nb, blk, nkv, d, device=dev, dtype=BF)
    cs = cos_sin_cache(total + 8, d)
    # reference helpers: absolute position and cache slot of every row
    pos = (total - qlen + torch.arange(qlen, device=dev)).repeat(num_req)
    req = torch.arange(num_req, device=dev).repeat_interleave(qlen)
    slot = kv_idx[req, pos // blk].long() * blk + pos % blk
    return dict(
        qkv=qkv,
        ns=num_seqlen,
        qi=q_index,
        kc=kc,
        vc=vc,
        ki=kv_idx,
        cs=cs,
        rows=rows,
        pos=pos,
        slot=slot,
        qlen=qlen,
        nq=nq,
        nkv=nkv,
        d=d,
    )
