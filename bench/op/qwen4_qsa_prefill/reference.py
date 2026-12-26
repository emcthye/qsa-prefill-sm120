"""Specification of the Qwen4-35B-A3B sparse attention (QSA) prefill call. The reference is the contract.

For query row r at position p (seq_len = p + 1, visible = seq_len // 4 complete blocks):
  tokens(r) = { 4 b + j : b in the first min(visible, 512) entries of indices[r] with b >= 0, j = 0..3 }
              plus the open group's causal tail { 4 visible, ..., p }  (0 to 3 tokens)
  each token t lives at row  block_table[req, t // 1088] * 1088 + t % 1088  of kv viewed as [rows, 1024]:
  K of KV head h = row[h*512 : h*512+256], V of KV head h = row[h*512+256 : h*512+512] (elements)
  query head i uses KV head i // 8
  o[r, i] = softmax_t( q[r, i] . K_t / 16 ) . V_t        (fp32; a row with no tokens gives 0)
  a row with token_to_req[r] < 0 is padding (vLLM's start-up warm-up sends such rows): it reads nothing (not
  block_table, not kv, whatever its indices and position) and gives 0
  out[r, i] = bf16( float(bf16(o[r, i])) * sigmoid(output_gate[r, i]) )
The bf16 rounding of o before the gate is what vLLM's kernel does (it gates in fp32 after rounding).
Shapes: q (n, 16, 256) bf16; kv (blocks, 1088, 1024) bf16; indices (n, 512) int32; positions (n,) int64;
block_table (1, blocks) int32; token_to_req (n,) int32; output_gate (n, 16, 256) bf16. Returns out (n, 16, 256) bf16.
Computed in fp32 in chunks of rows; it is the specification, not a baseline.
"""
import torch
import torch.nn as nn

HQ, HKV, D, PAGE, RATIO, TOPK_BLOCKS = 16, 2, 256, 1088, 4, 512
WIDTH = TOPK_BLOCKS * RATIO + RATIO - 1


def selected_rows(indices, positions, block_table, token_to_req):
    """Flat kv row of every selection column (n, 2051) and its validity, by the rule in the docstring."""
    cols = torch.arange(WIDTH, device=indices.device)
    seq = (positions + 1).clamp_min(0)[:, None]
    visible = seq // RATIO
    expanded = visible.clamp_max(TOPK_BLOCKS) * RATIO
    tail_start = visible * RATIO
    is_exp = cols[None, :] < expanded
    blk = torch.gather(indices.long(), 1, (cols // RATIO).clamp_max(TOPK_BLOCKS - 1)[None, :].expand(len(indices), -1))
    tok = torch.where(is_exp, blk * RATIO + cols % RATIO, tail_start + (cols[None, :] - expanded))
    valid = torch.where(is_exp, blk >= 0, (cols[None, :] - expanded) < (seq - tail_start))
    valid = valid & (token_to_req >= 0)[:, None]                 # padding rows read nothing
    tok = tok.clamp_min(0)
    page = block_table[token_to_req.long().clamp_min(0)[:, None], (tok // PAGE).clamp_max(block_table.shape[1] - 1)].long()
    return page * PAGE + tok % PAGE, valid


class Model(nn.Module):
    def __init__(self, chunk: int = 128) -> None:
        super().__init__()
        self.chunk = chunk

    def forward(self, q, kv, indices, positions, block_table, token_to_req, output_gate):
        n = q.shape[0]
        flat = kv.view(-1, HKV, 2, D)
        out = torch.empty_like(q)
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk)
            rows, valid = selected_rows(indices[s:e], positions[s:e], block_table, token_to_req[s:e])
            g = flat[rows].float()                                    # (R, W, HKV, 2, D)
            k, v = g[:, :, :, 0], g[:, :, :, 1]                      # (R, W, HKV, D)
            qq = q[s:e].float().view(e - s, HKV, HQ // HKV, D)
            sc = torch.einsum("rhgd,rwhd->rhgw", qq, k) / D ** 0.5
            sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
            p = torch.softmax(sc, dim=-1).nan_to_num(0.0)
            o = torch.einsum("rhgw,rwhd->rhgd", p, v).reshape(e - s, HQ, D)
            o = o.to(torch.bfloat16).float() * torch.sigmoid(output_gate[s:e].float())
            out[s:e] = o.to(torch.bfloat16)
        return out
