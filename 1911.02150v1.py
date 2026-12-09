# Shazeer, N., Fast Transformer Decoding: One Write-Head is All You Need, arXiv:1911.02150
import torch
from torch import Tensor


def dot_product_attention(q: Tensor, K: Tensor, V: Tensor) -> Tensor:
  """Dot-product attention on one query.

  Args:
      q: Query vector of shape (k,)
      K: Key matrix of shape (m, k)
      V: Value matrix of shape (m, v)

  Returns:
      Output vector attention of shape (v,)
  """
  # logits: [m]
  logits = K @ q
  # weights: [m]
  weights = torch.softmax(logits, dim=-1)
  # y: [v]
  attn = weights @ V
  return attn


def multihead_attention(
  x: Tensor,
  M: Tensor,
  P_q: Tensor,
  P_k: Tensor,
  P_v: Tensor,
  P_o: Tensor,
) -> Tensor:
  """Multi-head attention on one query.

  Args:
      x: Query vector of shape (d,)
      M: Memory matrix of shape (m, d)
      P_q: Query projection tensor of shape (h, d, k)
      P_k: Key projection tensor of shape (h, d, k)
      P_v: Value projection tensor of shape (h, d, v)
      P_o: Output projection tensor of shape (h, d, v)

  Returns:
      Output vector y of shape (d,)
  """
  # q: [h, 1, k]
  q = x.unsqueeze(0) @ P_q
  # K: [h, m, k]
  K = M @ P_k
  # V: [h, m, v]
  V = M @ P_v
  # logits: [h, 1, m]
  logits = q @ K.transpose(-1, -2)
  # weights: [h, 1, m]
  weights = torch.softmax(logits, dim=-1)
  # o: [h, 1, v]
  o = weights @ V
  # y: [d]
  y = (o @ P_o.transpose(-1, -2)).sum(dim=0).squeeze()
  return y


def multihead_attention_batched(
  X: Tensor,
  M: Tensor,
  mask: Tensor,
  P_q: Tensor,
  P_k: Tensor,
  P_v: Tensor,
  P_o: Tensor,
) -> Tensor:
  """Batched multi-head attention.

  Args:
      X: Input sequence tensor of shape (b, n, d)
      M: Memory sequence tensor of shape (b, m, d)
      mask: Attention mask tensor of shape (b, h, n, m)
      P_q: Query projection tensor of shape (h, d, k)
      P_k: Key projection tensor of shape (h, d, k)
      P_v: Value projection tensor of shape (h, d, v)
      P_o: Output projection tensor of shape (h, d, v)

  Returns:
      Output tensor Y of shape (b, n, d)
  """
  # Q: [b, h, n, k]
  Q = X.unsqueeze(1) @ P_q
  # K: [b, h, m, k]
  K = M.unsqueeze(1) @ P_k
  # V: [b, h, m, v]
  V = M.unsqueeze(1) @ P_v
  # logits: [b, h, n, m]
  logits = Q @ K.transpose(-1, -2)
  # weights: [b, h, n, m]
  weights = torch.softmax(logits + mask, dim=-1)
  # O: [b, h, n, v]
  O = weights @ V
  # Y: [b, n, d]
  Y = (O @ P_o.transpose(-1, -2)).sum(dim=1)
  return Y


def multihead_self_attention_incremental(
  x: Tensor,
  prev_K: Tensor,
  prev_V: Tensor,
  P_q: Tensor,
  P_k: Tensor,
  P_v: Tensor,
  P_o: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
  """Multi-head self-attention for a single incremental decoding step.

  Args:
      x: Input step tensor of shape (b, d)
      prev_K: Cached key tensor of shape (b, h, m, k)
      prev_V: Cached value tensor of shape (b, h, m, v)
      P_q: Query projection tensor of shape (h, d, k)
      P_k: Key projection tensor of shape (h, d, k)
      P_v: Value projection tensor of shape (h, d, v)
      P_o: Output projection tensor of shape (h, d, v)

  Returns:
      Tuple containing:
          - y: Step output tensor of shape (b, d)
          - new_K: Updated key cache of shape (b, h, m + 1, k)
          - new_V: Updated value cache of shape (b, h, m + 1, v)
  """
  # q: [b, h, 1, k]
  q = x.unsqueeze(1) @ P_q
  # k_step: [b, h, 1, k]
  k_step = x.unsqueeze(1) @ P_k
  # v_step: [b, h, 1, v]
  v_step = x.unsqueeze(1) @ P_v
  # new_K: [b, h, m + 1, k]
  new_K = torch.cat([prev_K, k_step], dim=2)
  # new_V: [b, h, m + 1, v]
  new_V = torch.cat([prev_V, v_step], dim=2)
  # logits: [b, h, 1, m + 1]
  logits = q @ new_K.transpose(-1, -2)
  # weights: [b, h, 1, m + 1]
  weights = torch.softmax(logits, dim=-1)
  # o: [b, h, 1, v]
  o = weights @ new_V
  # y: [b, d]
  y = (o @ P_o.transpose(-1, -2)).sum(dim=1).squeeze(1)
  return y, new_K, new_V


def multiquery_attention_batched(
  X: Tensor,
  M: Tensor,
  mask: Tensor,
  P_q: Tensor,
  P_k: Tensor,
  P_v: Tensor,
  P_o: Tensor,
) -> Tensor:
  """Batched multi-query attention (shared keys and values across heads).

  Args:
      X: Input sequence tensor of shape (b, n, d)
      M: Memory sequence tensor of shape (b, m, d)
      mask: Attention mask tensor of shape (b, h, n, m)
      P_q: Query projection tensor of shape (h, d, k)
      P_k: Shared key projection matrix of shape (d, k)
      P_v: Shared value projection matrix of shape (d, v)
      P_o: Output projection tensor of shape (h, d, v)

  Returns:
      Output tensor Y of shape (b, n, d)
  """
  # Q: [b, h, n, k]
  Q = X.unsqueeze(1) @ P_q
  # K: [b, m, k]
  K = M @ P_k
  # V: [b, m, v]
  V = M @ P_v
  # logits: [b, h, n, m]
  logits = Q @ K.transpose(-1, -2).unsqueeze(1)
  # weights: [b, h, n, m]
  weights = torch.softmax(logits + mask, dim=-1)
  # O: [b, h, n, v]
  O = weights @ V.unsqueeze(1)
  # Y: [b, n, d]
  Y = (O @ P_o.transpose(-1, -2)).sum(dim=1)
  return Y


def multiquery_self_attention_incremental(
  x: Tensor,
  prev_K: Tensor,
  prev_V: Tensor,
  P_q: Tensor,
  P_k: Tensor,
  P_v: Tensor,
  P_o: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
  """Multi-query self-attention for a single incremental decoding step.

  Args:
      x: Input step tensor of shape (b, d)
      prev_K: Cached shared key tensor of shape (b, m, k)
      prev_V: Cached shared value tensor of shape (b, m, v)
      P_q: Query projection tensor of shape (h, d, k)
      P_k: Shared key projection matrix of shape (d, k)
      P_v: Shared value projection matrix of shape (d, v)
      P_o: Output projection tensor of shape (h, d, v)

  Returns:
      Tuple containing:
          - y: Step output tensor of shape (b, d)
          - new_K: Updated shared key cache of shape (b, m + 1, k)
          - new_V: Updated shared value cache of shape (b, m + 1, v)
  """
  # q: [b, h, 1, k]
  q = x.unsqueeze(1) @ P_q
  # k_step: [b, 1, k]
  k_step = (x @ P_k).unsqueeze(1)
  # v_step: [b, 1, v]
  v_step = (x @ P_v).unsqueeze(1)
  # new_K: [b, m + 1, k]
  new_K = torch.cat([prev_K, k_step], dim=1)
  # new_V: [b, m + 1, v]
  new_V = torch.cat([prev_V, v_step], dim=1)
  # logits: [b, h, 1, m + 1]
  logits = q @ new_K.transpose(-1, -2).unsqueeze(1)
  # weights: [b, h, 1, m + 1]
  weights = torch.softmax(logits, dim=-1)
  # o: [b, h, 1, v]
  o = weights @ new_V.unsqueeze(1)
  # y: [b, d]
  y = (o @ P_o.transpose(-1, -2)).sum(dim=1).squeeze(1)
  return y, new_K, new_V
