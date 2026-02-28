''' Define the sublayers in encoder/decoder layer '''
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_varlen_func
# from flash_attn.flash_attn_interface import flash_attn_unpadded_qkvpacked_func, flash_attn_unpadded_func
from transformer.utils import seqlen2cu_len
class MultiHeadSelfAttention_Flash(nn.Module):
    ''' Multi-Head self Attention module with Flash Attention '''

    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        self.w_qkv = nn.Linear(d_model, 3 * n_head * d_qkv, bias=True)
        self.w_o = nn.Linear(n_head * d_qkv, d_model, bias=True)
        self.dropout_rate = dropout
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.causal = causal
    def forward(self, x, seq_lens):
        # x should be of shape (total_len, d_model)
        # seq_lens should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        drop_rate = self.dropout_rate if self.training else 0.0
        residual = x
        ################# YOUR CODE HERE #################
        # Hints: 
        # 1. use self.w_qkv to get qkv
        # 2. change seq_lens to cu_seqlens by using seqlen2cu_len function
        # 3. get max_len from seq_lens

        # Pre-Norm 修改點
        # x = self.layer_norm(x)

        # 1. 計算 QKV
        # Shape: (total_len, 3 * n_head * d_qkv)
        qkv = self.w_qkv(x)
        
        # 2. Reshape 為 FlashAttention 需要的格式: (total_len, 3, n_head, d_qkv)
        qkv_packed = qkv.reshape(-1, 3, self.n_head, self.d_qkv)
        
        # 3. 準備 cu_seqlens (Cumulative Sequence Lengths)
        # seqlen2cu_len 應該回傳 int32 類型的 Tensor，並在最前面補 0
        cu_seqlens = seqlen2cu_len(seq_lens)
        
        # 4. 獲取最大序列長度
        max_len = int(seq_lens.max().item())
        ##################################################
        
        output = flash_attn_varlen_qkvpacked_func(qkv_packed, cu_seqlens, max_len, dropout_p=drop_rate, causal=self.causal)
        output = output.reshape(-1, self.n_head * self.d_qkv)
        ################# YOUR CODE HERE ###################
        # Hints:
        # 1. use self.w_o to project output back to d_model
        # 2. apply dropout, residual connection and layer norm

        # 1. Output Projection
        output = self.w_o(output)
        
        # 2. Dropout
        output = self.dropout_layer(output)
        
        # 3. Residual Connection
        output = output + residual
        
        # 4. Layer Norm
        output = self.layer_norm(output)
        ##################################################
        return output

class MultiHeadCrossAttention_Flash(nn.Module):
    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        self.w_q = nn.Linear(d_model, n_head * d_qkv, bias=True)
        self.w_kv = nn.Linear(d_model, 2 * n_head * d_qkv, bias=True)
        self.w_o = nn.Linear(n_head * d_qkv, d_model, bias=True)
        self.dropout_layer = nn.Dropout(dropout)
        self.dropout_rate = dropout
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.causal = causal
    def forward(self, x_q, x_kv, seq_lens_q, seq_lens_kv):
        # x_q should be of shape (total, d_model)
        # x_kv should be of shape (total, d_model)
        # seq_lens_q should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        # seq_lens_kv should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        drop_rate = self.dropout_rate if self.training else 0.0 # flash attention won't change dropout rate to 0 during eval automatically
        residual = x_q
        ################# YOUR CODE HERE #################
        # Hints: 
        # 1. use self.w_q, self.w_kv to get q, k, v
        # 2. change seq_lens to cu_seqlens by using seqlen2cu_len function
        # 3. get max_len_q and max_len_kv from seq_lens_q

        # Pre-Norm 修改點
        # x_q = self.layer_norm(x_q)

        # 1. 計算 Q (來自 x_q)
        # Shape: (total_q, n_head, d_qkv)
        q = self.w_q(x_q).reshape(-1, self.n_head, self.d_qkv)
        
        # 2. 計算 K, V (來自 x_kv)
        # 先算出 KV packed: (total_kv, 2 * n_head * d_qkv)
        kv = self.w_kv(x_kv)
        # Reshape: (total_kv, 2, n_head, d_qkv)
        kv = kv.reshape(-1, 2, self.n_head, self.d_qkv)
        # 分離 K 和 V
        k = kv[:, 0] # (total_kv, n_head, d_qkv)
        v = kv[:, 1] # (total_kv, n_head, d_qkv)
        
        # 3. 準備 cu_seqlens 和 max_len
        cu_seqlens_q = seqlen2cu_len(seq_lens_q)
        cu_seqlens_kv = seqlen2cu_len(seq_lens_kv)
        
        max_len_q = int(seq_lens_q.max().item())
        max_len_kv = int(seq_lens_kv.max().item())
        ##################################################
        # output shape: (total_tokens_q, n_head, d_kv)
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_q=max_len_q,
            max_seqlen_k=max_len_kv,
            dropout_p=drop_rate,
            causal=self.causal, # flash attention will handle causal masking inside
        )
        output = output.reshape(-1, self.n_head * self.d_qkv)
        ################# YOUR CODE HERE ###################
        # Hints:
        # 1. use self.w_o to project output back to d_model
        # 2. apply dropout, residual connection and layer norm

        # 1. Output Projection
        output = self.w_o(output)
        
        # 2. Dropout
        output = self.dropout_layer(output)
        
        # 3. Residual Connection (接在 x_q 上)
        output = output + residual
        
        # 4. Layer Norm
        output = self.layer_norm(output)
        ##################################################
        return output
    
class PositionwiseFeedForward(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        # self.w_gate = nn.Linear(d_in, d_hid, bias=False) # LLaMA 等現代模型常省略 bias
        # self.w_in   = nn.Linear(d_in, d_hid, bias=False)
        # self.w_out  = nn.Linear(d_hid, d_in,  bias=False)
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        residual = x
        # --- Pre-Norm 修改點 2: 先做 Layer Norm ---
        # x = self.layer_norm(x)

        x = self.w_2(F.relu(self.w_1(x)))

        # SwiGLU 計算核心:
        # 公式: SwiGLU(x) = (SiLU(xW_gate) * xW_in) W_out
        # gate = F.silu(self.w_gate(x))
        # value = self.w_in(x)
        # x = gate * value
        # x = self.w_out(x)

        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x) # Pre-Norm 殘差連接在最後，且之後不再做 Norm

        return x
