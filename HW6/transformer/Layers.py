''' Define the Layers '''
import torch.nn as nn
from transformer.SubLayers import PositionwiseFeedForward, MultiHeadCrossAttention_Flash, MultiHeadSelfAttention_Flash
class DecoderLayer_Flash(nn.Module):
    ''' Compose with three layers using Flash Attention '''
    def __init__(self, d_model, d_inner, n_head, d_qkv, dropout=0.1):
        super(DecoderLayer_Flash, self).__init__()
        self.slf_attn = MultiHeadSelfAttention_Flash(n_head, d_model, d_qkv, dropout=dropout, causal=True)
        self.enc_attn = MultiHeadCrossAttention_Flash(n_head, d_model, d_qkv, dropout=dropout, causal=False)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, dec_input, dec_seq_lens, enc_output, enc_seq_lens):
        #################YOUR CODE HERE#################
        # 1. Self-Attention
        # 2. Encoder-Decoder Attention
        # 3. Position-wise Feed-Forward Network

        # 1. Self-Attention
        # 輸入: Decoder 當前的 hidden states
        # 遮罩: 由 FlashAttention 內部根據 causal=True 和 dec_seq_lens 自動處理
        dec_output = self.slf_attn(dec_input, dec_seq_lens)
        
        # 2. Encoder-Decoder Attention
        # Query 來自: 上一步的 dec_output
        # Key/Value 來自: enc_output (Encoder 的輸出)
        # 需要分別傳入兩者的長度資訊
        dec_output = self.enc_attn(
            x_q=dec_output, 
            x_kv=enc_output, 
            seq_lens_q=dec_seq_lens, 
            seq_lens_kv=enc_seq_lens
        )
        
        # 3. Position-wise Feed-Forward Network
        dec_output = self.pos_ffn(dec_output)
        ################################################
        return dec_output