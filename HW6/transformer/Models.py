''' Define the Transformer model '''
from multiprocessing import context
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional
from transformer.Layers import DecoderLayer_Flash
from transformer.utils import *
from transformer.Const import *
from peft import LoraConfig, get_peft_model
class PositionalEncoding(nn.Module):

    def __init__(self, d_hid, n_position=200):
        super(PositionalEncoding, self).__init__()

        # Not a parameter
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(n_position, d_hid))

    def _get_sinusoid_encoding_table(self, n_position, d_hid):
        ''' Sinusoid position encoding table '''
        # TODO: make it with torch instead of numpy

        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x, seq_lens=None):
        if seq_lens is None:
            return x + self.pos_table[:, :x.size(1)].clone().detach()

        seq_lens = seq_lens.to(device=x.device, dtype=torch.long)
        total_seq_len = int(seq_lens.sum().item())
        if total_seq_len != x.size(0):
            raise ValueError(
                f"Packed sequence length mismatch: got {x.size(0)} tokens, "
                f"but seq_lens sum to {total_seq_len}."
            )

        seq_starts = torch.cumsum(seq_lens, dim=0) - seq_lens
        token_seq_ids = torch.arange(seq_lens.size(0), device=x.device).repeat_interleave(seq_lens)
        seq_offsets = seq_starts[token_seq_ids]
        position_ids = torch.arange(total_seq_len, device=x.device) - seq_offsets

        max_pos = int(position_ids.max().item())
        if max_pos >= self.pos_table.size(1):
            raise ValueError(
                f"Requested position {max_pos} exceeds available sinusoid size {self.pos_table.size(1)}."
            )

        pos_emb = self.pos_table[:, position_ids, :].squeeze(0)
        return x + pos_emb
    
class Decoder(nn.Module):
    ''' A decoder model with self attention mechanism. '''

    def __init__(
            self, n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, n_position=200, dropout=0.1, flash_attn=True):

        super().__init__()

        self.trg_word_emb = nn.Embedding(n_trg_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.dropout = nn.Dropout(p=dropout)
        self.flash_attn = flash_attn
        self.layer_stack = nn.ModuleList([
            DecoderLayer_Flash(d_model, d_inner, n_head, d_k, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.d_model = d_model

    def forward(self, trg_seq, trg_mask, enc_output, src_mask):
        ######### YOUR CODE STARTS HERE #########
        # HINTS:
        # 1. IF flash_attn is True, trg_mask and src_mask are SEQ_LEN tensors.
        # 2. Process will be embedding -> positional encoding -> dropout -> decoder layers -> layer norm
        # 1. Word Embedding
        x = self.trg_word_emb(trg_seq)

        # 2. Positional Encoding
        # 將 trg_mask (長度資訊) 傳入以計算正確的位置索引 (針對 Packed Sequence)
        x = self.position_enc(x, seq_lens=trg_mask)
        
        # 3. Dropout
        x = self.dropout(x)

        # 4. Decoder Layers (Stack)
        # 假設您的 DecoderLayer_Flash 支援傳入長度資訊 (FlashAttention 介面)
        for layer in self.layer_stack:
            x = layer(
                dec_input=x, 
                enc_output=enc_output, 
                dec_seq_lens=trg_mask, # FlashAttention 使用長度 (cu_seqlens由內部或這裡處理)
                enc_seq_lens=src_mask
            )

        # 5. Layer Norm
        dec_output = self.layer_norm(x)
        #########################################
        return dec_output
from transformers import ModernBertModel, AutoTokenizer
from transformer.Const import *
class Seq2SeqModelWithFlashAttn(nn.Module):
    def __init__(
        self,
        transformer_model_path: str = "answerdotai/ModernBERT-base",
        freeze_encoder: bool = True,
        weight_dtype: Optional[torch.dtype] = torch.bfloat16,
        use_lora: bool = True
    ):
        super().__init__()
        encoder_kwargs = {}
        # if weight_dtype is not None:
        #     encoder_kwargs["torch_dtype"] = weight_dtype
        # self.encoder = ModernBertModel.from_pretrained(transformer_model_path, **encoder_kwargs)
        self.encoder = ModernBertModel.from_pretrained(
            transformer_model_path, 
            torch_dtype=weight_dtype,      # 明確指定權重型別 (解決 float32 錯誤)
            attn_implementation="flash_attention_2", # 明確指定使用 FA2
            **encoder_kwargs
        )
        # ==========================================
        # 在這裡做 LoRA (只針對 Encoder)
        # ==========================================
        if use_lora:
            print("正在為 Encoder 套用 LoRA...")
            lora_config = LoraConfig(
                r=8,              # Rank
                lora_alpha=16,    # Alpha
                # target_modules="all-linear", 
                # target_modules=["Wqkv", "out_proj"],
                target_modules=["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"],
                lora_dropout=0.1,
                bias="none",
                task_type="FEATURE_EXTRACTION" # 因為我們是用 Encoder 做特徵提取
            )
            
            # 這行代碼會自動凍結 Encoder 的主體，只開放 LoRA 參數
            self.encoder = get_peft_model(self.encoder, lora_config)
            
            # 打印一下確認 trainable params
            self.encoder.print_trainable_parameters()

        self.tokenizer = AutoTokenizer.from_pretrained(transformer_model_path)
        self.decoder = Decoder(
            n_trg_vocab=len(self.tokenizer),
            d_word_vec=768,
            # n_layers=12,
            n_layers=4,
            n_head=12,
            d_k=768 // 12,
            d_v=768 // 12,
            d_model=768,
            # d_inner=768 * 2,
            d_inner=768 * 4,
            pad_idx=self.tokenizer.pad_token_id,
            n_position=MAX_TARGET_LEN,
            dropout=0.1,
            flash_attn=True)
        self.output_projection = nn.Linear(768, len(self.tokenizer), bias=False)
        self._cast_modules_to_dtype(weight_dtype)
        self._tie_decoder_embeddings()
        if freeze_encoder:
            if use_lora:
                print("使用 LoRA，跳過手動凍結 Encoder (交給 PEFT 管理)。")
            else:
                print("未使用 LoRA，手動凍結 Encoder 所有參數。")
                for param in self.encoder.parameters():
                    param.requires_grad = False
        self.weight_dtype = weight_dtype
    def forward(self, src_input_ids, trg_input_ids, src_seq_len, trg_seq_len):
        # src_input_ids: (Total_Tokens, ) - Packed
        # trg_input_ids: (Total_Tokens, ) - Packed
        
        # =====================================================
        # 1. 將 Packed Input 還原為 Padded Batch (給 Encoder 用)
        # =====================================================
        
        # 切分 Packed Tensor
        # src_input_list = torch.split(src_input_ids, src_seq_len.tolist())
        
        # # 進行 Padding
        # # 確保使用 tokenizer 的 pad_token_id
        # pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        # padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        #     src_input_list, 
        #     batch_first=True, 
        #     padding_value=pad_id
        # ) # Shape: (Batch_Size, Max_Src_Len)
        
        # # 建立 Attention Mask (1 for valid, 0 for pad)
        # attention_mask = (padded_input_ids != pad_id).long()

        # # =====================================================
        # # 2. Encoder Forward (使用 Padded Input)
        # # =====================================================
        # with torch.no_grad():
        #     enc_outputs = self.encoder(
        #         input_ids=padded_input_ids,
        #         attention_mask=attention_mask
        #     )
            
        #     last_hidden_state = enc_outputs.last_hidden_state # Shape: (Batch_Size, Max_Src_Len, Hidden_Dim)
        
        # # =====================================================
        # # 3. 將 Encoder Output 壓回 Packed Sequence (給 Decoder 用)
        # # =====================================================
        # # 我們利用 attention_mask 將 padding 的部分濾掉，還原成 (Total_Tokens, Hidden_Dim)
        # enc_output = last_hidden_state[attention_mask.bool()] 
        
        # # 安全檢查：確保壓回去後的長度跟原本的 Packed Input 一樣
        # assert enc_output.size(0) == src_input_ids.size(0), \
        #     f"Shape mismatch: Re-packed encoder output {enc_output.size()} != Original src input {src_input_ids.size()}"

        dummy_mask = torch.tensor(1, device=src_input_ids.device)
        bsz = src_seq_len.size(0)
        src_cu_seqlens = seqlen2cu_len(src_seq_len)
        max_src_len = src_seq_len.max().item()
        enc_outputs = self.encoder(
            input_ids=src_input_ids,
            attention_mask=dummy_mask,
            cu_seqlens=src_cu_seqlens,
            max_seqlen=max_src_len,
            batch_size=bsz
        )
        enc_output = enc_outputs["last_hidden_state"] # shape: (total_src_seq_len, d_model)
        assert enc_output.size(0) == src_input_ids.size(0), (enc_output.size(), src_input_ids.size())

        # =====================================================
        # 4. Decoder Forward (保持 Packed 模式)
        # =====================================================
        dec_output = self.decoder(
            trg_seq=trg_input_ids,
            trg_mask=trg_seq_len,
            enc_output=enc_output,
            src_mask=src_seq_len
        )
        
        # Project to vocabulary
        logits = self.output_projection(dec_output)
        return logits
    
    def top_k_top_p_filtering(
        self,
        logits: torch.Tensor,
        top_k,
        top_p
    ) -> torch.Tensor:
        # logits: (bsz, vocab_size)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        filter_value: float = -float('Inf')
        vocab_size = logits.size(-1)
        if top_k > 0 and top_k < vocab_size:
            ############# YOUR CODE STARTS HERE #############
            # HINT:
            # USE torch.topk TO GET THE TOP-K LOGITS AND SET OTHERS TO filter_value
            # 1. 找出 Top-K 的值
            top_k_values, _ = torch.topk(logits, top_k)
            
            # 2. 找出第 K 個值作為閥值 (Min value allowed)
            # top_k_values shape: [batch, k] -> 取最後一欄即為最小的 top-k 值
            min_values = top_k_values[:, -1].unsqueeze(-1)
            
            # 3. 將小於閥值的 logits 設為 -inf
            logits = torch.where(
                logits < min_values,
                torch.full_like(logits, filter_value),
                logits
            )
            ###############################################
            
        
        if 0.0 < top_p < 1.0:
            ############# YOUR CODE STARTS HERE #############
            # HINTS:
            # 1. USE torch.sort TO SORT THE LOGITS
            # 2. CALCULATE SOFTMAX PROBABILITIES UNDER FILTERED LOGITS
            # 3. CALCULATE CUMULATIVE PROBABILITIES
            # 4. SET LOGITS WITH CUMULATIVE PROBABILITIES > top_p TO filter_value
            # 1. 對 Logits 進行降序排列
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            
            # 2. 計算累積機率 (Softmax -> Cumsum)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

            # 3. 決定哪些需要移除 (累積機率 > top_p 的部分)
            # 我們需要保留第一個超過 top_p 的 token，所以將 mask 向右移一位
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            # 4. 將移除的索引映射回原本的 logits 順序
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            
            # 5. 執行過濾
            logits = logits.masked_fill(indices_to_remove, filter_value)
            ###############################################
        return logits # YOU NEED TO RETURN THE FILTERED RAW LOGITS, NOT PROBABILITIES
            
    # def generate(
    #     self,
    #     input_ids: torch.Tensor,
    #     src_seq_len: torch.Tensor,
    #     generation_limit: int,
    #     sampling: bool = False,
    #     top_k: int = 10,
    #     top_p: float = 0.9,
    # ) -> List[str]:
    #     device = self.output_projection.weight.device
    #     src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
    #     bsz = src_seq_len.size(0)
    #     # 1. 決定起始 Token (Start Token)
    #     # ModernBERT 通常使用 cls_token_id 作為句子的開始
    #     start_token_id = self.tokenizer.cls_token_id
    #     if start_token_id is None:
    #         start_token_id = self.tokenizer.bos_token_id
            
    #     # 2. 初始化 sequences
    #     # 建立一個列表，每個元素都是一個只包含 [Start_Token] 的 Tensor
    #     # sequences: List[Tensor]
    #     sequences = [
    #         torch.tensor([start_token_id], device=device, dtype=torch.long) 
    #         for _ in range(bsz)
    #     ]
        
    #     # 3. 初始化 finished 標記
    #     # 用來記錄哪些 batch 中的句子已經生成完畢 (遇到 [SEP] 或 [EOS])
    #     finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    #     for _ in range(generation_limit):
    #         ############### YOUR CODE STARTS HERE #############
    #         # HINTS:
    #         # 1. PREPARE trg_input_ids AND trg_seq_len FROM sequences
    #         # 2. CALL THE DECODER AND OUTPUT PROJECTION TO GET next_token_logits
    #         # 3. APPLY top_k_top_p_filtering IF sampling IS True
    #         # 4. UPDATE sequences AND finished FLAGS
    #         # 1. 準備 trg_input_ids (Flattened) 和 trg_seq_len
    #         # 將目前的 sequences (List[Tensor]) 串接成一個 1D Tensor
    #         trg_input_ids = torch.cat(sequences)
            
    #         # 計算每個句子的當前長度
    #         trg_seq_len = torch.tensor([len(s) for s in sequences], device=device, dtype=torch.int32)
            
    #         # 2. 呼叫模型 Forward
    #         # 這裡我們重新計算整個序列的 logits
    #         logits = self.forward(input_ids, trg_input_ids, src_seq_len, trg_seq_len)
            
    #         # 3. 提取下一個 Token 的 Logits
    #         # 我們只需要每個 sequence 「最後一個位置」的 logit
    #         # 計算累積長度來找到每個句子的結束索引
    #         # 例如長度 [2, 3] -> cumsum [2, 5] -> 索引 [1, 4]
    #         cu_len = torch.cumsum(trg_seq_len, dim=0)
    #         last_token_indices = cu_len - 1
            
    #         next_token_logits = logits[last_token_indices] # Shape: [Batch_Size, Vocab_Size]
    #         ###################################################

    #         if finished.any():
    #             next_token_logits[finished] = -float("inf")
    #             next_token_logits[
    #                 finished, self.tokenizer.pad_token_id
    #             ] = 0.0  # keep PAD sticky

    #         if sampling:
    #             filtered_logits = self.top_k_top_p_filtering(
    #                 next_token_logits,
    #                 top_k=top_k,
    #                 top_p=top_p,
    #             )
    #             probabilities = torch.softmax(filtered_logits, dim=-1)
    #             next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
    #         else:
    #             next_token = torch.argmax(next_token_logits, dim=-1)

    #         for idx in range(bsz):
    #             if finished[idx]:
    #                 continue
    #             sequences[idx] = torch.cat(
    #                 [sequences[idx], next_token[idx].view(1)]
    #             )
    #             if next_token[idx].item() == self.tokenizer.sep_token_id:
    #                 finished[idx] = True

    #         if bool(torch.all(finished)):
    #             break

    #     output_text: List[str] = []
    #     for seq in sequences:
    #         tokens = seq.tolist()
    #         if self.tokenizer.sep_token_id in tokens:
    #             tokens = tokens[: tokens.index(self.tokenizer.sep_token_id)]
    #         output_text.append(self.tokenizer.decode(tokens, skip_special_tokens=True))
    #     return output_text
    def generate(
        self,
        input_ids: torch.Tensor,
        src_seq_len: torch.Tensor,
        generation_limit: int,
        sampling: bool = False,
        top_k: int = 10,
        top_p: float = 0.9,
    ) -> List[str]:
        device = self.output_projection.weight.device
        src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
        bsz = src_seq_len.size(0)

        # 1. Encoder Forward (只做一次)
        src_input_list = torch.split(input_ids, src_seq_len.tolist())
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(src_input_list, batch_first=True, padding_value=pad_id) 
        attention_mask = (padded_input_ids != pad_id).long()

        with torch.no_grad():
            enc_outputs = self.encoder(input_ids=padded_input_ids, attention_mask=attention_mask)
            last_hidden_state = enc_outputs.last_hidden_state
        
        enc_output = last_hidden_state[attention_mask.bool()] 

        # 初始化
        start_token_id = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else self.tokenizer.bos_token_id
        sequences = [torch.tensor([start_token_id], device=device, dtype=torch.long) for _ in range(bsz)]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(generation_limit):
            trg_input_ids = torch.cat(sequences)
            trg_seq_len = torch.tensor([len(s) for s in sequences], device=device, dtype=torch.int32)
            
            # 2. Decoder Forward (取出 Hidden States)
            dec_output = self.decoder(
                trg_seq=trg_input_ids,
                trg_mask=trg_seq_len,
                enc_output=enc_output,
                src_mask=src_seq_len
            ) # Shape: (Total_Tokens, Hidden_Dim)
            
            # =====================================================
            # 關鍵優化：只投影最後一個 Token (Slicing BEFORE Projection)
            # =====================================================
            # 找出每個句子最後一個 token 在 flattened array 中的 index
            cu_len = torch.cumsum(trg_seq_len, dim=0)
            last_token_indices = cu_len - 1
            
            # 只取出最後一個 token 的 hidden state
            # Shape: (Batch_Size, Hidden_Dim)
            last_token_hidden = dec_output[last_token_indices]
            
            # 3. 投影層
            # Shape: (Batch_Size, Vocab_Size)
            next_token_logits = self.output_projection(last_token_hidden)
            
            # =====================================================

            if finished.any():
                next_token_logits[finished] = -float("inf")
                next_token_logits[finished, self.tokenizer.pad_token_id] = 0.0

            if sampling:
                filtered_logits = self.top_k_top_p_filtering(next_token_logits, top_k=top_k, top_p=top_p)
                probabilities = torch.softmax(filtered_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1)

            for idx in range(bsz):
                if finished[idx]:
                    continue
                sequences[idx] = torch.cat([sequences[idx], next_token[idx].view(1)])
                if next_token[idx].item() == self.tokenizer.sep_token_id:
                    finished[idx] = True

            if bool(torch.all(finished)):
                break

        output_text: List[str] = []
        for seq in sequences:
            tokens = seq.tolist()
            if len(tokens) > 0 and tokens[0] == start_token_id:
                tokens = tokens[1:] # 移除 BOS
            if self.tokenizer.sep_token_id in tokens:
                tokens = tokens[: tokens.index(self.tokenizer.sep_token_id)]
            output_text.append(self.tokenizer.decode(tokens, skip_special_tokens=True))
        return output_text
    
    def generate_beam(
        self,
        input_ids: torch.Tensor,
        src_seq_len: torch.Tensor,
        generation_limit: int,
        beam_size: int = 3,
        length_penalty: float = 1.0
    ) -> List[str]:
        device = self.output_projection.weight.device
        src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
        # 強制確認 Batch Size
        batch_size = src_seq_len.size(0)
        
        # ==========================================
        # 1. Encoder Forward
        # ==========================================
        src_input_list = torch.split(input_ids, src_seq_len.tolist())
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(src_input_list, batch_first=True, padding_value=pad_id)
        attention_mask = (padded_input_ids != pad_id).long()

        with torch.no_grad():
            enc_outputs = self.encoder(input_ids=padded_input_ids, attention_mask=attention_mask)
            if isinstance(enc_outputs, dict) or hasattr(enc_outputs, 'last_hidden_state'):
                 last_hidden_state = enc_outputs.last_hidden_state
            else:
                 last_hidden_state = enc_outputs

        # 擴張 Encoder Output
        # (Batch*Beam, Max_Len, Hidden)
        enc_output_expanded = last_hidden_state.repeat_interleave(beam_size, dim=0)
        # (Batch*Beam, )
        src_seq_len_expanded = src_seq_len.repeat_interleave(beam_size, dim=0)

        # 製作 Packed Encoder Output
        max_src_len = enc_output_expanded.size(1)
        mask_indices = torch.arange(max_src_len, device=device).unsqueeze(0) < src_seq_len_expanded.unsqueeze(1)
        packed_enc_output = enc_output_expanded[mask_indices]

        # ==========================================
        # 2. 初始化 Beam (預先分配記憶體優化)
        # ==========================================
        start_token_id = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else self.tokenizer.bos_token_id
        
        # 預先建立一個夠大的 Tensor 來放生成的 Token，避免迴圈內一直 cat
        # Shape: (Batch*Beam, Max_Gen_Len)
        # 初始填入 Pad ID
        generated_tokens = torch.full((batch_size * beam_size, generation_limit + 1), pad_id, dtype=torch.long, device=device)
        generated_tokens[:, 0] = start_token_id
        
        # 紀錄目前的長度
        cur_len = 1
        
        beam_scores = torch.zeros((batch_size, beam_size), device=device)
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view(-1)
        
        finished_beams = [[] for _ in range(batch_size)]

        for step in range(generation_limit):
            # 準備輸入：取出目前為止生成的序列
            # Shape: (Batch*Beam, cur_len)
            current_sequences = generated_tokens[:, :cur_len]
            current_bsz = current_sequences.size(0)

            # 準備 Mask 與 Flatten Input
            trg_seq_len = torch.tensor([cur_len] * current_bsz, device=device, dtype=torch.int32)
            trg_input_ids = current_sequences.reshape(-1) # Flatten

            # Decoder Forward
            dec_output = self.decoder(
                trg_seq=trg_input_ids,
                trg_mask=trg_seq_len,
                enc_output=packed_enc_output,
                src_mask=src_seq_len_expanded
            )

            # 取最後一個 Token
            last_token_indices = torch.arange(current_bsz, device=device) * cur_len + (cur_len - 1)
            last_token_hidden = dec_output[last_token_indices]
            
            # Logits
            logits = self.output_projection(last_token_hidden)
            repetition_penalty = 1.2 # 設定懲罰係數 (1.2 是推薦值)
            
            if repetition_penalty != 1.0:
                # current_sequences: (Batch*Beam, cur_len)
                # 為了向量化操作，我們使用 scatter 或者迴圈
                # 這裡使用 scatter 是最快的 GPU 做法
                
                # 1. 建立一個與 logits 形狀相同的 score 矩陣，取出對應位置的分數
                #    這一步是為了找出 "已經生成過的 token" 在 logits 裡的原始分數
                score = torch.gather(logits, 1, current_sequences)

                # 2. 應用懲罰
                #    如果分數 < 0: 分數 * penalty (變得更負)
                #    如果分數 > 0: 分數 / penalty (變得更小)
                score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)

                # 3. 將懲罰後的分數寫回 logits
                logits.scatter_(1, current_sequences, score)
            log_probs = torch.log_softmax(logits, dim=-1)
            
            # Beam Selection
            vocab_size = log_probs.size(-1)
            next_scores = beam_scores.unsqueeze(-1) + log_probs
            next_scores = next_scores.view(batch_size, -1)
            
            topk_scores, topk_indices = torch.topk(next_scores, beam_size * 2, dim=1)
            
            beam_indices = topk_indices // vocab_size
            token_indices = topk_indices % vocab_size
            
            next_beam_scores = []
            
            # 用來暫存下一輪要放在 generated_tokens 的內容
            # 為了避免複雜的 tensor index 操作，這裡用 list 收集後再一次 stack
            # 但為了速度，我們只收集 "上一輪的 beam index" 和 "新的 token"
            batch_next_beam_indices = [] # 紀錄每個位置來自哪個舊 beam
            batch_next_tokens = []       # 紀錄新 token
            
            for batch_idx in range(batch_size):
                valid_candidates = 0
                for i in range(beam_size * 2):
                    if valid_candidates >= beam_size:
                        break
                    
                    # 這是 "Batch 內的第幾個 beam"
                    local_beam_idx = beam_indices[batch_idx, i] 
                    # 這是 "全域的 beam index" (考慮到 batch)
                    global_beam_idx = batch_idx * beam_size + local_beam_idx
                    
                    token_id = token_indices[batch_idx, i]
                    score = topk_scores[batch_idx, i].item()
                    
                    if token_id.item() == self.tokenizer.sep_token_id:
                        full_seq = generated_tokens[global_beam_idx, :cur_len]
                        final_score = score / (len(full_seq) ** length_penalty)
                        finished_beams[batch_idx].append((full_seq, final_score))
                    else:
                        batch_next_beam_indices.append(global_beam_idx)
                        batch_next_tokens.append(token_id)
                        next_beam_scores.append(score)
                        valid_candidates += 1
                
                # 補齊 (Fallback)
                while len(batch_next_tokens) < (batch_idx + 1) * beam_size:
                    batch_next_beam_indices.append(batch_next_beam_indices[-1])
                    batch_next_tokens.append(batch_next_tokens[-1])
                    next_beam_scores.append(-1e9)
            
            # 更新狀態
            beam_scores = torch.tensor(next_beam_scores, device=device)
            
            # 關鍵優化：直接在 Tensor 上操作，而不是 cat
            # 1. 根據 beam indices 選出舊的序列
            select_indices = torch.tensor(batch_next_beam_indices, device=device, dtype=torch.long)
            new_tokens_tensor = torch.tensor(batch_next_tokens, device=device, dtype=torch.long)
            
            # 2. 將舊序列複製到新的緩衝區前段 (In-place copy)
            # 這裡其實可以直接覆蓋 generated_tokens，因為我們是同步更新
            # 先取出要保留的歷史
            history = generated_tokens[select_indices, :cur_len]
            
            # 3. 寫入歷史
            generated_tokens[:, :cur_len] = history
            # 4. 寫入新 Token
            generated_tokens[:, cur_len] = new_tokens_tensor
            
            cur_len += 1
            
            if all(len(fb) >= beam_size for fb in finished_beams):
                break

        # 整理輸出
        final_output_text = []
        for batch_idx in range(batch_size):
            current_beams = generated_tokens[batch_idx * beam_size : (batch_idx + 1) * beam_size, :cur_len]
            current_scores = beam_scores[batch_idx * beam_size : (batch_idx + 1) * beam_size]
            
            for seq, score in zip(current_beams, current_scores):
                finished_beams[batch_idx].append((seq, score.item() / (len(seq) ** length_penalty)))
            
            best_seq, _ = max(finished_beams[batch_idx], key=lambda x: x[1])
            tokens = best_seq.tolist()
            if self.tokenizer.sep_token_id in tokens:
                tokens = tokens[: tokens.index(self.tokenizer.sep_token_id)]
            if len(tokens) > 0 and tokens[0] == start_token_id:
                tokens = tokens[1:]
                
            final_output_text.append(self.tokenizer.decode(tokens, skip_special_tokens=True))

        return final_output_text

    def _cast_modules_to_dtype(self, dtype: Optional[torch.dtype]) -> None:
        if dtype is None:
            return
        self.encoder.to(dtype=dtype)
        self.decoder.to(dtype=dtype)
        self.output_projection.to(dtype=dtype)

    def _tie_decoder_embeddings(self) -> None:
        # Initialize decoder embeddings with encoder embeddings and decoder embeddings tie to output projection layer
        with torch.no_grad():
            self.decoder.trg_word_emb.weight.copy_(
                self.encoder.embeddings.tok_embeddings.weight
            )
        self.output_projection.weight = self.decoder.trg_word_emb.weight
