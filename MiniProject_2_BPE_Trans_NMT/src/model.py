import math, torch
import torch.nn as nn

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

class LowResourceNMT(nn.Module):
    def __init__(self, src_v: int, tgt_v: int, d_model: int = 128, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.src_emb = nn.Embedding(src_v, d_model, padding_idx=pad_idx)
        self.tgt_emb = nn.Embedding(tgt_v, d_model, padding_idx=pad_idx)
        self.pe = SinusoidalPE(d_model)
        self.tr = nn.Transformer(d_model=d_model, nhead=4, num_encoder_layers=3,
                                 num_decoder_layers=3, dim_feedforward=256, batch_first=True)
        self.out = nn.Linear(d_model, tgt_v)
