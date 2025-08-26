import torch
import torch.nn as nn
import torch.nn.functional as F

# Replaces FeatureFusion with attention-based fusion
class AttentionFeatureFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query_llm = nn.Linear(hidden_dim, hidden_dim)
        self.key_struct = nn.Linear(hidden_dim, hidden_dim)
        self.value_struct = nn.Linear(hidden_dim, hidden_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, llm_features, struct_features):
        # Compute attention weights from llm -> structure
        Q = self.query_llm(llm_features)         # [B, D]
        K = self.key_struct(struct_features)     # [B, D]
        V = self.value_struct(struct_features)   # [B, D]

        attn_weights = self.softmax((Q * K).sum(dim=-1, keepdim=True))  # [B, 1]
        fused = attn_weights * V + (1 - attn_weights) * llm_features    # weighted sum
        return fused

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, llm, struct):
        # Reshape to [B, 1, D]
        llm = llm.unsqueeze(1)
        struct = struct.unsqueeze(1)

        # Q = LLM, K/V = Struct
        attn_output, _ = self.cross_attn(query=llm, key=struct, value=struct)
        return self.norm(attn_output.squeeze(1) + llm.squeeze(1))  # residual
