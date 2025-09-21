import torch, torch.nn as nn 
from . import get_encoder                     # Registry helper for encoders
from src.models.router import TAFRouter       # Token-wise Attention Fusion (TAF) Router
from src.models.xmodal_deep import XModalDeep # Deep cross-modal fusion block

# ─── Reproducibility ─────────────────────────────────────────────
import random, numpy as np

# Set random seeds for consistent results
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cuda.matmul.allow_tf32 = True  # Optional mixed-precision setting

# -----------------------------------------------------------------------------
# TriModalConcat: Week-2 fusion (projection + concat + linear)
# -----------------------------------------------------------------------------
class TriModalConcat(nn.Module):
    """
    Week-2 fusion WITH per-modality projection to a common size (default 768):
        text 1024 → 768
        audio 768 → 768  (identity if already matched)
        video 768 → 768  (identity if already matched)
    Then concat (N_active × 768) → final Linear → 7-way logits.
    """
    def __init__(self,
                 txt_mode="lora",
                 aud_mode="lora",
                 vid_mode="lora",
                 use_text=True,
                 use_audio=True,
                 use_video=True,
                 common_dim: int = 768):
        super().__init__()
        self.use_text  = use_text
        self.use_audio = use_audio
        self.use_video = use_video
        self.common_dim = common_dim

        # Backbone encoders for each modality
        self.txt = get_encoder("roberta", mode=txt_mode) if use_text  else None
        self.aud = get_encoder("wavlm",   mode=aud_mode) if use_audio else None
        self.vid = get_encoder("timesformer", mode=vid_mode) if use_video else None

        # Project each modality to a common embedding dimension
        if use_text:
            self.txt_proj = nn.Linear(self.txt.hidden, common_dim)
        if use_audio and self.aud.hidden != common_dim:
            self.aud_proj = nn.Linear(self.aud.hidden, common_dim)
        if use_video and self.vid.hidden != common_dim:
            self.vid_proj = nn.Linear(self.vid.hidden, common_dim)

        # Final classification layer after concatenation
        in_dim = common_dim * sum([use_text, use_audio, use_video])
        self.fusion = nn.Linear(in_dim, 7)

    def forward(self,
                ids=None, mask=None,
                wav=None, wavmask=None,
                vid=None,
                return_feats=False):

        feats = []

        if self.use_text:
            t = self.txt(ids, mask)                # (B,1024)
            feats.append(self.txt_proj(t))         # (B,768)

        if self.use_audio:
            a = self.aud(wav, wavmask)             # (B,768)
            a = self.aud_proj(a) if hasattr(self, "aud_proj") else a
            feats.append(a)

        if self.use_video:
            v = self.vid(vid)                      # (B,768)
            v = self.vid_proj(v) if hasattr(self, "vid_proj") else v
            feats.append(v)

        if return_feats:
            return feats

        x = torch.cat(feats, dim=1)                # (B, N*768)
        return self.fusion(x)

# -----------------------------------------------------------------------------
# TriModalTAF: Week-3 model with frozen TriModalConcat + trainable TAF Router
# -----------------------------------------------------------------------------
class TriModalTAF(nn.Module):
    def __init__(self, backbone_ckpt="tri_w2.pt",
                 use_text=True, use_audio=True, use_video=True,
                 common_dim=768):
        super().__init__()
        # Load pre-trained Week-2 fusion backbone
        self.backbone = TriModalConcat(
            txt_mode="lora", aud_mode="lora", vid_mode="lora",
            use_text=use_text, use_audio=use_audio, use_video=use_video,
            common_dim=common_dim
        )
        state = torch.load(backbone_ckpt, map_location="cpu")
        self.backbone.load_state_dict(state, strict=False)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Token-wise Attention Fusion Router
        self.router = TAFRouter(n_mod=sum([use_text, use_audio, use_video]),
                                dim=common_dim)
        self.classifier = nn.Linear(common_dim, 7)

    def forward(self, ids=None, mask=None, wav=None, wavmask=None, vid=None, return_alpha=False):
        feats = self.backbone(ids, mask, wav, wavmask, vid, return_feats=True)
        fused, alpha = self.router(feats, return_alpha=True)
        logits = self.classifier(fused)
        return (logits, alpha) if return_alpha else logits

# -----------------------------------------------------------------------------
# TriModalXTx: Cross-modal transformer on top of TriModalConcat
# -----------------------------------------------------------------------------
class TriModalXTx(nn.Module):
    def __init__(self, backbone_ckpt="tri_w2.pt", use_text=True, use_audio=True, use_video=True, common_dim=768):
        super().__init__()
        self.backbone = TriModalConcat(txt_mode="lora", aud_mode="lora", vid_mode="lora", 
                                       use_text=use_text, use_audio=use_audio, use_video=use_video, common_dim=common_dim)
        self.backbone.load_state_dict(torch.load(backbone_ckpt), strict=False)
        self.backbone.eval(); self.backbone.requires_grad_(False)

        self.cls = nn.Parameter(torch.zeros(1, 1, common_dim))  # learnable CLS token
        self.xblock = XModalDeep(d_model=common_dim)
        self.head = nn.Linear(common_dim, 7)
        self.gate = nn.Linear(common_dim, 4, bias=False)  # attention gate over CLS + 3 modality tokens

    def forward(self, ids=None, mask=None, wav=None, wavmask=None, vid=None, return_emb: bool = False):
        feats = self.backbone(ids, mask, wav, wavmask, vid, return_feats=True)
        seq = torch.stack(feats, 1)                 # (B,3,768)
        cls = self.cls.expand(seq.size(0), 1, -1)   # (B,1,768)
        x = torch.cat([cls, seq], 1)                # (B,4,768)

        w = torch.softmax(self.gate(seq.mean(1)), -1)  # (B,4)
        x = x * w.unsqueeze(-1)                        # apply gating
        out = self.xblock(x)                           # (B,4,768)

        pooled = out[:, 0]  # CLS token output
        return pooled if return_emb else self.head(pooled)