"""
DINOv2 backbone with LoRA fine-tuning for shape estimation.

Strategy:
1. Try loading DA3 DINOv2 encoder (ByteDance Depth-Anything-3)
2. Fall back to DA2 via HuggingFace transformers
3. Fall back to standalone DINOv2 from torch.hub

LoRA is applied to qkv projection layers (rank=8) via the peft library.
The backbone is frozen; only LoRA adapters are trained.
"""

import torch
import torch.nn as nn
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# ImageNet normalisation expected by DINOv2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _try_load_da2_backbone(model_name: str = "depth-anything/Depth-Anything-V2-Small-hf"):
    """Load DINOv2 encoder from Depth Anything V2 via HuggingFace."""
    try:
        from transformers import AutoModel, AutoConfig
        config = AutoConfig.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        # DA2 model wraps a DINOv2 backbone — extract it
        if hasattr(model, "backbone"):
            backbone = model.backbone
        elif hasattr(model, "dinov2"):
            backbone = model.dinov2
        else:
            backbone = model
        embed_dim = config.hidden_size if hasattr(config, "hidden_size") else 384
        logger.info(f"Loaded DA2 backbone from {model_name}, embed_dim={embed_dim}")
        return backbone, embed_dim
    except Exception as e:
        logger.warning(f"DA2 load failed: {e}")
        return None, None


def _try_load_dinov2_hub(model_name: str = "dinov2_vits14"):
    """Load DINOv2 from torch.hub (facebookresearch)."""
    try:
        backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        embed_dim = backbone.embed_dim
        logger.info(f"Loaded DINOv2 from torch.hub: {model_name}, embed_dim={embed_dim}")
        return backbone, embed_dim
    except Exception as e:
        logger.warning(f"DINOv2 hub load failed: {e}")
        return None, None


# Map of model size to torch.hub name and embed dim
DINOV2_MODELS = {
    "small": ("dinov2_vits14", 384),
    "base": ("dinov2_vitb14", 768),
    "large": ("dinov2_vitl14", 1024),
}


class DINOv2Backbone(nn.Module):
    """
    Frozen DINOv2 backbone with LoRA adapters on qkv projections.

    The backbone outputs a [CLS] token embedding of dimension `embed_dim`.
    Patch tokens are also available for spatial tasks.
    """

    def __init__(
        self,
        model_size: str = "small",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        use_lora: bool = True,
        input_size: int = 518,
    ):
        super().__init__()
        self.model_size = model_size
        self.input_size = input_size
        self.use_lora = use_lora

        # Try loading backbone in priority order
        self.backbone, self.embed_dim = self._load_backbone(model_size)

        # Freeze all backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Apply LoRA if requested
        if use_lora:
            self._apply_lora(lora_rank, lora_alpha, lora_dropout)

    def _load_backbone(self, model_size: str):
        # Strategy 1: DA2 via HuggingFace (small model)
        if model_size == "small":
            backbone, dim = _try_load_da2_backbone()
            if backbone is not None:
                return backbone, dim

        # Strategy 2: DINOv2 from torch.hub
        hub_name, expected_dim = DINOV2_MODELS.get(model_size, DINOV2_MODELS["small"])
        backbone, dim = _try_load_dinov2_hub(hub_name)
        if backbone is not None:
            return backbone, dim

        # Strategy 3: Fallback — create a minimal ViT-like encoder
        logger.warning("All backbone loading strategies failed. Using fallback ViT.")
        return self._fallback_vit(model_size)

    def _fallback_vit(self, model_size: str):
        """Minimal ViT encoder as last resort (for testing/development)."""
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        dim_map = {"small": 384, "base": 768, "large": 1024}
        embed_dim = dim_map.get(model_size, 384)

        # Use torchvision ViT-B/16 and project if needed
        vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        # Wrap to output embed_dim features
        if embed_dim != 768:
            proj = nn.Linear(768, embed_dim)
            backbone = nn.Sequential(vit, proj)
        else:
            backbone = vit
        logger.info(f"Fallback ViT loaded, embed_dim={embed_dim}")
        return backbone, embed_dim

    def _apply_lora(self, rank: int, alpha: int, dropout: float):
        """Apply LoRA adapters to qkv projection layers."""
        try:
            from peft import LoraConfig, get_peft_model
            # Identify target modules — DINOv2 uses 'qkv' or 'attn.qkv'
            target_modules = self._find_qkv_modules()
            if not target_modules:
                logger.warning("No qkv modules found for LoRA. Skipping.")
                return

            lora_config = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, lora_config)
            # Log trainable params
            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            logger.info(f"LoRA applied: {trainable:,} trainable / {total:,} total params "
                        f"({100*trainable/total:.2f}%)")
        except ImportError:
            logger.warning("peft not installed. LoRA not applied.")
        except Exception as e:
            logger.warning(f"LoRA application failed: {e}. Continuing without LoRA.")

    def _find_qkv_modules(self) -> list[str]:
        """Find names of qkv projection layers in the backbone."""
        targets = []
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Linear):
                # Match patterns like 'attn.qkv', 'attention.qkv', 'qkv'
                lower = name.lower()
                if "qkv" in lower or "q_proj" in lower or "k_proj" in lower or "v_proj" in lower:
                    targets.append(name)
        if not targets:
            # Broader search: any linear in attention blocks
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Linear) and "attn" in name.lower():
                    targets.append(name)
        logger.info(f"LoRA target modules: {targets[:5]}{'...' if len(targets) > 5 else ''}")
        return targets

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass through the backbone.

        Args:
            x: (B, 3, H, W) normalised input image

        Returns:
            dict with:
                cls_token: (B, embed_dim) — CLS token embedding
                patch_tokens: (B, N, embed_dim) — patch token embeddings (if available)
        """
        output = {}

        # DINOv2 models from torch.hub
        if hasattr(self.backbone, "forward_features"):
            features = self.backbone.forward_features(x)
            if isinstance(features, dict):
                output["cls_token"] = features.get("x_norm_clstoken",
                                                    features.get("x_prenorm", None))
                output["patch_tokens"] = features.get("x_norm_patchtokens", None)
                if output["cls_token"] is None:
                    # Fall back to first token
                    tokens = features.get("x_prenorm", None)
                    if tokens is not None:
                        output["cls_token"] = tokens[:, 0]
                        output["patch_tokens"] = tokens[:, 1:]
            else:
                # features is a tensor (B, N+1, D) or (B, D)
                if features.dim() == 3:
                    output["cls_token"] = features[:, 0]
                    output["patch_tokens"] = features[:, 1:]
                else:
                    output["cls_token"] = features
                    output["patch_tokens"] = None
        # HuggingFace transformers models
        elif hasattr(self.backbone, "get_intermediate_layers"):
            features = self.backbone.get_intermediate_layers(x, n=1)[0]
            output["cls_token"] = features[:, 0]
            output["patch_tokens"] = features[:, 1:]
        # peft-wrapped models
        elif hasattr(self.backbone, "base_model"):
            base = self.backbone.base_model
            if hasattr(base, "model") and hasattr(base.model, "forward_features"):
                features = self.backbone(x)
                if isinstance(features, dict):
                    output["cls_token"] = features.get("x_norm_clstoken", features.get("x_prenorm", features.get("logits", None)))
                    output["patch_tokens"] = features.get("x_norm_patchtokens", None)
                    if output["cls_token"] is None:
                        for v in features.values():
                            if isinstance(v, torch.Tensor):
                                if v.dim() == 3:
                                    output["cls_token"] = v[:, 0]
                                    output["patch_tokens"] = v[:, 1:]
                                else:
                                    output["cls_token"] = v
                                break
                elif isinstance(features, torch.Tensor):
                    if features.dim() == 3:
                        output["cls_token"] = features[:, 0]
                        output["patch_tokens"] = features[:, 1:]
                    else:
                        output["cls_token"] = features
            else:
                features = self.backbone(x)
                if isinstance(features, torch.Tensor):
                    output["cls_token"] = features
                else:
                    output["cls_token"] = features[0] if isinstance(features, (tuple, list)) else features
        else:
            features = self.backbone(x)
            if isinstance(features, torch.Tensor):
                if features.dim() == 3:
                    output["cls_token"] = features[:, 0]
                    output["patch_tokens"] = features[:, 1:]
                else:
                    output["cls_token"] = features
            elif hasattr(features, "last_hidden_state"):
                output["cls_token"] = features.last_hidden_state[:, 0]
                output["patch_tokens"] = features.last_hidden_state[:, 1:]
            elif hasattr(features, "pooler_output"):
                output["cls_token"] = features.pooler_output
            else:
                raise RuntimeError(f"Unsupported backbone output type: {type(features)}")

        # Ensure cls_token exists
        if output.get("cls_token") is None:
            raise RuntimeError("Could not extract CLS token from backbone output")

        return output

    def get_trainable_params(self):
        """Return only trainable parameters (LoRA adapters)."""
        return [p for p in self.parameters() if p.requires_grad]

    @property
    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_backbone(
    model_size: str = "small",
    lora_rank: int = 8,
    use_lora: bool = True,
    input_size: int = 518,
) -> DINOv2Backbone:
    """Factory function to build the backbone."""
    return DINOv2Backbone(
        model_size=model_size,
        lora_rank=lora_rank,
        use_lora=use_lora,
        input_size=input_size,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    backbone = build_backbone(model_size="small", lora_rank=8, input_size=518)
    print(f"Embed dim: {backbone.embed_dim}")
    print(f"Trainable: {backbone.num_trainable_params:,} / {backbone.num_total_params:,}")

    # Test forward pass
    x = torch.randn(2, 3, 518, 518)
    with torch.no_grad():
        out = backbone(x)
    print(f"CLS token shape: {out['cls_token'].shape}")
    if out.get("patch_tokens") is not None:
        print(f"Patch tokens shape: {out['patch_tokens'].shape}")
