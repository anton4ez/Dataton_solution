"""
AAM-Softmax (Additive Angular Margin Softmax / ArcFace) loss.

Significantly better than plain CrossEntropy for speaker embeddings:
- Adds angular margin between classes → more discriminative embeddings
- Standard in modern speaker recognition systems (VoxCeleb winners etc.)

Reference: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
           Deng et al., CVPR 2019. https://arxiv.org/abs/1801.07698
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    """
    Additive Angular Margin Softmax (ArcFace).

    Parameters
    ----------
    embed_dim : int
        Dimensionality of input embeddings (e.g. 192 or 256).
    num_classes : int
        Number of speaker classes.
    margin : float
        Angular margin m (radians). Typical: 0.2 for speaker ID.
    scale : float
        Feature scale s. Typical: 30.0
    easy_margin : bool
        If True, use easy margin variant (more stable early in training).
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        margin: float = 0.2,
        scale: float = 30.0,
        easy_margin: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        self.easy_margin = easy_margin

        # Weight matrix: (num_classes, embed_dim)
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)       # threshold for easy_margin
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            embeddings : (B, embed_dim) — L2-normalised embeddings
            labels     : (B,) — integer class indices
        Returns:
            loss : scalar
        """
        # Normalise both embeddings and weight vectors
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity: (B, num_classes)
        cosine = F.linear(emb_norm, w_norm)

        # Numerically stable sine: sqrt(1 - cos²)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-7))

        # cos(θ + m) = cos(θ)cos(m) - sin(θ)sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot for target labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        # Apply margin only to target class
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.scale

        return F.cross_entropy(output, labels)

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, num_classes={self.num_classes}, "
            f"margin={self.margin}, scale={self.scale}"
        )


class SubcenterAAMSoftmax(nn.Module):
    """
    Sub-center ArcFace: each class has K sub-centers.
    More robust to noisy labels (good for large-scale speaker datasets).

    Reference: "Sub-center ArcFace: Boosting Face Recognition by Large-Scale
                Noisy Web Faces", Deng et al., ECCV 2020.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        margin: float = 0.2,
        scale: float = 30.0,
        k: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        self.k = k

        # (num_classes * k, embed_dim)
        self.weight = nn.Parameter(
            torch.FloatTensor(num_classes * k, embed_dim)
        )
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)

        # Cosine: (B, num_classes * k)
        cosine_all = F.linear(emb_norm, w_norm)

        # Reshape → (B, num_classes, k), take max over sub-centers
        cosine = cosine_all.view(
            cosine_all.shape[0], self.num_classes, self.k
        ).max(dim=2).values  # (B, num_classes)

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.scale

        return F.cross_entropy(output, labels)
