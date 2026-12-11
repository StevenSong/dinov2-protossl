# ProtoSSL: a ProtoViT prototype bank as the shared DINO / iBOT head. not exported from dinov2.layers so dinov2 only
# needs protossl_rad when the prototype head is used

import torch
from torch import nn

from protossl_rad.prototypes import PrototypeBank

from .dino_head import DINOHead


class PrototypeHead(nn.Module):
    """
    PrototypeBank as one FSDP unit. FSDP only gathers the sharded bank inside forward, so everything that uses it
    (matching, the bank regularizers, statistics) goes through forward. the bank is named last_layer so
    optim.freeze_last_layer_epochs freezes it like the last layer of the DINO head. projectors (training only, not
    exported): {"image": DINOHead kwargs, "patch": DINOHead kwargs} without in_dim (either may be left out), heads on
    the image-level and the anchored activations. the SimCLR objective's (training only, not exported, as ProtoSSL
    ECG's PrototypeContraster): simclr_projector, an MLP P -> P -> P / 2 on the image-level activations (with
    simclr_standardize, each image's activations first standardized over the prototypes, as projectors'), and
    simclr_logit_scale_init, the initial value of a learnable logit scale (kept as its log), clamped at
    simclr_max_logit_scale (CLIP's 100) if given
    """

    def __init__(
        self,
        *,  # enforce kwargs
        n_prototypes: int,
        n_subprototypes: int,
        dim: int,
        radius: int,
        chunk_size: int | None = None,
        projectors: dict[str, dict] | None = None,
        simclr_projector: bool = False,
        simclr_standardize: bool = False,
        simclr_logit_scale_init: float | None = None,
        simclr_max_logit_scale: float | None = None,
    ):
        super().__init__()
        self.last_layer = PrototypeBank(
            n_prototypes=n_prototypes,
            n_subprototypes=n_subprototypes,
            dim=dim,
            radius=radius,
            chunk_size=chunk_size,
        )
        self.projectors = None
        if projectors is not None:
            # each image's activations standardized over the prototypes, as DINOv2's head reads final-norm tokens:
            # they share most of their value (cosines around one mean), so a raw projector maps every image alike
            self.projectors = nn.ModuleDict(
                {
                    kind: nn.Sequential(
                        nn.LayerNorm(n_prototypes, elementwise_affine=False), DINOHead(in_dim=n_prototypes, **kwargs)
                    )
                    for kind, kwargs in projectors.items()
                }
            )
        self.simclr_projector = None
        if simclr_projector:
            standardize = [nn.LayerNorm(n_prototypes, elementwise_affine=False)] if simclr_standardize else []
            self.simclr_projector = nn.Sequential(
                *standardize,
                nn.Linear(n_prototypes, n_prototypes),
                nn.ReLU(inplace=True),
                nn.Linear(n_prototypes, n_prototypes // 2),
            )
        self.simclr_log_logit_scale = None
        if simclr_logit_scale_init is not None:
            # (1,): FSDP takes no scalar parameters
            self.simclr_log_logit_scale = nn.Parameter(torch.tensor([float(simclr_logit_scale_init)]).log())
        self.simclr_max_logit_scale = simclr_max_logit_scale

    def forward(
        self,
        image_queries: dict[str, tuple[torch.Tensor, tuple[int, int]]],
        patch_queries: dict[str, tuple] | None = None,
        *,  # enforce kwargs
        regularize: bool = False,
        coherence_margin: float = 0.0,
        subprototype_max_cos: float | None = None,
        similarities: bool = False,
        simclr: bool = False,
        simclr_center: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        image_queries: name -> (tokens (B, N, D), grid), image-level matching -> activations (B, P)
        patch_queries: name -> (tokens, grid, rows, anchors, grad_mask), matching anchored at patch anchors[q] of image
            rows[q] -> activations (Q, P), see PrototypeBank.anchored
        regularize: also return the "koleo" and "coherence" losses, "separation" if subprototype_max_cos is given, and
            the bank statistics (as "bank_<name>")
        similarities: also return each image query's per-subprototype matched similarities (B, P, K) as
            out[f"{name}_similarities"]
        where its kind has a projector, out[name] is the projector's output and out[f"{name}_activations"] the
            activations
        simclr: also return each image query's SimCLR embedding (simclr_projector's output, else the activations;
            with simclr_center its input centered over the prototypes first) as out[f"{name}_simclr"], and the
            learnable logit scale (if any) as out["simclr_logit_scale"]
        """
        bank = self.last_layer
        out = {}
        for name, (tokens, grid) in image_queries.items():
            match = bank(tokens, grid)
            out[name] = match.activations
            if similarities:
                out[f"{name}_similarities"] = match.similarities
        for name, (tokens, grid, rows, anchors, grad_mask) in (patch_queries or {}).items():
            out[name] = bank.anchored(tokens, grid, rows=rows, anchors=anchors, grad_mask=grad_mask).activations
        if self.projectors is not None:
            kinds = {**{name: "image" for name in image_queries}, **{name: "patch" for name in patch_queries or {}}}
            for name, kind in kinds.items():
                if kind in self.projectors:
                    out[f"{name}_activations"] = out[name]
                    out[name] = self.projectors[kind](out[name])
        if simclr:
            for name in image_queries:
                activations = out.get(f"{name}_activations", out[name])
                if simclr_center:
                    activations = activations - activations.mean(-1, keepdim=True)
                projector = self.simclr_projector
                out[f"{name}_simclr"] = activations if projector is None else projector(activations)
            if self.simclr_log_logit_scale is not None:
                # clamped in the forward: past the cap it gets no gradient and stays
                out["simclr_logit_scale"] = self.simclr_log_logit_scale[0].exp().clamp(max=self.simclr_max_logit_scale)
        if regularize:
            out["koleo"] = bank.koleo_loss()
            out["coherence"] = bank.coherence_loss(coherence_margin)
            if subprototype_max_cos is not None:
                out["separation"] = bank.separation_loss(subprototype_max_cos)
            out.update({f"bank_{k}": v for k, v in bank.statistics().items()})
        return out
