"""
Stage A (CountryClassifier) + Stage B (FineLocalizer, soft-conditioned on
country probabilities), matching self.py's actual coded design: ONE
combined softmax over the unified cell space (global + all specialist
cells), with the country probability vector fed in as an extra input to
the localizer rather than used as a hard routing gate. See conversation:
this avoids the "confidently wrong, hard-committed to the wrong country's
specialist cells" failure mode a hard-threshold router would risk.

GPS reconstruction from a predicted cell: cell centroid (mean lat/lon of
its own training points) + a tanh-scaled offset, asymmetric cell-size
scaling -- same centroid+offset math as hybrid_model's HybridHeadCentroid,
just over the bigger unified cell registry instead of one flat global one.
"""
import math
import torch
from torch import nn


class CountryClassifier(nn.Module):
    def __init__(self, embed_dim, num_countries, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, num_countries),
        )

    def forward(self, embedding):
        return self.net(embedding)  # logits


class FineLocalizer(nn.Module):
    """Classification (which unified cell) + per-cell offset regression,
    conditioned on the country probability vector. drive_side_head branches
    off the SAME shared trunk as cell_head/offset_head (fixed from an
    earlier version where it was a fully independent branch off the raw
    embedding -- with a frozen backbone, that had literally zero gradient
    path to the main predictions; this version's aux loss actually shapes
    the shared trunk weights that cell/offset also read from)."""

    def __init__(self, embed_dim, num_countries, num_cells, hidden=512):
        super().__init__()
        in_dim = embed_dim + num_countries
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.cell_head = nn.Linear(hidden, num_cells)
        self.offset_head = nn.Linear(hidden, 2 * num_cells)  # per-cell (dlat, dlon), like hybrid_model's MLPCentroid
        self.drive_side_head = nn.Linear(hidden, 1)

    def forward(self, embedding, country_probs):
        x = torch.cat([embedding, country_probs], dim=-1)
        h = self.trunk(x)
        cell_logits = self.cell_head(h)
        offset = self.offset_head(h)  # (B, num_cells * 2), tanh applied in the head
        drive_side_logit = self.drive_side_head(h).squeeze(-1)
        return cell_logits, offset, drive_side_logit


class StagedHead(nn.Module):
    """Combines cell logits + per-cell offsets into a final GPS point,
    using the unified cell registry's centroid/size -- same math as
    hybrid_model's HybridHeadCentroid."""

    def __init__(self, num_cells, cell_center, cell_size_up, cell_size_down,
                 use_tanh=True, scale_tanh=1.2):
        super().__init__()
        self.num_cells = num_cells
        self.use_tanh = use_tanh
        self.scale_tanh = scale_tanh
        norm = torch.tensor([90.0, 180.0])
        self.register_buffer("cell_center", cell_center / norm)
        self.register_buffer("cell_size_up", cell_size_up / norm)
        self.register_buffer("cell_size_down", cell_size_down / norm)
        self.register_buffer("norm", norm)

    def forward(self, cell_logits, offset, gt_cell=None):
        classification = cell_logits.argmax(dim=-1)
        label = gt_cell if (self.training and gt_cell is not None) else classification

        offset = offset.view(offset.shape[0], self.num_cells, 2)
        if self.use_tanh:
            offset = self.scale_tanh * torch.tanh(offset)

        reg_sel = torch.gather(offset, 1, label.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, 2))[:, 0, :]
        size = torch.where(reg_sel > 0, self.cell_size_up[label], self.cell_size_down[label])
        center = self.cell_center[label]
        gps_norm = center + reg_sel * size
        gps_deg = torch.clamp(gps_norm, -1, 1) * self.norm

        return {
            "gps": gps_deg,
            "size": 1.0 / size.clamp_min(1e-8),
            "center": center,
            "reg": reg_sel,
            "pred_cell": classification,
        }


class StagedModel(nn.Module):
    def __init__(self, embed_dim, num_countries, num_cells, cell_center, cell_size_up, cell_size_down, hidden=512):
        super().__init__()
        self.country_clf = CountryClassifier(embed_dim, num_countries, hidden)
        self.localizer = FineLocalizer(embed_dim, num_countries, num_cells, hidden)
        self.head = StagedHead(num_cells, cell_center, cell_size_up, cell_size_down)

    def forward(self, embedding, gt_cell=None):
        country_logits = self.country_clf(embedding)
        country_probs = torch.softmax(country_logits, dim=-1)
        cell_logits, offset, drive_side_logit = self.localizer(embedding, country_probs)
        out = self.head(cell_logits, offset, gt_cell)
        out["country_logits"] = country_logits
        out["cell_logits"] = cell_logits
        out["drive_side_logit"] = drive_side_logit
        return out
