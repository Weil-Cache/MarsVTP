import torch
import torch.nn.functional as F


class PrototypeMemory:
    def __init__(self, class_visual, class_abundance, momentum=0.9):
        self.class_visual = F.normalize(class_visual.detach(), dim=-1)
        self.class_abundance = class_abundance.detach()
        self.momentum = float(momentum)
        if self.momentum < 0.0 or self.momentum > 1.0:
            raise ValueError("prototype_momentum must be in [0, 1]")

    @torch.no_grad()
    def update_from_batch(self, model, x, y):
        was_training = model.training
        model.eval()
        out = model.encode_sample(x, class_abundance=self.class_abundance)
        batch_visual = self.class_visual.clone()
        batch_abundance = self.class_abundance.clone()

        for cls in range(self.class_visual.shape[0]):
            mask = y == cls
            if not torch.any(mask):
                continue
            visual_mean = F.normalize(out["z"][mask].mean(dim=0), dim=0)
            abundance_mean = out["a_center"][mask].mean(dim=0)
            batch_visual[cls] = F.normalize(
                self.momentum * self.class_visual[cls] + (1.0 - self.momentum) * visual_mean,
                dim=0,
            )
            batch_abundance[cls] = self.momentum * self.class_abundance[cls] + (1.0 - self.momentum) * abundance_mean

        self.class_visual = F.normalize(batch_visual.detach(), dim=-1)
        self.class_abundance = batch_abundance.detach()
        if was_training:
            model.train()
        return self.class_visual, self.class_abundance


@torch.no_grad()
def compute_class_statistics(model, loader, num_classes, num_endmembers, embedding_dim, device):
    was_training = model.training
    model.eval()
    feature_sum = torch.zeros(num_classes, embedding_dim, device=device)
    abundance_sum = torch.zeros(num_classes, num_endmembers, device=device)
    counts = torch.zeros(num_classes, device=device)

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        out = model.encode_sample(x)
        for cls in range(num_classes):
            mask = y == cls
            if not torch.any(mask):
                continue
            feature_sum[cls] += out["z"][mask].sum(dim=0)
            abundance_sum[cls] += out["a_center"][mask].sum(dim=0)
            counts[cls] += mask.sum()

    counts = counts.clamp_min(1.0)
    class_visual = F.normalize(feature_sum / counts.unsqueeze(1), dim=-1)
    class_abundance = abundance_sum / counts.unsqueeze(1)
    if was_training:
        model.train()
    return class_visual, class_abundance
