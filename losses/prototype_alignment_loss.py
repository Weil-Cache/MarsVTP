import torch
import torch.nn.functional as F


def prototype_alignment_loss(p_v, p_ta, temperature=0.07):
    logits = p_v @ p_ta.t() / temperature
    target = torch.arange(logits.shape[0], device=logits.device)
    loss_a = F.cross_entropy(logits, target)
    loss_b = F.cross_entropy(logits.t(), target)
    return 0.5 * (loss_a + loss_b)
