from torch import nn
import torch
import torch.nn.functional as F
from opencd.registry import MODELS
from opencd.models.decode_heads.identity_head import IdentityHead
from .elgcnet import ELGCNet




@MODELS.register_module()
class Integration_arxiv_2403_17909_rerun_e74e80f0a5e0_Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = ELGCNet(**{'dec_embed_dim': 256})

    def forward(self, first, second):
        outputs = self.network((first, second)) if 'pair' == 'tuple' else self.network(first, second)
        logits = outputs[0]
        if logits.ndim != 4 or (not self.training and logits.shape[1] != 2):
            raise ValueError('Unexpected author prediction shape')
        if not self.training and 'logits' == 'probabilities':
            logits = torch.logit(logits.clamp(1e-7,1-1e-7))
        if not self.training and 2 == 2 and 0:
            logits = logits.clone()
            logits[:, 1] += 0
        if not self.training or [0] is None:
            return (logits,)
        return tuple(outputs[i] for i in [0])


@MODELS.register_module()
class Integration_arxiv_2403_17909_rerun_e74e80f0a5e0_Head(IdentityHead):
    def loss(self, inputs, batch_data_samples, train_cfg):
        labels = torch.stack([sample.gt_sem_seg.data for sample in batch_data_samples])
        if len(inputs) != len([1.0]):
            raise ValueError('Supervised output count differs from source protocol')
        losses = {}
        for index,(coefficient,logits) in enumerate(zip([1.0],inputs)):
            target = labels
            if logits.shape[-2:] != target.shape[-2:]:
                if None != 'nearest':
                    raise ValueError('Label resizing not evidenced by author')
                target = F.interpolate(target.float(),size=logits.shape[-2:],mode='nearest')
            if False:
                value = AuthorLoss().to(logits.device)(logits,target.squeeze(1).float())
            elif 2 == 2:
                value = F.cross_entropy(logits,target.squeeze(1).long(),ignore_index=255)
            else:
                valid = target != 255
                value = F.binary_cross_entropy_with_logits(logits[valid],target.float()[valid])
            losses[f'output_{index}.loss'] = coefficient*value
        return losses
