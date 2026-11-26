# losses.py (corrected)
"""
Defines the objective functions for the multi-objective optimization problem.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Objective 1: Camouflage Loss (No changes here) ---

class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()
    def forward(self, input):
        self.loss = F.mse_loss(input, self.target)
        return input

class BatchContentLoss(nn.Module):
    """
    Supports content-loss computation for batches.
    Calculates MSE loss per sample in the batch.
    """
    def __init__(self, target):
        super(BatchContentLoss, self).__init__()
        self.target = target.detach() # Shape: (1, C, H, W)
        
    def forward(self, input):
        # input: (N, C, H, W)
        # target: (1, C, H, W) -> broadcast to (N, C, H, W).
        # reduction='none' returns (N, C, H, W).
        target_expanded = self.target.expand_as(input)
        
        # Compute MSE; reduction='none' preserves the error in every dimension.
        loss = F.mse_loss(input, target_expanded, reduction='none')
        
        # Average over the (C, H, W) dimensions and retain (N,).
        self.loss = loss.view(input.size(0), -1).mean(dim=1)
        return input

# def _total_variation_loss(image_tensor):
#     return torch.sum(torch.abs(image_tensor[:, :, :, :-1] - image_tensor[:, :, :, 1:])) + \
#            torch.sum(torch.abs(image_tensor[:, :, :-1, :] - image_tensor[:, :, 1:, :]))

# def _batch_total_variation_loss(image_tensor):
#     """
#     Supports batch TV loss.
#     Returns shape: (N,).
#     """
#     # image_tensor: (N, C, H, W)
#     # Sum over dim=(1, 2, 3), i.e. C, H, and W, while retaining N.
#     diff1 = torch.abs(image_tensor[:, :, :, :-1] - image_tensor[:, :, :, 1:])
#     diff2 = torch.abs(image_tensor[:, :, :-1, :] - image_tensor[:, :, 1:, :])
    
#     return torch.sum(diff1, dim=(1, 2, 3)) + torch.sum(diff2, dim=(1, 2, 3))

# _feature_extractor = models.get_feature_extractor()


def get_mse_loss(batch_adv_img, original_img):
    # print(original_img.size())
    # if original_img.ndim == 3:
    #     original_img = original_img.unsqueeze(0)    
    original_img = original_img.expand_as(batch_adv_img)
    # print(original_img.shape)
    loss = F.mse_loss(batch_adv_img,original_img,reduction='none')
    loss = loss.view(loss.size(0), -1).sum(dim=1).sqrt()
    # print(loss.shape)
    return loss


# --- Objective 2: Adversarial Loss (CW-style UNTARGETED ATTACK) ---

# def get_adversarial_loss(image_tensor, model, true_class):
#     """
#     Single image adversarial loss.
#     """
#     output = model(image_tensor)
#     return -F.cross_entropy(output, torch.LongTensor([true_class]).to('cuda'))

def get_batch_adversarial_loss(image_tensor, model, true_class):
    """
    Calculates adversarial loss for a batch of images.
    image_tensor: (N, C, H, W)
    model: Surrogate model
    true_class: int (index of the true class)
    Returns: (N,) tensor of losses
    """
    output = model(image_tensor) # Shape: (N, Num_Classes)
    
    # Construct target labels for the batch size.
    batch_size = image_tensor.shape[0]
    fill_value = true_class.item() if isinstance(true_class, torch.Tensor) else true_class
    target = torch.full((batch_size,), fill_value, dtype=torch.long, device=output.device)
    
    # Compute the loss for each sample with reduction='none'.
    # Shape: (N,).
    loss = F.cross_entropy(output, target, reduction='none')
    
    # Return negative values to maximize the error (untargeted attack).
    return -loss
# def get_batch_adversarial_loss(image_tensor, model, true_class, kappa=0.0):
#     """
#     [Recommended] Use a C&W-style logit loss (margin loss).
#     This is better suited to multi-objective optimization because it has a clear zero boundary.
#     Negative value = attack success; positive value = attack failure.
#     """

#     logits = model(image_tensor) # (N, Num_Classes)
#     batch_size = logits.shape[0]
    
#     range_idx = torch.arange(batch_size, device='cuda')
#     true_logits = logits[range_idx, true_class] # (N,)
    
#     tmp_logits = logits.clone()
#     tmp_logits[range_idx, true_class] = -float('inf')
#     max_other_logits = torch.max(tmp_logits, dim=1).values # (N,)
    
#     margin_loss = true_logits - max_other_logits
    
    
#     return margin_loss

# def get_adversarial_loss(image_tensor, model, true_class, kappa=5.0):
    # """
    # Calculates a stable UNTARGETED adversarial loss using a CW-style margin.
    # kappa (confidence): A higher value means the attack must be more confident.
    # """
    # output_logits = model(image_tensor)
    
    # # Get the logit for the true class.
    # # Fix: convert the index tensor to two dimensions [1, 1].
    # index_tensor = torch.LongTensor([[true_class]]).to('cuda')
    # true_logit = output_logits.gather(1, index_tensor).squeeze()

    # # Get the highest logit other than the true class.
    # other_logits = output_logits.clone()
    # other_logits[0, true_class] = -1e9
    # max_other_logit = torch.max(other_logits)

    # # CW loss: true_logit should be at least kappa smaller than max_other_logit.
    # loss = torch.clamp(true_logit - max_other_logit, min=-kappa)
    
    # return loss
