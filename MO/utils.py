"""
Utility functions for image processing, data loading, and CAM mask generation.
"""

import math
import os
import csv

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# =============================================================================
# Image Processing Utilities
# =============================================================================

def get_preprocess_transform():
    """Returns the standard preprocessing transform for ImageNet models."""
    return transforms.Compose([
        transforms.ToTensor(),
    ])


def deprocess_tensor_to_pil(tensor):
    """Converts a PyTorch tensor back to a PIL image for display."""
    tensor = tensor.clone().detach().to('cpu').squeeze(0)
    tensor.clamp_(0, 1)
    return transforms.ToPILImage()(tensor)


def load_image_from_path(file_path, transform, device='cuda'):
    """Loads and preprocesses an image from a local file path."""
    try:
        img = Image.open(file_path).convert("RGB")
        return transform(img).unsqueeze(0).to(device)
    except FileNotFoundError:
        print(f"Error: Image file not found at {file_path}")
        return None
    except Exception as e:
        print(f"Error loading image {file_path}: {e}")
        return None


def load_attack_data(csv_path):
    """Parses the labels.csv file to get the list of attacks to perform."""
    attack_tasks = []
    if not os.path.exists(csv_path):
        print(f"Error: Labels CSV file not found at {csv_path}")
        return []

    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header row
        for row in reader:
            filename, label, targeted_label = row
            attack_tasks.append((filename, int(label), int(targeted_label)))
    return attack_tasks


def calculate_perturbation_norms(original_tensor, adversarial_tensor):
    """Calculates L2, L1, and Linf norms between two image tensors."""
    delta = original_tensor - adversarial_tensor

    l0_norm   = torch.count_nonzero(delta).item()
    l2_norm   = torch.linalg.norm(delta).item()
    l1_norm   = torch.sum(torch.abs(delta)).item()
    linf_norm = torch.max(torch.abs(delta)).item()

    return l2_norm, l1_norm, l0_norm, linf_norm


# =============================================================================
# CAM Reshape Transforms  (for Transformer / MLP architectures)
# =============================================================================

def reshape_transform_vit(tensor, height=None, width=None):
    """
    ViT / DeiT: (batch, 1 + H*W, C) -> remove cls_token -> (batch, C, H, W)
    """
    result = tensor[:, 1:, :]          # drop cls_token
    batch, seq_len, channels = result.shape

    if height is None or width is None:
        side   = int(math.sqrt(seq_len))
        height = width = side

    result = result.reshape(batch, height, width, channels)
    result = result.permute(0, 3, 1, 2)   # (batch, C, H, W)
    return result


def reshape_transform_swin(tensor, height=None, width=None):
    """
    Swin Transformer / MLP-Mixer / ResMLP:
    (batch, H*W, C) -> (batch, C, H, W)   (no cls_token)
    """
    if tensor.dim() == 4:
        return tensor  # already spatial format

    batch, seq_len, channels = tensor.shape

    if height is None or width is None:
        side = int(math.sqrt(seq_len))
        assert side * side == seq_len, (
            f"seq_len={seq_len} is not a perfect square; "
            "please specify height and width manually."
        )
        height = width = side

    result = tensor.reshape(batch, height, width, channels)
    result = result.permute(0, 3, 1, 2)   # (batch, C, H, W)
    return result


# =============================================================================
# Model Unwrap Helper
# =============================================================================

def _unwrap_model(model):
    """
    Recursively unwrap wrapper models (Normalize, Sequential, ModuleList, etc.)
    to reach the underlying backbone.
    """
    actual_model  = model
    max_depth     = 10

    for _ in range(max_depth):
        if hasattr(actual_model, 'model'):
            actual_model = actual_model.model

        elif isinstance(actual_model, torch.nn.Sequential):
            found = False
            for module in actual_model:
                if type(module).__name__ not in ('Normalize', 'Identity'):
                    if any(hasattr(module, a)
                           for a in ('layer4', 'features', 'blocks', 'layers')):
                        actual_model = module
                        found        = True
                        break
            if not found:
                # fallback: last non-Normalize module
                for module in reversed(list(actual_model)):
                    if type(module).__name__ != 'Normalize':
                        actual_model = module
                        break

        elif isinstance(actual_model, torch.nn.ModuleList):
            actual_model = actual_model[-1]

        elif type(actual_model).__name__ == 'Normalize':
            if hasattr(actual_model, 'model'):
                actual_model = actual_model.model
            else:
                break

        else:
            break

    return actual_model


# =============================================================================
# Target Layer Selection
# =============================================================================

def get_target_layer(model, model_name='resnet50'):
    """
    Returns (target_layers, reshape_transform) for GradCAM.

    - CNN architectures  -> reshape_transform = None
    - Transformer / MLP  -> reshape_transform = appropriate function
    """
    model_name   = model_name.lower()
    actual_model = _unwrap_model(model)

    # ------------------------------------------------------------------
    # ResNet / ResNeXt
    # ------------------------------------------------------------------
    if 'resnet' in model_name or 'resnext' in model_name:
        if hasattr(actual_model, 'layer4'):
            return [actual_model.layer4[-1]], None
        available = list(actual_model._modules.keys()) if hasattr(actual_model, '_modules') else []
        raise AttributeError(
            f"Model {type(actual_model).__name__} has no 'layer4'. "
            f"Available: {available}"
        )

    # ------------------------------------------------------------------
    # DenseNet
    # ------------------------------------------------------------------
    elif 'densenet' in model_name:
        if hasattr(actual_model, 'features'):
            return [actual_model.features.denseblock4.denselayer16.conv2], None
        raise AttributeError("Model has no expected DenseNet structure.")

    # ------------------------------------------------------------------
    # VGG
    # ------------------------------------------------------------------
    elif 'vgg' in model_name:
        if hasattr(actual_model, 'features'):
            return [actual_model.features[-1]], None
        raise AttributeError("Model has no 'features' attribute (VGG).")

    # ------------------------------------------------------------------
    # MobileNet
    # ------------------------------------------------------------------
    elif 'mobilenet' in model_name:
        if hasattr(actual_model, 'features'):
            return [actual_model.features[-1]], None
        if hasattr(actual_model, 'classifier'):
            return [actual_model.classifier[0]], None
        raise AttributeError("Model has no expected MobileNet structure.")

    # ------------------------------------------------------------------
    # EfficientNet
    # ------------------------------------------------------------------
    elif 'efficientnet' in model_name:
        if hasattr(actual_model, 'features'):
            return [actual_model.features[-1]], None
        raise AttributeError("Model has no 'features' attribute (EfficientNet).")

    # ------------------------------------------------------------------
    # RegNet
    # ------------------------------------------------------------------
    elif 'regnet' in model_name:
        for attr in ('s4', 'trunk_output'):
            if hasattr(actual_model, attr):
                return [getattr(actual_model, attr)], None
        # fallback: second-to-last child (last is usually the classifier head)
        children = list(actual_model.children())
        if len(children) >= 2:
            return [children[-2]], None
        raise AttributeError("Cannot determine target layer for RegNet.")

    # ------------------------------------------------------------------
    # ViT (Vision Transformer)
    # ------------------------------------------------------------------
    elif 'vit' in model_name:
        if hasattr(actual_model, 'blocks'):
            return [actual_model.blocks[-1].norm1], reshape_transform_vit
        raise AttributeError("Model has no 'blocks' attribute (ViT).")

    # ------------------------------------------------------------------
    # Swin Transformer
    # ------------------------------------------------------------------
    elif 'swin' in model_name:
        if hasattr(actual_model, 'layers'):
            return [actual_model.layers[-1].blocks[-1].norm1], reshape_transform_swin
        raise AttributeError("Model has no 'layers' attribute (Swin).")

    # ------------------------------------------------------------------
    # DeiT
    # ------------------------------------------------------------------
    elif 'deit' in model_name:
        if hasattr(actual_model, 'blocks'):
            return [actual_model.blocks[-1].norm1], reshape_transform_vit
        raise AttributeError("Model has no 'blocks' attribute (DeiT).")

    # ------------------------------------------------------------------
    # MLP-Mixer
    # ------------------------------------------------------------------
    elif 'mixer' in model_name:
        if hasattr(actual_model, 'blocks') and len(actual_model.blocks) > 0:
            last_block = actual_model.blocks[-1]
            target = (
                last_block.norm1 if hasattr(last_block, 'norm1') else
                last_block.norm  if hasattr(last_block, 'norm')  else
                last_block
            )
            return [target], reshape_transform_swin
        raise AttributeError(
            f"Model has no 'blocks' (MLP-Mixer). Type: {type(actual_model).__name__}"
        )

    # ------------------------------------------------------------------
    # ResMLP
    # ------------------------------------------------------------------
    elif 'resmlp' in model_name:
        if hasattr(actual_model, 'blocks') and len(actual_model.blocks) > 0:
            last_block = actual_model.blocks[-1]
            target = (
                last_block.norm1 if hasattr(last_block, 'norm1') else
                last_block.norm  if hasattr(last_block, 'norm')  else
                last_block
            )
            return [target], reshape_transform_swin
        raise AttributeError(
            f"Model has no 'blocks' (ResMLP). Type: {type(actual_model).__name__}"
        )

    # ------------------------------------------------------------------
    # Default fallback
    # ------------------------------------------------------------------
    else:
        if hasattr(actual_model, 'layer4'):
            return [actual_model.layer4[-1]], None
        if hasattr(actual_model, 'features'):
            return [actual_model.features[-1]], None
        available = (
            list(actual_model._modules.keys())
            if hasattr(actual_model, '_modules') else []
        )
        raise ValueError(
            f"Cannot determine target layer for model: '{model_name}'. "
            f"Type: {type(actual_model).__name__}. "
            f"Available modules: {available}"
        )


# =============================================================================
# GradCAM Mask Generation
# =============================================================================

def generate_cam_mask(model, image, label, model_name='resnet50', threshold=0.3):
    """
    Generate a binary importance mask using GradCAM.

    Args:
        model        : The surrogate model (may be wrapped).
        image        : Input image tensor of shape (1, C, H, W) on CUDA.
        label        : True class label (int or 1-element Tensor).
        model_name   : Architecture name string (used for layer selection).
        threshold    : Binarisation threshold for the CAM heatmap (0-1).

    Returns:
        mask          : Binary mask tensor of shape (C, H, W).
        cam_weights_2d: Raw (un-thresholded) CAM heatmap of shape (H, W).
    """
    actual_model = _unwrap_model(model)

    target_layers, reshape_transform = get_target_layer(model, model_name)

    cam = GradCAM(
        model            = actual_model,
        target_layers    = target_layers,
        reshape_transform= reshape_transform,   # None for CNN; fn for Transformer/MLP
    )

    # Resolve label
    if isinstance(label, torch.Tensor):
        label_int = label.item() if label.numel() == 1 else label[0].item()
    else:
        label_int = int(label)

    targets      = [ClassifierOutputTarget(label_int)]
    input_tensor = image.clone()

    # Generate heatmap  ->  shape: (1, H, W)
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    cam_weights   = torch.from_numpy(grayscale_cam).to(image.device)
    binary_mask   = (cam_weights >= threshold).float()

    C    = image.shape[1]
    mask = binary_mask[0].unsqueeze(0).expand(C, -1, -1)  # (C, H, W)
    cam_weights_2d = cam_weights[0]                        # (H, W)

    del cam
    return mask, cam_weights_2d