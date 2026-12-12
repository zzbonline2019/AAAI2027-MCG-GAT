import torch
import torch.nn as nn
import MCG_GAT


# ===================== 3D patch preprocessing =====================
class BrainSymmetryProcessor:
    def __init__(self, input_shape=(105, 125, 105), crop_size=None, patch_size=(25, 25, 25)):
        """Center-crop, mirror, and partition a volume into non-overlapping patches.

        If ``crop_size`` is omitted, each axis uses the largest size divisible by
        the corresponding patch size. The hemispheric axis additionally uses an
        even number of patch rows so that mirrored patch pairs are well defined.
        The default 25-voxel setting therefore retains the original
        ``100 × 125 × 100`` crop and 80 patches per modality.
        """
        self.input_shape = tuple(input_shape)
        self.patch_size = tuple(patch_size)
        if len(self.input_shape) != 3 or len(self.patch_size) != 3:
            raise ValueError('input_shape and patch_size must both contain three dimensions')
        if any(p <= 0 for p in self.patch_size):
            raise ValueError('patch_size values must be positive')

        if crop_size is None:
            n_h = self.input_shape[0] // self.patch_size[0]
            n_h -= n_h % 2  # paired hemispheric groups require an even grid
            grid = (n_h,
                    self.input_shape[1] // self.patch_size[1],
                    self.input_shape[2] // self.patch_size[2])
            if any(n <= 0 for n in grid):
                raise ValueError('patch_size must not exceed the input dimensions')
            self.crop_size = tuple(grid[a] * self.patch_size[a] for a in range(3))
        else:
            self.crop_size = tuple(crop_size)

        for axis in range(3):
            if self.crop_size[axis] > self.input_shape[axis]:
                raise ValueError('crop_size must not exceed input_shape')
            if self.crop_size[axis] % self.patch_size[axis] != 0:
                raise ValueError(
                    f'Axis {axis}: crop size {self.crop_size[axis]} is not divisible by '
                    f'patch size {self.patch_size[axis]}')

        self.temperature = 0.1
        self.offsets = tuple((self.input_shape[a] - self.crop_size[a]) // 2
                             for a in range(3))
        # Backward-compatible attributes used by older external scripts.
        self.h_offset, self.w_offset, self.d_offset = self.offsets
        self.n_patches_h = self.crop_size[0] // self.patch_size[0]
        self.n_patches_w = self.crop_size[1] // self.patch_size[1]
        self.n_patches_d = self.crop_size[2] // self.patch_size[2]
        if self.n_patches_h % 2 != 0:
            raise ValueError('The hemispheric axis must contain an even number of patch rows')
        self.total_patches = self.n_patches_h * self.n_patches_w * self.n_patches_d

    def center_crop(self, x):
        """Center-crop ``(B, C, H, W, D)`` to ``self.crop_size``."""
        B, C, H, W, D = x.shape
        h_start, w_start, d_start = self.offsets
        h_end = h_start + self.crop_size[0]
        w_end = w_start + self.crop_size[1]
        d_end = d_start + self.crop_size[2]
        return x[:, :, h_start:h_end, w_start:w_end, d_start:d_end]

    def split_into_patches(self, x):
        """
        Split a cropped volume into patches.
        Input: (B, C, H, W, D) → Output: (B × P, C, ph, pw, pd),
        where P is ``self.total_patches`` (80 for the default configuration).
        """
        B, C, H, W, D = x.shape
        # Step 1: Split H dimension (100→4×25)
        x = x.reshape(B, C, self.n_patches_h, self.patch_size[0], W, D)
        # Step 2: Split W dimension (125→5×25)
        x = x.reshape(B, C, self.n_patches_h, self.patch_size[0], self.n_patches_w, self.patch_size[1], D)
        # Step 3: Split D dimension (100→4×25)
        x = x.reshape(B, C, self.n_patches_h, self.patch_size[0], self.n_patches_w, self.patch_size[1],
                      self.n_patches_d, self.patch_size[2])
        # Adjust dimension order → (B, 80, C, 25, 25, 25)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
        x = x.reshape(B * self.total_patches, C, self.patch_size[0], self.patch_size[1], self.patch_size[2])
        return x

    def get_mirrored(self, x):
        """
        Mirror the H dimension of tensor x: keep the first half unchanged, replace the second half with mirrored result
        :param x: Input tensor with shape (B, C, H, W, D)
        :return: Processed tensor with same shape as input (B, C, H, W, D)
        """
        # Get tensor shape
        B, C, H, W, D = x.shape

        # Calculate middle position of H dimension (compatible with odd/even H)
        # Example: H=8 → mid_h=4 (first 4 rows unchanged, last 4 rows mirrored); H=7 → mid_h=3 (first 3 rows unchanged, last 4 rows mirrored)
        mid_h = H // 2

        # 1. Extract the first half of H dimension (keep unchanged)
        x_prev = x[:, :, :mid_h, :, :]  # Shape (B, C, mid_h, W, D)

        # 2. Extract the second half of H dimension and mirror flip it
        x_post = x[:, :, mid_h:, :, :]  # Shape (B, C, H-mid_h, W, D)
        # Mirror the H dimension of x_post (currently the 2nd dimension), dim=[2] corresponds to H dimension of x_post
        x_post_mirrored = torch.flip(x_post, dims=[2])

        # 3. Concatenate first half and mirrored second half to restore original shape
        x_mirrored = torch.cat([x_prev, x_post_mirrored], dim=2)

        return x_mirrored

class Feature_embedding(nn.Module):
    def __init__(self,
                 input_shape=(105, 125, 105),  # Input 3D dimensions [D, H, W]
                 in_channels=1,
                 patch_size=(25, 25, 25),  # 3D Patch dimensions
                 ):  # max/min Token split ratio):
        super().__init__()
        self.input_shape = input_shape
        self.patch_size = patch_size

        # Derive the centered crop from the requested patch size. For the
        # default (105,125,105) input and 25-voxel patches this is (100,125,100).
        self.sym_processor = BrainSymmetryProcessor(
            input_shape=input_shape,
            crop_size=None,
            patch_size=patch_size
        )
        self.cropped_shape = self.sym_processor.crop_size

        # ========== 3D Patch Encoder (10-Layer Feature Extractor) ==============
        self.patch_embedding = nn.Sequential(
            # Layer 1: Initial feature extraction
            nn.Conv3d(in_channels=in_channels, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # Layer 2: Feature refinement
            nn.Conv3d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # Layer 3: First downsampling
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # Layer 4: Feature extraction at reduced resolution
            nn.Conv3d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # Layer 5: Second downsampling
            nn.Conv3d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Layer 6: Deep feature extraction
            nn.Conv3d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Layer 7: Feature refinement
            nn.Conv3d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Layer 8: Further refinement
            nn.Conv3d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Layer 9: Final feature processing
            nn.Conv3d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Layer 10: Global pooling and flattening
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten()
        )
        # ==========================================

    def forward(self, x):
        # Center cropping
        B = x.shape[0]
        N = self.sym_processor.total_patches
        x = self.sym_processor.center_crop(x)

        # Left brain mirroring
        x = self.sym_processor.get_mirrored(x)

        x = self.sym_processor.split_into_patches(x)

        x = self.patch_embedding(x)

        x = x.reshape(B, N, -1)

        return x



# Multimodal patch feature embedding
class Multimodal_Feature_Embedding(nn.Module):
    def __init__(self,
                 input_shape=(105, 125, 105),
                 patch_size=(25, 25, 25),
                 ):
        super().__init__()
        # Independent MRI and PET patch encoders
        self.Backbone_MRI = Feature_embedding(
            input_shape=input_shape,
            patch_size=patch_size,
        )
        self.Backbone_PET = Feature_embedding(
            input_shape=input_shape,
            patch_size=patch_size,
        )



    def forward(self, x1, x2):
        x1 = self.Backbone_MRI(x1)
        x2 = self.Backbone_PET(x2)
        return x1, x2



class Backbone(nn.Module):
    """分别编码 MRI/PET patch，再按空间位置拼接为双模态图节点特征。"""

    def __init__(self,
                 input_shape=(105, 125, 105),
                 patch_size=(25, 25, 25),
                 router_norm=True,
                 router_mode='original',
                 ):
        super().__init__()
        self.multimodal_feature = Multimodal_Feature_Embedding(input_shape=input_shape, patch_size=patch_size)
        self.MCG_GAT = MCG_GAT.MCG_GAT(
            in_dim=128,
            hidden_dim=128,
            num_classes=2,
            num_layers=3,
            residual=True,
            router_norm=router_norm,
            router_mode=router_mode,
            num_patches=self.multimodal_feature.Backbone_MRI.sym_processor.total_patches)


    def forward(self, x1, x2, y=None, return_internals=False):
        x1, x2 = self.multimodal_feature(x1, x2)
        x = torch.cat([x1, x2], dim=1)
        if return_internals:
            logits, loss_healthy, internals = self.MCG_GAT(x, y, 0, return_internals=True)
            return logits, loss_healthy, internals
        x, loss_healthy = self.MCG_GAT(x, y, 0)
        return x, loss_healthy

    def build_healthy_reference(self, x1, x2, y=None):
        x1, x2 = self.multimodal_feature(x1, x2)
        x = torch.cat([x1, x2], dim=1)
        x = self.MCG_GAT(x, y, 1)
        return x
    @classmethod
    def from_dict(cls, config_dict):
        return cls(**config_dict)


def load_and_freeze_specific_layer(model, pretrained_path,
                                   target_layer_name="multimodal_feature",
                                   freeze_layer=False):
    """
    Load parameters of specified layer, and optionally freeze layer parameters (no gradient updates)
    Args:
        model: Current model instance
        pretrained_path: Path to pretrained weight file
        target_layer_name: Target layer name (e.g., "multimodal_feature")
        freeze_layer: Whether to freeze target layer parameters (True=freeze, False=unfreeze)
    Returns:
        Model after loading and (optionally) freezing parameters
    """
    # ===================== Step 1: Load specified layer parameters =====================
    try:
        pretrained_dict = torch.load(pretrained_path, map_location='cpu')
    except Exception as e:
        raise ValueError(f"Failed to load pretrained weights: {e}")

    model_dict = model.state_dict()
    # Filter target layer parameters (prefix matching + name + shape validation)
    target_params = {
        k: v for k, v in pretrained_dict.items()
        if k.startswith(target_layer_name) and k in model_dict and v.shape == model_dict[k].shape
    }

    if len(target_params) == 0:
        raise ValueError(f"No matching parameters found containing '{target_layer_name}'!")

    # Update model parameters
    model_dict.update(target_params)
    model.load_state_dict(model_dict)
    print(f"✅ Successfully loaded {len(target_params)} parameters from '{target_layer_name}' layer")
    print(f"Loaded parameter list: {list(target_params.keys())}")

    # ===================== Step 2: Optionally freeze target layer parameters =====================
    if freeze_layer:
        frozen_count = 0
        # Iterate through all model parameters, match target layer by name and freeze
        for name, param in model.named_parameters():
            if name.startswith(target_layer_name):
                param.requires_grad = False  # Freeze: disable gradient updates
                frozen_count += 1
        print(f"\n❄️ Frozen {frozen_count} parameters from '{target_layer_name}' layer")
    else:
        # Ensure target layer parameters are trainable (unfrozen state)
        unfrozen_count = 0
        for name, param in model.named_parameters():
            if name.startswith(target_layer_name):
                param.requires_grad = True
                unfrozen_count += 1
        print(f"\n🔓 Ensured {unfrozen_count} parameters from '{target_layer_name}' layer are trainable")

    return model


