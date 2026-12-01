"""
DA3 Giant Pipeline - Hardcoded pipeline for DA3 Giant model with GV heads.

Inference uses the original parameter names and returns
(None, None, predictions). Training losses are not exported.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from copy import deepcopy

import torch
import torch.nn as nn
from addict import Dict as AdDict
import torch.nn.functional as F

from .network.dinov2.dinov2 import DinoV2
from .network.dpt import DPT
from .network.dualdpt import DualDPT
from .network.cam_enc import CameraEnc
from .network.cam_dec import CameraDec
from .network.layers.transform import pose_encoding_to_extri_intri
from .network.layers.head_utils import custom_interpolate
from garden.models.pi3.pipeline.network.layers.transformer_head import ContextTransformerDecoder

from garden.models.da3.utils.alignment import compute_sky_mask
from garden.models.da3.utils.ray_utils import get_extrinsic_from_camray
from garden.models.da3.utils.geometry import (
    affine_inverse,
    depth_to_local_points,
    homogenize_points,
    as_homogeneous,
    rotation_6d_to_matrix,
    map_pdf_to_opacity,
)
from garden.log import logger as Log

from .network.gsdpt import GSDPT
from .network.gs_adapter import GaussianAdapter




def freeze_all_params(module_list: list):
    """Freeze all parameters of given modules."""
    for module in module_list:
        for param in module.parameters():
            param.requires_grad = False


class DA3GiantPipeline_R_c02gv_w_gs(nn.Module):
    """
    DA3 Giant Pipeline - Follows Pi3Pipeline pattern.

    Forward accepts a batch dict and returns (None, None, predictions).
    """

    PATCH_SIZE = 14

    def __init__(
        self,
        freeze_backbone: bool = True,
        use_camera: bool = False,  # Use GT camera as INPUT (cam_enc)
        predict_camera: bool = True,  # Predict camera as OUTPUT (cam_dec)
        dpt_depth_only: bool = True,  # DualDPT outputs depth only, skip ray/aux head
        predict_R_c02gv: bool = True,  # Use R_c02gv dec head
        only_gv: bool = False,  # Only train GV heads, remove original heads
        predict_gs: bool = True,  # Predict GS
    ):
        super().__init__()

        self.only_gv = only_gv
        self.predict_R_c02gv = predict_R_c02gv
        self.dpt_depth_only = dpt_depth_only
        self.predict_camera = predict_camera
        self.predict_gs = predict_gs

        # ==================== Backbone: DinoV2 vitg ====================
        self.backbone = DinoV2(
            name="vitg",
            out_layers=[19, 27, 33, 39],
            alt_start=13,
            qknorm_start=13,
            rope_start=13,
            cat_token=True,
        )
        self.patch_size = self.PATCH_SIZE

        # ==================== Head: DPT or DualDPT ====================
        if self.dpt_depth_only:
            # Use single DPT head (depth only) - more efficient, no unused aux parameters
            self.head = DPT(
                dim_in=3072,
                patch_size=14,
                output_dim=2,  # depth(1) + conf(1)
                activation="exp",
                conf_activation="expp1",
                features=256,
                out_channels=(256, 512, 1024, 1024),
                pos_embed=True,
                down_ratio=1,
                head_name="depth",
                use_sky_head=False,  # No sky head needed
                use_ln_for_heads=False,  # Match DualDPT main head (no LayerNorm)
                norm_type="layer",  # Match DualDPT (uses LayerNorm)
            )
            Log.info("dpt_depth_only mode: using DPT head instead of DualDPT.")
        else:
            # Use full DualDPT head (depth + ray)
            self.head = DualDPT(
                dim_in=3072,
                patch_size=14,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
                features=256,
                out_channels=(256, 512, 1024, 1024),
                pos_embed=True,
                down_ratio=1,
                aux_pyramid_levels=4,
                aux_out1_conv_num=5,
                head_names=("depth", "ray"),
            )

        # ==================== Camera Modules ====================
        self.use_camera = use_camera
        if use_camera:
            self.cam_enc = CameraEnc(
                dim_out=1536,
                dim_in=9,
                trunk_depth=4,
                target_dim=9,
                num_heads=16,
                mlp_ratio=4,
                init_values=0.01,
            )
        if self.predict_camera:
            self.cam_dec = CameraDec(dim_in=3072)

        # ==================== GV Camera Dec ====================
        if self.predict_R_c02gv:
            self.R_gv_decoder = ContextTransformerDecoder(
                in_dim=3072,
                dec_embed_dim=512,
                dec_num_heads=8,
                out_dim=1536,
            )
            self.R_gv_head = nn.Sequential(
                nn.Linear(1536, 512),
                nn.GELU(),
                nn.Linear(512, 6),  # 6D rotation representation
            )

        # ==================== GS Prediction ====================
        if predict_gs:
            self.gs_adapter = GaussianAdapter(
                sh_degree=2,
                pred_color=False,
                pred_offset_depth=True,
                pred_offset_xy=True,
                gaussian_scale_min=1e-5,
                gaussian_scale_max=30.0,
            )
            self.gs_head = GSDPT(dim_in=3072, output_dim=38, features=256, out_channels=(256, 512, 1024, 1024))

        # ==================== ImageNet Normalization ====================
        image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        self.register_buffer("image_mean", image_mean)
        self.register_buffer("image_std", image_std)

        # ==================== Loss Function ====================


        # ==================== Freeze Backbone ====================
        if freeze_backbone:
            freeze_all_params([self.backbone])
            Log.info("Freeze DinoV2 backbone weights.")

        # ==================== only_gv Mode ====================
        if self.only_gv:
            assert self.predict_R_c02gv, "only_gv mode requires predict_R_c02gv=True."
            del self.head
            if hasattr(self, "cam_dec"):
                del self.cam_dec
            Log.info("only_gv mode: deleted original head and cam_dec.")


    def forward(
        self,
        batch: Dict[str, Any],
        is_training: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
        """
        Forward pass following Pi3 pattern.

        Args:
            batch: Dict from prepare_batch_for_pipeline() containing:
                - imgs: (B, N, 3, H, W) images in [0, 1]
                - valid_masks: (B, N, H, W) point masks
                - depths: (B, N, H, W) normalized GT depths
                - local_gv_points: (B, N, H, W, 3) normalized GV points
                - gv_camera_poses: (B, N, 4, 4) GV camera poses
                - intrinsics: (B, N, 3, 3)
                - extrinsics_4x4: (B, N, 4, 4)
            is_training: Whether to compute loss

        Returns:
            loss: Total loss (None if not training)
            loss_dict: Loss breakdown (None if not training)
            predictions: Model predictions
        """
        imgs = batch["imgs"]
        extrinsics = batch.get("extrinsics_4x4", None)
        intrinsics = batch.get("intrinsics", None)

        B, N = imgs.shape[:2]
        H, W = imgs.shape[-2], imgs.shape[-1]

        # ==================== ImageNet Normalization ====================
        x = (imgs - self.image_mean) / self.image_std

        # ==================== Camera Encoding ====================
        cam_token = None
        if self.use_camera and extrinsics is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                cam_token = self.cam_enc(extrinsics, intrinsics, x.shape[-2:])

        # ==================== Backbone Forward ====================
        feats, aux_feats, ref_view_idx = self.backbone(
            x,
            cam_token=cam_token,
            export_feat_layers=[],
            ref_view_strategy="saddle_balanced",
            return_ref_view_idx=True,
            restore_view_order=True,
        )

        predictions = AdDict()
        predictions.ref_view_idx = ref_view_idx

        with torch.autocast(device_type=x.device.type, enabled=False):
            # ==================== Original Heads (if not only_gv) ====================
            if not self.only_gv:
                head_output = self._process_depth_head(feats, H, W)
                predictions.update(head_output)

                camera_output = self._process_camera_estimation(feats, H, W)
                predictions.update(camera_output)

                if self.predict_gs:
                    predictions = self._process_gs_head(feats, H, W, predictions, x)

            # ==================== R_c02gv ====================
            if self.predict_R_c02gv:
                pred_extrinsics = predictions.get("extrinsics", None)
                R_c02gv_out = self._process_R_c02gv_prediction(feats, ref_view_idx, pred_extrinsics)
                predictions.update(R_c02gv_out)

        # ==================== Loss Computation ====================
        if is_training:
            raise ValueError("GARDEN exports inference only")
        else:
            return None, None, predictions

    def _process_depth_head(self, feats: List[torch.Tensor], H: int, W: int) -> AdDict:
        """Process features through depth head (DPT or DualDPT).

        Both DPT and DualDPT share the same forward interface.
        """
        output = AdDict()
        head_out = self.head(feats, H, W, patch_start_idx=0)
        for k, v in head_out.items():
            output[k] = v
        return output

    def _process_camera_estimation(self, feats: List[torch.Tensor], H: int, W: int) -> AdDict:
        """Estimate camera parameters from features.

        Only runs if predict_camera=True (cam_dec exists).

        The model internally uses saddle_balanced view as reference. To match GT
        normalization (first view = identity), we normalize predictions so that
        the first view's c2w becomes identity.
        """
        output = AdDict()

        if not self.predict_camera or not hasattr(self, "cam_dec"):
            return output

        pose_encoding = self.cam_dec(feats[-1][1])
        c2w, intrinsics = pose_encoding_to_extri_intri(pose_encoding, (H, W))

        # Normalize predictions to first view (matching GT convention)
        # GT is normalized so that first view's extrinsics = Identity
        # We do the same for predictions: c2w_normalized = c2w @ inv(c2w[0])
        B, N = c2w.shape[:2]

        # Convert 3x4 to 4x4 for matrix operations
        bottom_row = torch.tensor([0.0, 0.0, 0.0, 1.0], device=c2w.device, dtype=c2w.dtype)
        bottom_row = bottom_row.view(1, 1, 1, 4).expand(B, N, -1, -1)
        c2w_4x4 = torch.cat([c2w, bottom_row], dim=2)  # (B, N, 4, 4)

        first_view_c2w = c2w_4x4[:, 0:1, :, :]  # (B, 1, 4, 4)
        first_view_c2w_inv = affine_inverse(first_view_c2w)  # (B, 1, 4, 4)
        c2w_normalized = torch.matmul(first_view_c2w_inv.expand(-1, N, -1, -1), c2w_4x4)
        # Now c2w_normalized[:, 0] = Identity

        # Convert back to 3x4 for w2c computation
        c2w_normalized_3x4 = c2w_normalized[:, :, :3, :]  # (B, N, 3, 4)
        w2c = affine_inverse(c2w_normalized_3x4)  # (B, N, 3, 4)

        output.extrinsics = w2c  # Normalized w2c (first view = identity)
        output.intrinsics = intrinsics

        return output

    def _process_R_c02gv_prediction(self, feats, ref_view_idx, pred_extrinsics=None):
        """Process R_c02gv prediction (if needed)."""
        output = AdDict()

        # cam_token: (B, N, C)
        cam_token = feats[-1][1]
        B, N, C = cam_token.shape
        batch_indices = torch.arange(B, device=cam_token.device)

        query_token = cam_token[batch_indices, ref_view_idx].unsqueeze(1)
        cref2gv_token = self.R_gv_decoder(query_token, cam_token)
        cref2gv_rot_6d = self.R_gv_head(cref2gv_token)
        R_cref2gv = rotation_6d_to_matrix(cref2gv_rot_6d.squeeze(1))  # (B, 3, 3)
        output.R_cref2gv = R_cref2gv
        output.gv_ref_view_idx = ref_view_idx

        if pred_extrinsics is not None:
            R_c02ref = pred_extrinsics[batch_indices, ref_view_idx, :3, :3]
            R_c02gv = torch.matmul(R_cref2gv, R_c02ref)  # (B, 3, 3)
            output.R_c02gv = R_c02gv

        return output
    
    def _process_gs_head(
        self,
        feats: list[torch.Tensor],
        H: int,
        W: int,
        output: Dict[str, torch.Tensor],
        in_images: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Process 3DGS parameters estimation if 3DGS head is available."""
        if self.gs_head is None or self.gs_adapter is None:
            return output
        assert output.get("depth", None) is not None, "must provide MV depth for the GS head."

        # The depth is defined in the DA3 model's camera space,
        # so even with provided GT camera poses,
        # we instead use the predicted camera poses for better alignment.
        ctx_extr = output.get("extrinsics", None)
        ctx_intr = output.get("intrinsics", None)
        assert (
            ctx_extr is not None and ctx_intr is not None
        ), "must process camera info first if GT is not available"

        gt_extr = extrinsics
        # homo the extr if needed
        ctx_extr = as_homogeneous(ctx_extr)
        if gt_extr is not None:
            gt_extr = as_homogeneous(gt_extr)

        # forward through the gs_dpt head to get 'camera space' parameters
        gs_outs = self.gs_head(
            feats=feats,
            H=H,
            W=W,
            patch_start_idx=0,
            images=in_images,
        )
        raw_gaussians = gs_outs.raw_gs
        densities = gs_outs.raw_gs_conf

        # convert to 'world space' 3DGS parameters; ready to export and render
        # gt_extr could be None, and will be used to align the pose scale if available
        gs_world = self.gs_adapter(
            extrinsics=ctx_extr,
            intrinsics=ctx_intr,
            depths=output.depth,
            opacities=map_pdf_to_opacity(densities),
            raw_gaussians=raw_gaussians,
            image_shape=(H, W),
            # gt_extrinsics=gt_extr,
        )
        output.gaussians = gs_world

        return output
