from dataclasses import dataclass
from typing import Literal, Optional

import MinkowskiEngine as ME
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor
from Swin3D.modules.mink_layers import assign_feats

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import sample_image_grid
from ..types import Gaussians
from .common.gaussian_adapter import GaussianAdapterCfg, DenseGaussianAdapter
from .encoder import Encoder
from .gs_cube import GSCubeEncoder
from .gs_cube.cube_encoder import GSCubeInput
from .mono.depth_predictor_multiview import DepthPredictorMultiView
from .mono.gaussian_adapter_mono import MonoGaussianAdapter

@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int


@dataclass
class MonoModelCfg:
    name: Literal["mono_model"]
    d_feature: int
    num_depth_candidates: int
    num_surfaces: int
    gaussian_adapter: GaussianAdapterCfg
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    unimatch_weights_path: str | None
    downscale_factor: int
    shim_patch_size: int
    multiview_trans_attn_split: int
    costvolume_unet_feat_dim: int
    costvolume_unet_channel_mult: list[int]
    costvolume_unet_attn_res: list[int]
    depth_unet_feat_dim: int
    depth_unet_attn_res: list[int]
    depth_unet_channel_mult: list[int]
    wo_depth_refine: bool
    wo_cost_volume: bool
    wo_backbone_cross_attn: bool
    wo_cost_volume_refine: bool
    use_epipolar_trans: bool
    monodepth_vit_type: str
    enable_voxelization: bool
    use_plucker_embedding: bool
    voxel_feature_dim: int
    gaussians_per_cell: int
    down_strides: list[int]
    cell_scale: float
    cube_merge_type: str
    voxelization_downsample_factor: int
    voxel_conf_threshold: float
    expanded_voxel_topk: int
    expanded_voxel_bounds_filter: bool
    world_cell_scale_3views: float
    world_cell_scale_4views: float
    profile_voxelization: bool
    voxel_compute_2d_branch: bool
    voxel_low_vram_arch: bool
    voxel_train_depth_predictor: bool
    return_depth: bool


class MonoModel(Encoder[MonoModelCfg]):
    gaussian_adapter: MonoGaussianAdapter
    depth_predictor: DepthPredictorMultiView

    def __init__(
        self,
        cfg: MonoModelCfg,
        depth_distillation: bool = False,
        train_controller_cfg=None,
    ) -> None:
        super().__init__(cfg)
        self.gaussian_adapter = MonoGaussianAdapter(cfg.gaussian_adapter)
        self.enable_voxelization = cfg.enable_voxelization
        self.use_plucker_embedding = cfg.use_plucker_embedding
        self.depth_predictor = DepthPredictorMultiView(
            feature_channels=cfg.d_feature,
            upscale_factor=cfg.downscale_factor,
            num_depth_candidates=cfg.num_depth_candidates,
            costvolume_unet_feat_dim=cfg.costvolume_unet_feat_dim,
            costvolume_unet_channel_mult=tuple(cfg.costvolume_unet_channel_mult),
            costvolume_unet_attn_res=tuple(cfg.costvolume_unet_attn_res),
            gaussian_raw_channels=cfg.num_surfaces * (self.gaussian_adapter.d_in + 2),
            gaussians_per_pixel=cfg.gaussians_per_pixel,
            num_views=2,
            depth_unet_feat_dim=cfg.depth_unet_feat_dim,
            depth_unet_attn_res=cfg.depth_unet_attn_res,
            depth_unet_channel_mult=cfg.depth_unet_channel_mult,
            wo_depth_refine=cfg.wo_depth_refine,
            wo_cost_volume=cfg.wo_cost_volume,
            wo_cost_volume_refine=cfg.wo_cost_volume_refine,
            voxel_feature_dim=cfg.voxel_feature_dim,
            enable_voxel_heads=cfg.enable_voxelization,
        )
        self.train_depth_predictor = bool(cfg.voxel_train_depth_predictor)
        for param in self.depth_predictor.parameters():
            param.requires_grad = self.train_depth_predictor

        if self.enable_voxelization:
            cube_in_channels = cfg.voxel_feature_dim + (6 if self.use_plucker_embedding else 0)
            num_gaussian_parameters = self.gaussian_adapter.d_in + 2 + 1
            if cfg.voxel_low_vram_arch:
                cube_depths = [1, 1]
                cube_channels = [64, 128]
                cube_heads = [4, 8]
            else:
                cube_depths = [2, 2]
                cube_channels = [256, 384]
                cube_heads = [16, 24]
            self.gs_cube_encoder = GSCubeEncoder(
                depths=cube_depths,
                channels=cube_channels,
                num_heads=cube_heads,
                window_sizes=[3, 3],
                num_layers=2,
                quant_size=4,
                in_channels=cube_in_channels,
                down_strides=cfg.down_strides,
                knn_down=False,
                upsample='linear',
                cRSE='XYZ_RGB',
                up_k=3,
                num_classes=13,
                stem_transformer=True,
                fp16_mode=0,
                num_gaussian_parameters=num_gaussian_parameters + 1,
                gpc=cfg.gaussians_per_cell,
                cell_scale=cfg.cell_scale,
                cube_merge_type=cfg.cube_merge_type,
            )
            self.dense_gaussian_adapter = DenseGaussianAdapter(cfg.gaussian_adapter)
            self.gpc = cfg.gaussians_per_cell
    def map_pdf_to_opacity(
        self,
        pdf: Float[Tensor, " *batch"],
        global_step: int,
    ) -> Float[Tensor, " *batch"]:
        cfg = self.cfg.opacity_mapping
        x = cfg.initial + min(global_step / cfg.warm_up, 1) * (cfg.final - cfg.initial)
        exponent = 2**x
        return 0.5 * (1 - (1 - pdf) ** exponent + pdf ** (1 / exponent))

    def _compute_plucker_embedding(self, context: dict) -> Tensor:
        b, v, _, h, w = context["image"].shape
        device = context["image"].device
        ys, xs = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        ones = torch.ones_like(xs)
        p = torch.stack([xs, ys, ones], dim=-1).float()
        p = rearrange(p, "h w c -> (h w) c")
        kinv = torch.inverse(context["intrinsics"]).reshape(b * v, 3, 3)
        d_cam = torch.matmul(kinv, p.permute(1, 0).unsqueeze(0)).permute(0, 2, 1)
        d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        t_c2w = context["extrinsics"].reshape(b * v, 4, 4)
        r = t_c2w[:, :3, :3]
        t = t_c2w[:, :3, 3]
        o_w = t[:, None, :].expand(b * v, h * w, 3)
        d_w = torch.matmul(r, d_cam.permute(0, 2, 1)).permute(0, 2, 1)
        d_w = d_w / d_w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        m_w = torch.cross(o_w, d_w, dim=-1)
        return rearrange(torch.cat([d_w, m_w], dim=-1), "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w)

    def _build_2d_gaussians(
        self,
        context: dict,
        depths: Tensor,
        densities: Tensor,
        raw_gaussians: Tensor,
        gpp: int,
        h: int,
        w: int,
        device: torch.device,
        global_step: int,
    ):
        xy_ray, _ = sample_image_grid((h, w), device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
        gaussians = rearrange(
            raw_gaussians,
            "... (srf c) -> ... srf c",
            srf=self.cfg.num_surfaces,
        )
        offset_xy = gaussians[..., :2].sigmoid()
        pixel_size = 1 / torch.tensor((w, h), dtype=torch.float32, device=device)
        xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size
        return self.gaussian_adapter.forward(
            rearrange(context["extrinsics"], "b v i j -> b v () () () i j"),
            rearrange(context["intrinsics"], "b v i j -> b v () () () i j"),
            rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
            depths,
            self.map_pdf_to_opacity(densities, global_step) / gpp,
            rearrange(
                gaussians[..., 2:],
                "b v r srf c -> b v r srf () c",
            ),
            (h, w),
        )

    def _build_voxel_gaussians(
        self,
        context_subset: dict,
        depth_map: Tensor,
        voxel_features: Tensor,
        confidence_map: Tensor,
        random_scale: bool = False,
        visualization_dump: Optional[dict] = None,
        depths_raw: Optional[Tensor] = None,
        xyz_min_override: Optional[Tensor] = None,
        xyz_max_override: Optional[Tensor] = None,
        return_voxel_state: bool = False,
        cell_scale_override: Optional[float] = None,
    ) -> tuple:
        """Build voxel-based Gaussians from a subset of views.
        
        Args:
            context_subset: dict with image, extrinsics, intrinsics, near, far for the view subset
            depth_map: [b, v_sub, h, w] depth maps for the subset
            voxel_features: [b, v_sub, c, h, w] features for the subset
            confidence_map: [b, v_sub, c, h, w] confidence maps for the subset
        """
        voxel_state = self._run_voxel_encoder(
            context_subset,
            depth_map,
            voxel_features,
            confidence_map,
            random_scale=random_scale,
            xyz_min_override=xyz_min_override,
            xyz_max_override=xyz_max_override,
            cell_scale_override=cell_scale_override,
        )
        gs_cube = voxel_state["gs_cube"]
        coords_sp = voxel_state["coords_sp"]
        input_cube_tensor = voxel_state["input_cube_tensor"]
        confidence_map = voxel_state["confidence_map"]
        depth_map = voxel_state["depth_map"]
        image_for_voxel = voxel_state["image_for_voxel"]
        h, w = image_for_voxel.shape[-2:]

        gaussians, cell_params = self._build_gaussians_from_sparse_state(
            context_subset,
            gs_cube,
            coords_sp,
            input_cube_tensor,
            confidence_map=confidence_map,
            visualization_dump=visualization_dump,
            depths_raw=depths_raw,
        )

        if return_voxel_state:
            return gaussians, cell_params, voxel_state
        return gaussians, cell_params

    def _prepare_voxel_inputs(
        self,
        context_subset: dict,
        depth_map: Tensor,
        voxel_features: Tensor,
        confidence_map: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, v_sub = depth_map.shape[:2]
        image_for_voxel = context_subset["image"]
        h, w = image_for_voxel.shape[-2:]

        ds = max(int(self.cfg.voxelization_downsample_factor), 1)
        if ds > 1:
            h_ds = max(h // ds, 1)
            w_ds = max(w // ds, 1)
            image_for_voxel = rearrange(
                F.interpolate(
                    rearrange(context_subset["image"], "b v c h w -> (b v) c h w"),
                    size=(h_ds, w_ds), mode="bilinear", align_corners=True,
                ), "(b v) c h w -> b v c h w", b=b, v=v_sub,
            )
            depth_map = rearrange(
                F.interpolate(
                    rearrange(depth_map, "b v h w -> (b v) () h w"),
                    size=(h_ds, w_ds), mode="bilinear", align_corners=True,
                ), "(b v) () h w -> b v h w", b=b, v=v_sub,
            )
            voxel_features = rearrange(
                F.interpolate(
                    rearrange(voxel_features, "b v c h w -> (b v) c h w"),
                    size=(h_ds, w_ds), mode="bilinear", align_corners=True,
                ), "(b v) c h w -> b v c h w", b=b, v=v_sub,
            )
            confidence_map = rearrange(
                F.interpolate(
                    rearrange(confidence_map, "b v c h w -> (b v) c h w"),
                    size=(h_ds, w_ds), mode="bilinear", align_corners=True,
                ), "(b v) c h w -> b v c h w", b=b, v=v_sub,
            )

        if self.use_plucker_embedding:
            plucker_embed = self._compute_plucker_embedding({
                "image": image_for_voxel,
                "intrinsics": context_subset["intrinsics"],
                "extrinsics": context_subset["extrinsics"],
            })
            voxel_features = torch.cat([voxel_features, plucker_embed], dim=2)

        return image_for_voxel, depth_map, voxel_features, confidence_map

    def _voxelize_inputs(
        self,
        context_subset: dict,
        depth_map: Tensor,
        voxel_features: Tensor,
        confidence_map: Tensor,
        random_scale: bool = False,
        xyz_min_override: Optional[Tensor] = None,
        xyz_max_override: Optional[Tensor] = None,
        max_points_per_batch: int = -1,
        apply_bounds_filter: bool = True,
        cell_scale_override: Optional[float] = None,
    ) -> dict:
        image_for_voxel, depth_map, voxel_features, confidence_map = self._prepare_voxel_inputs(
            context_subset,
            depth_map,
            voxel_features,
            confidence_map,
        )
        input_cube_tensor, _ = self.gs_cube_encoder.build_voxel_inputs(
            image_for_voxel,
            depth_map,
            voxel_features,
            extrinsics=context_subset["extrinsics"],
            intrinsics=context_subset["intrinsics"],
            num_depth=self.cfg.num_depth_candidates,
            random_scale=random_scale,
            conf=rearrange(confidence_map, "b v c h w -> (b v) c h w"),
            max_points_per_batch=max_points_per_batch,
            conf_threshold=self.cfg.voxel_conf_threshold,
            xyz_min_override=xyz_min_override,
            xyz_max_override=xyz_max_override,
            apply_bounds_filter=apply_bounds_filter,
            cell_scale_override=cell_scale_override,
        )
        return {
            "input_cube_tensor": input_cube_tensor,
            "image_for_voxel": image_for_voxel,
            "depth_map": depth_map,
            "confidence_map": confidence_map,
        }

    def _run_voxel_encoder(
        self,
        context_subset: dict,
        depth_map: Tensor,
        voxel_features: Tensor,
        confidence_map: Tensor,
        random_scale: bool = False,
        xyz_min_override: Optional[Tensor] = None,
        xyz_max_override: Optional[Tensor] = None,
        max_points_per_batch: int = -1,
        apply_bounds_filter: bool = True,
        cell_scale_override: Optional[float] = None,
    ) -> dict:
        voxelized = self._voxelize_inputs(
            context_subset,
            depth_map,
            voxel_features,
            confidence_map,
            random_scale=random_scale,
            xyz_min_override=xyz_min_override,
            xyz_max_override=xyz_max_override,
            max_points_per_batch=max_points_per_batch,
            apply_bounds_filter=apply_bounds_filter,
            cell_scale_override=cell_scale_override,
        )
        gs_cube, coords_sp, _ = self.gs_cube_encoder.forward_from_voxelized(
            voxelized["input_cube_tensor"]
        )
        voxelized["gs_cube"] = gs_cube
        voxelized["coords_sp"] = coords_sp
        return voxelized

    def _resolve_world_cell_scale(self, num_context_views: int) -> float:
        if num_context_views <= 3:
            return float(self.cfg.world_cell_scale_3views)
        if num_context_views == 4:
            return float(self.cfg.world_cell_scale_4views)
        return float(self.cfg.cell_scale)

    def _build_gaussians_from_sparse_state(
        self,
        context_subset: dict,
        gs_cube: ME.SparseTensor,
        coords_sp: ME.SparseTensor,
        input_cube_tensor: GSCubeInput,
        confidence_map: Optional[Tensor] = None,
        visualization_dump: Optional[dict] = None,
        depths_raw: Optional[Tensor] = None,
        straight_through: bool = True,
    ) -> tuple[Gaussians, dict]:
        cube_feat = rearrange(gs_cube.F, "n (c gpc) -> n c gpc", gpc=self.gpc)
        cube_opacities = cube_feat[:, :1].sigmoid()
        offset_xyz = cube_feat[:, 1:4].sigmoid()
        voxel_size = input_cube_tensor.cell_sizes
        if straight_through:
            xyz = gs_cube.C.type(torch.float32)[:, 1:4] + coords_sp.F[:, 1:4] - coords_sp.F[:, 1:4].detach()
        else:
            xyz = gs_cube.C.type(torch.float32)[:, 1:4]
        xyz_tmp = xyz.clone()
        offset = offset_xyz.clone()
        for batch_idx in range(voxel_size.shape[0]):
            selected_ind = torch.where(gs_cube.C[:, 0] == batch_idx)[0]
            offset[selected_ind] = (offset_xyz[selected_ind] - 0.5) * (voxel_size[batch_idx:batch_idx + 1].unsqueeze(-1))
            xyz_tmp[selected_ind] = (xyz[selected_ind] + 0.5) * voxel_size[batch_idx] + input_cube_tensor.xyz_min[batch_idx]
        coords_xyz = rearrange(xyz_tmp, "n c -> n c ()") + offset
        rgbs = input_cube_tensor.retrieve_rgb_from_batch_coords(gs_cube.C)
        gs_cube = assign_feats(gs_cube, gs_cube.F[:, 4 * self.gpc:])
        gaussians = self.dense_gaussian_adapter.forward(
            context_subset["extrinsics"],
            context_subset["intrinsics"],
            rearrange(coords_xyz, "n c l -> n l c"),
            cube_opacities,
            gs_cube,
            input_images=rgbs,
            gpc=self.gpc,
        )

        if visualization_dump is not None:
            if confidence_map is not None:
                visualization_dump["voxel_confidence"] = rearrange(confidence_map, "b v c h w -> b v h w c")
            if depths_raw is not None:
                visualization_dump["depth"] = rearrange(depths_raw, "b v (h w) srf s -> b v h w srf s", h=context_subset["image"].shape[-2], w=context_subset["image"].shape[-1])
            visualization_dump["scales"] = gaussians.scales
            visualization_dump["rotations"] = gaussians.rotations

        cell_params = {
            "xyz_min": input_cube_tensor.xyz_min,
            "xyz_max": input_cube_tensor.xyz_max,
            "cell_sizes": input_cube_tensor.cell_sizes,
        }

        return Gaussians(
            gaussians.means,
            gaussians.covariances,
            gaussians.harmonics,
            gaussians.opacities,
        ), cell_params

    def _slice_voxel_input(self, input_cube_tensor: GSCubeInput, row_mask: Tensor) -> GSCubeInput:
        return GSCubeInput(
            feats=input_cube_tensor.sp.F[row_mask],
            coords_centers=input_cube_tensor.sp.C[row_mask],
            positions=input_cube_tensor.coords_sp.F[row_mask],
            imgs=None,
            cell_sizes=input_cube_tensor.cell_sizes,
            xyz_min=input_cube_tensor.xyz_min,
            xyz_max=input_cube_tensor.xyz_max,
            device=input_cube_tensor.sp.device,
        )

    def _coords_membership(self, source_coords: Tensor, query_coords: Tensor) -> Tensor:
        if query_coords.shape[0] == 0:
            return torch.zeros(source_coords.shape[0], dtype=torch.bool, device=source_coords.device)
        source_compare = torch.cat([source_coords[:, :1], source_coords[:, -3:]], dim=-1)
        query_compare = torch.cat([query_coords[:, :1], query_coords[:, -3:]], dim=-1)
        coords = torch.cat([source_compare, query_compare], dim=0)
        _, inverse = torch.unique(coords, dim=0, return_inverse=True)
        source_codes = inverse[: source_coords.shape[0]]
        query_codes = inverse[source_coords.shape[0] :]
        return torch.isin(source_codes, torch.unique(query_codes))

    def _concat_gaussians(self, gaussians_a: Gaussians, gaussians_b: Gaussians) -> Gaussians:
        return Gaussians(
            means=torch.cat([gaussians_a.means, gaussians_b.means], dim=1),
            covariances=torch.cat([gaussians_a.covariances, gaussians_b.covariances], dim=1),
            harmonics=torch.cat([gaussians_a.harmonics, gaussians_b.harmonics], dim=1),
            opacities=torch.cat([gaussians_a.opacities, gaussians_b.opacities], dim=1),
        )

    def _merge_sparse_states(
        self,
        base_state: dict,
        replace_mask: Tensor,
        local_state: dict,
    ) -> dict:
        keep_mask = ~replace_mask
        merged_coords = torch.cat([
            base_state["gs_cube"].C[keep_mask],
            local_state["gs_cube"].C,
        ], dim=0)
        merged_output_feats = torch.cat([
            base_state["gs_cube"].F[keep_mask],
            local_state["gs_cube"].F,
        ], dim=0)
        merged_coords_sp_feats = torch.cat([
            base_state["coords_sp"].F[keep_mask],
            local_state["coords_sp"].F,
        ], dim=0)
        merged_input = GSCubeInput(
            feats=torch.cat([
                base_state["input_cube_tensor"].sp.F[keep_mask],
                local_state["input_cube_tensor"].sp.F,
            ], dim=0),
            coords_centers=merged_coords,
            positions=torch.cat([
                base_state["input_cube_tensor"].coords_sp.F[keep_mask],
                local_state["input_cube_tensor"].coords_sp.F,
            ], dim=0),
            imgs=None,
            cell_sizes=base_state["input_cube_tensor"].cell_sizes,
            xyz_min=base_state["input_cube_tensor"].xyz_min,
            xyz_max=base_state["input_cube_tensor"].xyz_max,
            device=base_state["gs_cube"].F.device,
        )
        merged_gs_cube = ME.SparseTensor(
            features=merged_output_feats,
            coordinates=merged_coords.int(),
            device=base_state["gs_cube"].F.device,
        )
        merged_coords_sp = ME.SparseTensor(
            features=merged_coords_sp_feats,
            coordinate_map_key=merged_gs_cube.coordinate_map_key,
            coordinate_manager=merged_gs_cube.coordinate_manager,
            device=base_state["gs_cube"].F.device,
        )
        return {
            "gs_cube": merged_gs_cube,
            "coords_sp": merged_coords_sp,
            "input_cube_tensor": merged_input,
        }

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        random_scale: bool = False,
        return_selected_ind: bool = False,
        return_depth: Optional[bool] = None,
    ) -> Gaussians | dict:
        device = context["image"].device
        b, v, _, h, w = context["image"].shape
        return_depth = self.cfg.return_depth if return_depth is None else return_depth
        

        gpp = self.cfg.gaussians_per_pixel
        predictor_output = self.depth_predictor(
            context["image"],
            context["intrinsics"],
            context["extrinsics"],
            context["near"],
            context["far"],
            gaussians_per_pixel=gpp,
            deterministic=deterministic,
            return_aux=self.enable_voxelization,
            skip_2d_gaussian_head=self.enable_voxelization and (not self.cfg.voxel_compute_2d_branch),
        )
        if self.enable_voxelization:
            depths, densities, raw_gaussians, aux_dict = predictor_output
        else:
            depths, densities, raw_gaussians = predictor_output

        if self.enable_voxelization:
            if self.cfg.voxel_compute_2d_branch:
                _ = self._build_2d_gaussians(
                    context,
                    depths,
                    densities,
                    raw_gaussians,
                    gpp,
                    h,
                    w,
                    device,
                    global_step,
                )

            depth_map = rearrange(depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w).squeeze(-1).squeeze(-1)
            voxel_features = rearrange(aux_dict["voxel_features"], "(b v) c h w -> b v c h w", b=b, v=v)
            confidence_map = rearrange(aux_dict["confidence_map"], "(b v) c h w -> b v c h w", b=b, v=v)

            out_gaussians, _ = self._build_voxel_gaussians(
                context, depth_map, voxel_features, confidence_map,
                random_scale=random_scale,
                visualization_dump=visualization_dump,
                depths_raw=depths,
            )

            if return_depth:
                depth_map_out = rearrange(
                    depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
                ).squeeze(-1).squeeze(-1)
                return {
                    "gaussians": out_gaussians,
                    "depths": depth_map_out,
                }
            return out_gaussians

        gaussians = self._build_2d_gaussians(
            context,
            depths,
            densities,
            raw_gaussians,
            gpp,
            h,
            w,
            device,
            global_step,
        )
        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b v r srf spp xyzw -> b (v r srf spp) xyzw"
            )

        out_gaussians = Gaussians(
            rearrange(
                gaussians.means,
                "b v r srf spp xyz -> b (v r srf spp) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(
                gaussians.opacities,
                "b v r srf spp -> b (v r srf spp)",
            ),
        )
        if return_depth:
            depth_map = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            return {
                "gaussians": out_gaussians,
                "depths": depth_map,
            }
        return out_gaussians

    def anchor_forward(
        self,
        context,
        global_step: int,
        deterministic: bool = False,
        visualization_dump=None,
        view_base: int = 2,
        anchor_features: bool = False,
        anchor_base: int = 4,
        noise_ratio: float = 0.0,
    ) -> Gaussians | dict:
        return self.forward(
            context,
            global_step,
            deterministic=deterministic,
            visualization_dump=visualization_dump,
        )

    def world_forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        random_scale: bool = False,
        num_base_views: int = 2,
        return_depth: Optional[bool] = None,
    ) -> dict:
        """World understanding forward: encode N views once, produce base and all Gaussians.
        
        Returns dict with keys:
            - "gaussians_base": Gaussians from first num_base_views
            - "gaussians_all": Gaussians from all N views
            - "depths": depth maps (optional)
        """
        device = context["image"].device
        b, v, _, h, w = context["image"].shape
        return_depth = self.cfg.return_depth if return_depth is None else return_depth

        assert self.enable_voxelization, "world_forward requires voxelization"
        assert v > num_base_views, f"Need more than {num_base_views} views, got {v}"

        gpp = self.cfg.gaussians_per_pixel

        # 1. Run depth predictor once on all N views
        predictor_output = self.depth_predictor(
            context["image"],
            context["intrinsics"],
            context["extrinsics"],
            context["near"],
            context["far"],
            gaussians_per_pixel=gpp,
            deterministic=deterministic,
            return_aux=True,
            skip_2d_gaussian_head=True,
        )
        depths, densities, raw_gaussians, aux_dict = predictor_output

        depth_map = rearrange(depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w).squeeze(-1).squeeze(-1)
        voxel_features = rearrange(aux_dict["voxel_features"], "(b v) c h w -> b v c h w", b=b, v=v)
        confidence_map = rearrange(aux_dict["confidence_map"], "(b v) c h w -> b v c h w", b=b, v=v)
        confidence_map = confidence_map/confidence_map.mean(dim=[1,2, 3, 4], keepdim=True).clamp_min(1e-8)
        world_cell_scale = self._resolve_world_cell_scale(v)

        # 2. Build base Gaussians from first num_base_views
        base_context = {
            "image": context["image"][:, :num_base_views],
            "extrinsics": context["extrinsics"][:, :num_base_views],
            "intrinsics": context["intrinsics"][:, :num_base_views],
            "near": context["near"][:, :num_base_views],
            "far": context["far"][:, :num_base_views],
        }
        gaussians_base, base_cell_params, base_state = self._build_voxel_gaussians(
            base_context,
            depth_map[:, :num_base_views],
            voxel_features[:, :num_base_views],
            confidence_map[:, :num_base_views],
            random_scale=random_scale,
            return_voxel_state=True,
            cell_scale_override=world_cell_scale,
        )
        # Detach cell_params so overrides are treated as constants
        xyz_min_override = base_cell_params["xyz_min"].detach()
        xyz_max_override = base_cell_params["xyz_max"].detach()
        del base_cell_params

        expanded_context = {
            "image": context["image"][:, num_base_views:],
            "extrinsics": context["extrinsics"][:, num_base_views:],
            "intrinsics": context["intrinsics"][:, num_base_views:],
            "near": context["near"][:, num_base_views:],
            "far": context["far"][:, num_base_views:],
        }
        expanded_voxelized = self._voxelize_inputs(
            expanded_context,
            depth_map[:, num_base_views:],
            voxel_features[:, num_base_views:],
            confidence_map[:, num_base_views:],
            random_scale=random_scale,
            xyz_min_override=xyz_min_override,
            xyz_max_override=xyz_max_override,
            max_points_per_batch=self.cfg.expanded_voxel_topk,
            apply_bounds_filter=self.cfg.expanded_voxel_bounds_filter,
            cell_scale_override=world_cell_scale,
        )

        num_base_voxels = int(base_state["input_cube_tensor"].sp.C.shape[0])
        expanded_overlap_mask = self._coords_membership(
            expanded_voxelized["input_cube_tensor"].sp.C,
            base_state["input_cube_tensor"].sp.C,
        )
        expanded_keep_mask = ~expanded_overlap_mask
        num_dirty_voxels = int(expanded_keep_mask.sum().item())
        print(num_base_voxels, num_dirty_voxels)
        if num_dirty_voxels == 0:
            gaussians_all = gaussians_base
        else:
            expanded_input = self._slice_voxel_input(
                expanded_voxelized["input_cube_tensor"],
                expanded_keep_mask,
            )

            if expanded_input.sp.C.shape[0] == 0:
                gaussians_all = gaussians_base
            else:
                expanded_gs_cube, expanded_coords_sp, _ = self.gs_cube_encoder.forward_from_voxelized(expanded_input)
                gaussians_expanded, _ = self._build_gaussians_from_sparse_state(
                    expanded_context,
                    expanded_gs_cube,
                    expanded_coords_sp,
                    expanded_input,
                    confidence_map=expanded_voxelized["confidence_map"],
                    straight_through=False,
                )
                gaussians_all = self._concat_gaussians(gaussians_base, gaussians_expanded)

        result = {
            "gaussians_base": gaussians_base,
            "gaussians_all": gaussians_all,
            "num_base_voxels": torch.tensor(float(num_base_voxels), device=context["image"].device),
            "num_dirty_voxels": torch.tensor(float(num_dirty_voxels), device=context["image"].device),
            "world_cell_scale": torch.tensor(float(world_cell_scale), device=context["image"].device),
        }
        if return_depth:
            depth_map_out = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            result["depths"] = depth_map_out

        return result

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            return apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size * self.cfg.downscale_factor,
            )

        return data_shim
