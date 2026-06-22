from typing import Optional, Union

from .encoder import Encoder
from .encoder_depthsplat import EncoderDepthSplat, EncoderDepthSplatCfg
from .encoder_voxelsplat import EncoderVoxelSplat, EncoderVoxelSplatCfg
from .efficient_encoder import EfficientEncoderCfg, EfficientEncoder
from .mono_model import MonoModelCfg, MonoModel
from .visualization.encoder_visualizer import EncoderVisualizer
from .visualization.encoder_visualizer_depthsplat import EncoderVisualizerDepthSplat

ENCODERS = {
    "efficient_encoder":(EfficientEncoder, EncoderVisualizerDepthSplat),
    "mono_model": (MonoModel, EncoderVisualizerDepthSplat),
    "depthsplat": (EncoderDepthSplat, EncoderVisualizerDepthSplat),
    "voxelsplat": (EncoderVoxelSplat, EncoderVisualizerDepthSplat),
}

EncoderCfg = EfficientEncoderCfg | MonoModelCfg | EncoderDepthSplatCfg | EncoderVoxelSplatCfg


def get_encoder(cfg: EncoderCfg, 
                gs_cube: bool, 
                vggt_meta:bool,
                knn_down:bool=False,
                gaussian_merge:bool=False,
                depth_distillation:bool=False,
                train_controller_cfg = None
                ) -> tuple[Encoder, Optional[EncoderVisualizer]]:
    encoder, visualizer = ENCODERS[cfg.name]
    if cfg.name == "depthsplat":
        encoder = encoder(cfg, gs_cube, vggt_meta, knn_down, gaussian_merge)
    if cfg.name == "voxelsplat":
        encoder = encoder(cfg, gs_cube, vggt_meta)
    if cfg.name in ["efficient_encoder", "mono_model"]:
        encoder = encoder(cfg, depth_distillation,train_controller_cfg)
    if visualizer is not None and hasattr(cfg, "visualizer"):
        visualizer = visualizer(cfg.visualizer, encoder)
    else:
        visualizer = None
    return encoder, visualizer
