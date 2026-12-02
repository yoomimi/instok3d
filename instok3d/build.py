"""Builds the components of a run from the sections of its config.

Every section is passed to the constructor of its class as keyword arguments; ``name``
selects the class where a section has several.
"""

from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf


def _kwargs(cfg: DictConfig) -> Dict[str, Any]:
    kwargs = OmegaConf.to_container(cfg, resolve=True)
    kwargs.pop('name', None)
    return kwargs


def build_datamodule(cfg: DictConfig):
    from instok3d.data.unified import UnifiedSceneDataModule
    return UnifiedSceneDataModule(**_kwargs(cfg))


def build_backbone(cfg: DictConfig):
    from instok3d.backbones.vggt_intr import VGGTIntrBackbone
    return VGGTIntrBackbone(**_kwargs(cfg))


def build_model(cfg: DictConfig):
    if cfg.name == 'tokenizer':
        from instok3d.models.anchor_recon import AnchorReconstructionModel as model_cls
    elif cfg.name == 'pixel_aligned':
        from instok3d.models.pixel_aligned import PixelAlignedReconstructionModel as model_cls
    elif cfg.name == 'feature_lifting':
        from instok3d.models.feature_lifting import FeatureLiftingModel as model_cls
    else:
        raise ValueError(f'Unknown model.name: {cfg.name}')
    return model_cls(**_kwargs(cfg))


def build_teacher(cfg: Optional[DictConfig]):
    if cfg is None:
        return None
    from instok3d.teachers.lseg import LSegTeacher
    return LSegTeacher(**_kwargs(cfg))


def build_solver(cfg: DictConfig, model, backbone, teacher=None):
    if cfg.name == 'recon':
        from instok3d.solvers.recon import ReconSolver
        return ReconSolver(model=model, backbone=backbone, **_kwargs(cfg))
    if cfg.name == 'semantic':
        from instok3d.solvers.semantic import SemanticSolver
        return SemanticSolver(model=model, backbone=backbone, teacher=teacher, **_kwargs(cfg))
    raise ValueError(f'Unknown solver.name: {cfg.name}')


def build_evaluator(cfg: DictConfig, solver, output_dir: str):
    if cfg.name == 'unified_vis':
        from instok3d.evaluators.unified_vis import UnifiedVisEvaluator as evaluator_cls
    elif cfg.name == 'benchmark_recon':
        from instok3d.evaluators.benchmark_recon import BenchmarkReconEvaluator as evaluator_cls
    elif cfg.name == 'semantic':
        from instok3d.evaluators.semantic import SemanticEvaluator as evaluator_cls
    elif cfg.name == 'export_gaussians':
        from instok3d.evaluators.export_gaussians import GaussianExportEvaluator as evaluator_cls
    else:
        raise ValueError(f'Unknown eval.name: {cfg.name}')
    return evaluator_cls(solver=solver, output_dir=output_dir, **_kwargs(cfg))


def build_solver_from_config(cfg: DictConfig):
    """Model, backbone, optional teacher and the solver that holds them."""
    model = build_model(cfg.model)
    backbone = build_backbone(cfg.backbone)
    teacher = build_teacher(cfg.get('teacher'))
    return build_solver(cfg.solver, model, backbone, teacher)
