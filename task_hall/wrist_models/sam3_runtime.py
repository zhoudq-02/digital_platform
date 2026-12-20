"""Shared, lazy SAM 3 setup for offline annotation and persistent live inference."""
from pathlib import Path


def create_predictor(weight, device, *, confidence=.5, iou=.7, predictor_factory=None):
    weight=Path(weight)
    if not weight.is_file():
        raise FileNotFoundError('缺少 SAM 3 权重：'+str(weight)+
            '；请先在 https://huggingface.co/facebook/sam3 申请访问并下载 sam3.pt，'
            '放入工程 models 目录，或填写已有权重路径')
    if predictor_factory is None:
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
            import clip
            from timm.layers import DropPath, Mlp
        except ImportError as exc:
            raise RuntimeError('SAM 3 依赖不完整：需要支持 SAM3SemanticPredictor 的 Ultralytics、timm 和 Ultralytics/CLIP；'+str(exc)) from exc
        if not callable(clip.simple_tokenizer.SimpleTokenizer()):
            raise RuntimeError('SAM 3 需要 Ultralytics/CLIP 分词器；当前 SimpleTokenizer 不支持文字提示')
        predictor_factory=SAM3SemanticPredictor
    predictor=predictor_factory(overrides=dict(model=str(weight),task='segment',mode='predict',
        device=device,imgsz=1008,conf=confidence,iou=iou,
        quantize=16 if device.startswith('cuda') else None,save=False,verbose=False))
    predictor.setup_model(verbose=False)
    return predictor
