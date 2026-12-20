#!/usr/bin/env python3
"""Reusable inference engine and GUI worker in an isolated environment; RGB only."""
import argparse, contextlib, json, math, socket, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Optional text-tokenizer dependencies installed only for this project.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'model/.runtime/yoloe'))
from wrist_models.protocol import receive, send
from wrist_models.prompts import DEFAULT_TEXT_PROMPTS, model_mode, parse_prompts, uses_text_prompts

def select_device(requested):
    if requested == 'cpu': return dict(device='cpu', device_name='CPU', device_note='已选择 CPU')
    if requested not in ('auto','cuda:0'): raise ValueError('推理设备应为 auto、cuda:0 或 cpu')
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available(): return dict(device='cuda:0',device_name=torch.cuda.get_device_name(0),device_note='CUDA GPU')
    if requested == 'cuda:0': raise RuntimeError('CUDA 不可用，请检查 NVIDIA 驱动和 GPU 版 PyTorch')
    return dict(device='cpu',device_name='CPU',device_note='CUDA 不可用，已回退 CPU')

class Engine:
    def __init__(self, model_path, device='auto', text_prompts=DEFAULT_TEXT_PROMPTS):
        self.path=Path(model_path).resolve()
        if not self.path.is_file(): raise FileNotFoundError('模型文件不存在：'+str(self.path))
        self.runtime=select_device(device); self.mode=model_mode(self.path)
        prompts=parse_prompts(text_prompts) if uses_text_prompts(self.path) else None
        if self.mode=='sam3':
            from wrist_models.sam3_runtime import create_predictor
            self.model=create_predictor(self.path,self.runtime['device'])
            self.names=dict(enumerate(prompts));self.task='segment'
            return
        from ultralytics import YOLO
        # YOLO dispatches YOLOE automatically; preserve its segmentation task.
        self.model=YOLO(str(self.path))
        if self.model.task not in ('detect','segment'): raise ValueError('需要检测或实例分割模型')
        if prompts is not None:
            self._set_text_classes(prompts)
        names=self.model.names
        self.names={int(k):str(v) for k,v in (names.items() if isinstance(names,dict) else enumerate(names))}
        self.task=self.model.task
    def _set_text_classes(self,prompts):
        # Use a local text encoder, without an implicit runtime download.
        import importlib.util
        if importlib.util.find_spec('clip') is None:
            raise RuntimeError('文字提示缺少 CLIP 分词器，请检查 model/.runtime/yoloe')
        variant=getattr(self.model.model,'text_model','mobileclip:blt')
        if variant not in ('mobileclip2:b','mobileclip:blt'):
            raise ValueError('暂不支持此文字编码器：'+str(variant))
        filename='mobileclip2_b.ts' if variant=='mobileclip2:b' else 'mobileclip_blt.ts'
        weight=self.path.parent/filename
        if not weight.is_file(): raise FileNotFoundError('缺少文字编码器：'+str(weight))
        from ultralytics.nn.text_model import MobileCLIPTS
        self.model.to(self.runtime['device'])
        self.model.model.clip_model=MobileCLIPTS(device=next(self.model.model.parameters()).device,weight=str(weight))
        embeddings=self.model.model.get_text_pe(prompts,cache_clip_model=True)
        self.model.set_classes(prompts,embeddings)
        # The embeddings remain in the detector; the large encoder is no longer needed.
        del self.model.model.clip_model
    def info(self): return dict(names=self.names,model=str(self.path),model_mode=self.mode,task=self.task,detections=[],**self.runtime)
    def predict(self,rgb,confidence=.5,classes=''):
        import numpy as np
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3: raise ValueError('需要 uint8 RGB 图像')
        if not math.isfinite(confidence) or not .05<=confidence<=1: raise ValueError('置信度应为 0.05～1')
        chosen=[]
        for token in (v.strip() for v in classes.split(',') if v.strip()):
            if token.isdigit() and int(token) in self.names: chosen.append(int(token)); continue
            matches=[k for k,v in self.names.items() if v.lower()==token.lower()]
            if not matches: raise ValueError('模型没有此类别：'+token)
            chosen.extend(matches)
        chosen=list(dict.fromkeys(chosen));started=time.perf_counter();output=self.info()
        bgr=rgb[:,:,::-1].copy()
        if self.mode=='sam3':
            # Prompt IDs stay tied to the full vocabulary, even when a search
            # only queries one class. Never reuse a different frame's features.
            self.model.args.conf=confidence
            self.model.reset_image()
            try:
                self.model.set_image(bgr)
                for cid in chosen or self.names:
                    results=self.model(text=[self.names[cid]])
                    if len(results)!=1:raise ValueError('SAM 3 未返回单张图像的结果')
                    output['detections'].extend(self._detections(results[0],rgb,class_id=cid))
            finally:self.model.reset_image()
        else:
            result=self.model.predict(source=bgr,conf=confidence,classes=chosen or None,imgsz=640,device=self.runtime['device'],verbose=False,retina_masks=self.task=='segment')[0]
            output['detections']=self._detections(result,rgb)
        output.update(inference_ms=(time.perf_counter()-started)*1000,image_size=[rgb.shape[1],rgb.shape[0]])
        output['detections'].sort(key=lambda d:d['confidence'],reverse=True); return output

    def _detections(self,result,rgb,*,class_id=None):
        import numpy as np
        boxes=result.boxes
        if boxes is None:raise ValueError('模型缺少检测结果，不能当作无目标图像')
        xyxy=boxes.xyxy.cpu().numpy();classes=boxes.cls.cpu().numpy();scores=boxes.conf.cpu().numpy()
        if len(xyxy)!=len(classes) or len(xyxy)!=len(scores):raise ValueError('模型返回的框、类别和置信度数量不一致')
        if class_id is not None and np.any(classes!=0):raise ValueError('SAM 3 单提示返回了未知类别 ID')
        masks=getattr(result,'masks',None)
        masks=masks.data.cpu().numpy() if masks is not None else None
        if class_id is not None and len(xyxy) and (masks is None or len(masks)!=len(xyxy) or masks.shape[1:]!=rgb.shape[:2]):
            raise ValueError('SAM 3 未返回与原始 RGB 对齐的分割掩膜')
        detections=[]
        for index,(box,cls,conf) in enumerate(zip(xyxy,classes,scores)):
            if not np.isfinite(conf) or not 0<=conf<=1:raise ValueError('模型返回的置信度无效')
            if class_id is not None:
                if np.asarray(box).shape!=(4,) or not np.isfinite(box).all():raise ValueError('SAM 3 返回的目标框无效')
                # SAM's raw box head may extend outside the image. Its masks
                # already use original-image coordinates; clip boxes only.
                box=np.clip(box,[0,0,0,0],[rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]])
                if box[0]>=box[2] or box[1]>=box[3]:continue
            x1,y1,x2,y2=map(float,box);cid=int(cls) if class_id is None else class_id
            detection=dict(box=[x1,y1,x2,y2],pixel=[(x1+x2)/2,(y1+y2)/2],class_id=cid,name=self.names[cid],confidence=float(conf))
            if self.task=='segment':
                from wrist_models.masks import encode_mask
                try:
                    if masks is None or index>=len(masks) or masks[index].shape!=rgb.shape[:2]:
                        raise ValueError('模型未返回与原始 RGB 对齐的分割掩膜')
                    segmentation=encode_mask(masks[index])
                except ValueError as exc:segmentation=dict(valid=False,reason=str(exc))
                detection['segmentation']=segmentation
                if segmentation.get('valid'):detection['pixel']=segmentation['centroid_px']
            detections.append(detection)
        return detections

def infer(model_path,image_path=None,confidence=.5,classes='',device='cpu',text_prompts=DEFAULT_TEXT_PROMPTS):
    from PIL import Image
    import numpy as np
    engine=Engine(model_path,device,text_prompts)
    return engine.info() if image_path is None else engine.predict(np.asarray(Image.open(image_path).convert('RGB')),confidence,classes)

def serve(model,device,fd,text_prompts=DEFAULT_TEXT_PROMPTS):
    import numpy as np
    with socket.socket(fileno=fd) as connection:
        try:
            engine=Engine(model,device,text_prompts)
            # Warm one SAM concept, not every configured class, before ready.
            engine.predict(np.zeros((400,640,3),np.uint8),classes='0' if engine.mode=='sam3' else '')
            send(connection,dict(kind='ready',**engine.info()))
            while True:
                request,payload=receive(connection); rid=request.get('request_id')
                try:
                    if request.get('kind')!='infer': raise ValueError('未知 YOLO 请求')
                    w,h=request['image_size']
                    if type(w)is not int or type(h)is not int or not 0<w<=4096 or not 0<h<=4096 or len(payload)!=w*h*3: raise ValueError('RGB 帧尺寸不匹配')
                    result=engine.predict(np.frombuffer(payload,np.uint8).reshape(h,w,3),request['confidence'],request['classes'])
                    send(connection,dict(kind='result',request_id=rid,**result))
                except Exception as exc: send(connection,dict(kind='error',request_id=rid,error=str(exc)))
        except (EOFError,BrokenPipeError,ConnectionResetError): return
        except Exception as exc: send(connection,dict(kind='error',error=str(exc)))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True);p.add_argument('--device',choices=['auto','cuda:0','cpu'],default='auto');p.add_argument('--serve',action='store_true');p.add_argument('--fd',type=int);p.add_argument('--output');p.add_argument('--image');p.add_argument('--confidence',type=float,default=.5);p.add_argument('--classes',default='');p.add_argument('--text-prompts',default=DEFAULT_TEXT_PROMPTS); a=p.parse_args()
    if a.serve:
        if a.fd is None:p.error('--serve 需要 --fd')
        with contextlib.redirect_stdout(sys.stderr):serve(a.model,a.device,a.fd,a.text_prompts)
        return 0
    if not a.output:p.error('单帧模式需要 --output')
    try:r=infer(a.model,a.image,a.confidence,a.classes,a.device,a.text_prompts)
    except Exception as e:r={'error':str(e)}
    Path(a.output).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');return 1 if 'error' in r else 0
if __name__=='__main__':raise SystemExit(main())
