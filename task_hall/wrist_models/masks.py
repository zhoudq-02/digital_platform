"""Area-centroid and minor-axis estimates from instance masks, with no hardware IO."""
import base64
import math
import zlib
import numpy as np

ENCODING = 'cropped-packbits-zlib-v1'
MAX_PIXELS = 4096 * 4096


def area_shape(points, weights=None):
    points=np.asarray(points,float)
    if weights is None:weights=np.ones(len(points))
    weights=np.asarray(weights,float);total=float(weights.sum())
    center=np.sum(points*weights[:,None],axis=0)/total
    delta=points-center
    covariance=(delta.T*weights)@delta/total
    values,vectors=np.linalg.eigh(covariance)
    if values[0]<=1e-8:raise ValueError('分割区域过细，无法确定短轴')
    axis=vectors[:,0]
    if axis[0]<0:axis=-axis
    return center,axis,float(math.sqrt(values[-1]/values[0]))


def encode_mask(mask):
    """Preserve holes and all components; crop/compress only, never resize."""
    mask=np.asarray(mask)
    if mask.ndim!=2 or mask.size>MAX_PIXELS:raise ValueError('分割掩膜尺寸无效')
    mask=(mask>.5).astype(np.uint8)
    ys,xs=np.nonzero(mask)
    if len(xs)<25:return dict(valid=False,reason='分割区域太小或为空')
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    crop=mask[y0:y1,x0:x1]
    center,axis,ratio=area_shape(np.column_stack((xs,ys)))
    packed=np.packbits(crop,axis=None).tobytes()
    data=dict(valid=True,encoding=ENCODING,roi=[x0,y0,x1-x0,y1-y0],
              data=base64.b64encode(zlib.compress(packed)).decode('ascii'),
              centroid_px=center.tolist(),minor_axis_px=axis.tolist(),axis_ratio=ratio,area_px=len(xs))
    # Tiny disconnected speckles may remain; a split instance is not one grasp.
    import cv2
    _,_,stats,_=cv2.connectedComponentsWithStats(crop,8)
    if float(stats[1:,cv2.CC_STAT_AREA].max())/len(xs)<.9:
        data.update(valid=False,reason='分割区域明显破碎，请重新识别')
    elif not contains(crop,center-[x0,y0]):
        data.update(valid=False,reason='分割质心位于空洞或轮廓外，不能直接夹取')
    return data


def decode_mask(data,image_size,*,surface=False):
    if not isinstance(data,dict):raise ValueError('缺少分割掩膜')
    # A ring's centroid lies in its hole: invalid for grasping, valid as a
    # cleaning surface. Keep all existing grasp callers strict.
    if not data.get('valid') and not (surface and data.get('reason') in (
            '分割质心位于空洞或轮廓外，不能直接夹取','分割区域明显破碎，请重新识别')):
        raise ValueError(data.get('reason','分割掩膜无效'))
    roi=data.get('roi');w,h=image_size
    if (data.get('encoding')!=ENCODING or not isinstance(roi,list) or len(roi)!=4
            or any(type(v)is not int for v in roi)):
        raise ValueError('分割掩膜编码无效')
    x,y,rw,rh=roi
    if min(x,y)<0 or min(rw,rh)<1 or x+rw>w or y+rh>h or rw*rh>MAX_PIXELS:
        raise ValueError('分割掩膜超出原始 RGB 图像')
    count=(rw*rh+7)//8
    try:
        packed=base64.b64decode(data['data'],validate=True)
        decoder=zlib.decompressobj();raw=decoder.decompress(packed,count+1)
        if len(raw)!=count or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('分割掩膜大小不匹配')
    except (KeyError,TypeError,zlib.error,ValueError) as exc:
        raise ValueError('分割掩膜数据损坏') from exc
    return np.unpackbits(np.frombuffer(raw,np.uint8),count=rw*rh).reshape(rh,rw).astype(np.uint8),np.array([x,y])


def contains(mask,point):
    x,y=np.rint(point).astype(int)
    return bool(0<=x<mask.shape[1] and 0<=y<mask.shape[0] and mask[y,x])


