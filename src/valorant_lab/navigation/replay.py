"""Post-run presentation only; actual capture intervals, no policy-frame overlays."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw


def save_replay(path, observations, *, label):
    """Encode small RGB + native minimap at recorded variable frame durations.

    Called only after input release. This output is never a training source.
    A display frame may span an observation gap; it is not another observation.
    """
    if not observations or len(observations)>1200:
        raise ValueError('Replay requires 1..1200 actual observations')
    captures=np.asarray([x[0] for x in observations],float)
    gaps=np.diff(captures)
    if not np.isfinite(captures).all() or (gaps<=0).any():
        raise ValueError('Replay capture order is invalid')
    durations=np.maximum(1,np.rint(np.r_[gaps,np.median(gaps) if len(gaps) else .05]*1000)).astype(int)
    images=[]
    for i,(_,rgb,minimap) in enumerate(observations):
        if rgb.shape!=(150,280,3) or minimap.shape!=(224,224,3):
            raise ValueError('Replay must use original public image sizes')
        canvas=Image.new('RGB',(536,262),(16,23,30))
        canvas.paste(Image.fromarray(rgb),(8,32));canvas.paste(Image.fromarray(minimap),(304,32))
        draw=ImageDraw.Draw(canvas)
        draw.text((8,8),f'{label} | {captures[i]-captures[0]:.2f}s | observed frame {i}',fill='white')
        draw.text((8,198),'Actual policy RGB / native HUD crop',fill='white')
        draw.text((8,215),'Variable capture timing; post-run view only',fill='white')
        images.append(canvas)
    path=Path(path)
    images[0].save(path,format='WEBP',save_all=True,append_images=images[1:],
                   duration=durations.tolist(),loop=0,quality=72,method=2)
    receipt={'observations':len(images),'capture_span_seconds':float(captures[-1]-captures[0]),
             'presentation_seconds':float(durations.sum()/1000),'max_observation_gap_seconds':float(gaps.max()) if len(gaps) else 0.,
             'train_eligible':False,'timing':'actual capture intervals; last frame one median interval',
             'file':path.name,'bytes':path.stat().st_size}
    path.with_suffix('.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt
