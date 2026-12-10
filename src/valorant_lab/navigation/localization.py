"""Register the actual north-up player-centred HUD against known map art.

The map scale/calibration is static knowledge. No reset pose or engine info is
accepted. Floor is explicitly restricted to the independently audited region.
"""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import numpy as np
from .observation import HUD

ATLAS_SHA = 'd533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2'
ORIGIN = np.array([875.43, 369.46])
METRES_PER_TEXEL = .135634
INNER = 218
VIEW_METRES = 52.
SCALE = INNER * METRES_PER_TEXEL / VIEW_METRES


@dataclass(frozen=True, slots=True)
class PoseEstimate:
    x: float
    z: float
    yaw: float
    layer: str | None
    confidence: float
    yaw_confidence: float
    valid: bool
    reason: str
    frame_id: int
    capture_time: float


class MinimapLocalizer:
    def __init__(self, atlas, *, minimum_score=.80, minimum_margin=.03, static_region=None):
        import cv2
        self.cv = cv2
        raw = Path(atlas).read_bytes()
        if hashlib.sha256(raw).hexdigest() != ATLAS_SHA:
            raise ValueError('Static map art identity mismatch')
        rgba = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if rgba.shape != (1024, 1024, 4): raise ValueError('Unexpected atlas geometry')
        rgba = rgba[:, :, [2,1,0,3]].astype(np.float32) / 255
        alpha = rgba[...,3:4] * .95
        art = rgba[...,:3] * np.array([.95,.97,1.]) * alpha + np.array([.025,.04,.06]) * (1-alpha)
        scaled = cv2.resize((art*255).astype(np.uint8), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
        self.pad = 160
        scaled = cv2.copyMakeBorder(scaled,self.pad,self.pad,self.pad,self.pad,
            cv2.BORDER_CONSTANT,value=(6,10,15))
        self.atlas = cv2.cvtColor(scaled,cv2.COLOR_RGB2GRAY).astype(np.float32)
        self.mask = np.ones((INNER,INNER),np.uint8)
        cv2.circle(self.mask,(INNER//2,INNER//2),17,0,-1)
        self.mask[:25,INNER//2-12:INNER//2+12]=0
        self.minimum_score, self.minimum_margin = minimum_score, minimum_margin
        # Known single-floor geometry only, never live position/height truth.
        self.static_region = static_region
        self.static_layer = 'a-ground'
        self.previous_match = None
        self.arrow_templates=[]
        # Godot rasterizes at pixel centres. OpenCV integer polygons have a
        # different half-pixel convention, which can bias tiny arrow headings.
        yy,xx=np.mgrid[:28,:28]; samples=np.stack((xx+.5,yy+.5),-1)
        for yaw in np.arange(-180,180,.5):
            angle=math.radians(yaw); f=np.array([math.sin(angle),-math.cos(angle)]); side=np.array([-f[1],f[0]])
            pts=np.array([f*8.5,-f*4.5-side*5.5,-f*4.5+side*5.5])+14
            signs=[];distances=[]
            for a,b in zip(pts,np.roll(pts,-1,axis=0)):
                v=b-a;r=samples-a
                signs.append(v[0]*r[...,1]-v[1]*r[...,0])
                t=np.clip((r*v).sum(-1)/(v@v),0,1)
                distances.append(np.linalg.norm(r-t[...,None]*v,axis=-1))
            signs=np.stack(signs)
            mask=((signs>=0).all(0)|(signs<=0).all(0))&(np.min(distances,axis=0)>.65)
            self.arrow_templates.append(mask)
        self.arrow_templates=np.stack(self.arrow_templates)

    def locate(self, observation):
        cv=self.cv
        if observation.hud != HUD: raise ValueError('HUD settings changed')
        image=observation.minimap
        query=cv.cvtColor(image[3:221,3:221],cv.COLOR_RGB2GRAY).astype(np.float32)
        left=top=0;search=self.atlas
        previous=self.previous_match
        if previous and previous[0]==observation.episode_id and 0<observation.capture_time-previous[1]<.5:
            age=observation.capture_time-previous[1];radius=max(8,math.ceil(6*age*INNER/VIEW_METRES)+2)
            left=max(0,int(previous[2])-radius);top=max(0,int(previous[3])-radius)
            search=self.atlas[top:int(previous[3])+radius+INNER+1,left:int(previous[2])+radius+INNER+1]
        scores=cv.matchTemplate(search,query,cv.TM_CCOEFF_NORMED,mask=self.mask)
        scores=np.nan_to_num(scores,nan=-1,posinf=-1,neginf=-1)
        _,score,_,(u,v)=cv.minMaxLoc(scores)
        if score<self.minimum_score and (left or top):
            left=top=0
            scores=cv.matchTemplate(self.atlas,query,cv.TM_CCOEFF_NORMED,mask=self.mask)
            scores=np.nan_to_num(scores,nan=-1,posinf=-1,neginf=-1)
            _,score,_,(u,v)=cv.minMaxLoc(scores)
        other=scores.copy();other[max(v-20,0):v+21,max(u-20,0):u+21]=-1
        margin=score-float(other.max())
        # Subpixel interpolation of correlation peak, NOT access to simulator pose.
        def offset(values,i):
            if not 0<i<len(values)-1:return 0.
            a,b,c=map(float,values[i-1:i+2]);den=a-2*b+c
            return float(np.clip(.5*(a-c)/den,-.5,.5)) if den < -1e-8 else 0.
        ux=left+u+offset(scores[v],u);vy=top+v+offset(scores[:,u],v)
        position=((np.array([ux,vy])+INNER/2-self.pad)/SCALE-ORIGIN)*METRES_PER_TEXEL
        patch=image[98:126,98:126].astype(np.int16)
        white=(patch.min(-1)>220)&(patch.max(-1)-patch.min(-1)<25)
        _,components=cv.connectedComponents(white.astype(np.uint8))
        central=components[12:17,12:17]; labels,counts=np.unique(central[central>0],return_counts=True)
        if len(labels):white=components==labels[np.argmax(counts)]
        else:white[:]=False
        intersection=(self.arrow_templates&white).sum((1,2));union=(self.arrow_templates|white).sum((1,2))
        iou=intersection/np.maximum(union,1);index=int(iou.argmax());yaw=-180+index*.5
        valid=score>=self.minimum_score and margin>=self.minimum_margin and iou[index]>=.65
        # Phase one only. Overlapping floors/outside surveyed corridor are unsupported.
        layer='a-ground' if -22<=position[0]<=-10 and 9<=position[1]<=34 else None
        if self.static_region is not None:
            if hasattr(self.static_region,'recognizes'):
                supported=self.static_region.recognizes(position,observation,confidence_valid=valid)
            else:supported=self.static_region.contains(position)
            layer=self.static_layer if supported else None
        reason='' if valid else 'map_or_arrow_registration_ambiguous'
        if layer is None:
            valid=False
            reason=getattr(self.static_region,'last_rejection_reason','') or 'outside_audited_single_layer_region'
        self.previous_match=(observation.episode_id,observation.capture_time,ux,vy) if valid else None
        return PoseEstimate(float(position[0]),float(position[1]),yaw,layer,float(score),float(iou[index]),
            bool(valid),reason,observation.frame_id,observation.capture_time), {'match_margin':margin}
