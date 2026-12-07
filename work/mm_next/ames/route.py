"""Single-image lighting phase estimate for compatible Ames directional reliefs."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np

if __package__:
    from .predictor import SIZE, resize
else:
    from predictor import SIZE,resize

HERE=Path(__file__).resolve().parent
MODELS=HERE/'models'
y,x=np.indices((SIZE,SIZE),dtype=np.float32)-(SIZE-1)/2
radius=np.hypot(x,y)/SIZE
rings=np.stack([((radius>=r)&(radius<r+.024)) for r in np.linspace(.24,.44,12)])
axis=np.stack((np.divide(x,np.maximum(1,np.hypot(x,y))),np.divide(y,np.maximum(1,np.hypot(x,y)))))
proof=(rings[:,None]*axis[None]/rings.sum(axis=(1,2))[:,None,None,None]).reshape(24,-1)


def rim_harmonic(images):
    return np.asarray(images,dtype=np.float32).reshape(-1,SIZE*SIZE) @ proof.T


def gate(phase, tolerance, confidence):
    angle=np.degrees(np.arctan2(phase[:,1],phase[:,0]))
    mass=np.linalg.norm(phase,axis=1)
    return (np.abs(angle)<=tolerance)&(mass>=confidence), (np.abs(angle)>=180-tolerance)&(mass>=confidence)


def corrected(grey,p,t,mix):
    # Center each model field on its own frozen probability threshold before blending.
    if __package__:
        from .predictor import model_prob
    else:
        from predictor import model_prob
    mean,std,coef=coefficients()
    h=rim_harmonic(resize(grey,(SIZE,SIZE)))
    w=(h-mean) / std
    phase=w@coef
    standard,invert=gate(phase,mix['tolerance_degrees'],mix['phase_strength'])
    route='multilight-trained'
    if standard[0] or invert[0]:
        q,q_t=model_prob(1-grey if invert[0] else grey,'nominal')
        share=mix['nominal_fraction']
        p=t + (1-share)*(p-t) + share*(q-q_t)
        route='routed_nominal_inverted' if invert[0] else 'routed_nominal'
    theta=float(np.degrees(np.arctan2(phase[0,1],phase[0,0])))
    return p,route,theta,float(np.linalg.norm(phase))


@lru_cache(maxsize=1)
def coefficients():
    with np.load(MODELS/'routing.npz') as packet:
        return packet['mean'],packet['std'],packet['coef']


def main():
    from train import cached, ANGLES, dice_grid, predict
    from predictor import weights,features
    import torch
    torch.set_num_threads(3)
    tx,_,train=cached('train'); vx,truth,dev=cached('dev')
    tx_img=tx[:,:,0]; dev_img=vx[:,:,0]
    train_f=rim_harmonic(tx_img); dev_f=rim_harmonic(dev_img)
    mean=train_f.mean(0); std=np.maximum(.0002,train_f.std(0))
    normalized=(train_f-mean)/std
    vectors=np.column_stack((np.cos(np.deg2rad(ANGLES)),np.sin(np.deg2rad(ANGLES))))
    want=np.tile(vectors,(len(tx_img),1))
    coef=np.linalg.solve(normalized.T@normalized+1.2*np.eye(normalized.shape[1]),normalized.T@want)
    phase=(dev_f-mean)/std@coef
    learned,lcfg=weights('multilight-trained'); base,bcfg=weights('nominal')
    p=predict(learned,vx,torch.device('cpu'))
    n=predict(base,vx,torch.device('cpu'))
    flips=np.stack([features(1-r.astype(np.float32)) for r in dev_img.reshape(-1,SIZE,SIZE)]).reshape(vx.shape)
    ni=predict(base,flips,torch.device('cpu'))
    t=lcfg['thresholds'][0]; tn=bcfg['thresholds'][0]
    truth=truth.astype(bool)
    before=dice_grid(p,truth,t).mean(axis=0)
    def objective(per_angle):
        return float(.82*per_angle.mean()+.12*per_angle[0]+.06*per_angle.min())
    best=(objective(before), {'mode':'multilight_only'},before)
    for cutoff in (10,14,18,22):
      for minimum in (.50,.62,.73):
        direct,reverse=gate(phase,cutoff,minimum)
        direct=direct.reshape(dev_img.shape[:2]); reverse=reverse.reshape(dev_img.shape[:2])
        for w in (.45,.70,1.0):
            joint=p.copy()
            for mask,q in ((direct,n),(reverse,ni)):
                joint[mask]=t+(1-w)*(p[mask]-t)+w*(q[mask]-tn)
            per=dice_grid(joint,truth,t).mean(axis=0)
            cfg={'mode':'image_phase_route','tolerance_degrees':cutoff,'phase_strength':minimum,'nominal_fraction':w,
                 'direct_by_angle':direct.sum(axis=0).tolist(),'inverted_by_angle':reverse.sum(axis=0).tolist()}
            if objective(per)>best[0]+.0001: best=(objective(per),cfg,per)
    path=MODELS/'routing.npz'; np.savez_compressed(path,mean=mean,std=std,coef=coef)
    details=dict(best[1],dev_mean=float(best[2].mean()),dev_per_angle=best[2].tolist(),baseline_dev_mean=float(before.mean()),
                 baseline_dev_per_angle=before.tolist(),train_groups=train['groups'],dev_groups=dev['groups'],test_used=False,
                 coefficient_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 augmented_model_sha256=hashlib.sha256((MODELS/'multilight-trained.pt').read_bytes()).hexdigest())
    cfg=MODELS/'relief-route.json';cfg.write_text(json.dumps(details,indent=2)+'\n');print(json.dumps(details,indent=2),flush=True)


if __name__=='__main__':main()
