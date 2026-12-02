"""Model-free RPC adapter; safe for CPU-only recorder/replay hosts."""
from .env import ValorantEnv
from .sequence.source_plan import SCHEMA
from .sequence.source_runtime import boundary


class PlanEnv:
    def __init__(self,scenario,*,root,realtime=False):
        self.env=ValorantEnv(scenario,root=root,realtime=realtime)
        self.env.client.allow_binary_rgb=True;self.env.client.measure_timing=True
        self.seed=None;self.initial_frame=None
        self.last_transport=None
    def call(self,command,**kw):
        reply=self.env.client.call(command,**kw)
        self.last_transport=reply.get('source_transport')
        return reply
    def reset(self,seed):
        self.env.client.allow_binary_rgb=True;self.env.client.measure_timing=True
        f=self.call('source_plan_reset',seed=seed,rgb_transport='raw-bytes-v1')['frame']
        if f['protocol']!=SCHEMA:raise ValueError('Engine lacks source-plan-v2')
        self.seed=seed;self.initial_frame=f;return f
    def start(self):
        f=self.initial_frame
        if f is None or f['tick']!=0:raise ValueError('Reset before realtime start')
        n=boundary(2)-boundary(1)
        c=dict(schema=SCHEMA,episode=f['episode'],epoch=f['epoch'],decision=0,observation=0,
               start=boundary(1),end=boundary(2),valid=[i<n for i in range(4)],keys=[[False]*7 for _ in range(4)],yaw=0.,pitch=0.)
        r=self.call('source_plan_submit',action=c)['receipt']
        if r['disposition']!='accepted' or r['tick']!=0:raise ValueError('Startup priming advanced physics')
        self.reset(self.seed);return self.call('source_start')['frame']
    def close(self):self.env.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
