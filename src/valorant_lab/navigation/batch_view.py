"""Optional bounded CPU cache of already fully validated training inputs.

No recurrent state, labels derived from predictions, or transformed observations
are cached. RGB features have their separate, stricter identity contract.
"""
from collections import OrderedDict
import time

FIELDS=('minimap','goals','previous_actions','actions','valid','expert','dt')


class ValidatedBatchView:
    def __init__(self,dataset,*,cache_mib=4096):
        if not 1<=cache_mib<=4096:raise ValueError('Projected cache must be bounded to 1..4096 MiB')
        self.dataset=dataset;self.cache=OrderedDict();self.cache_limit=cache_mib*1024**2
        self.cache_bytes=0;self.peak_bytes=0;self.hits=0;self.misses=0;self.validation_seconds=0.
        for name in ('episodes','path','manifest','direct','goal_size'):setattr(self,name,getattr(dataset,name))

    def windows(self,length=40):return self.dataset.windows(length)

    def episode(self,index):
        if index in self.cache:
            self.hits+=1;self.cache.move_to_end(index);return self.cache[index]
        start=time.monotonic();full=self.dataset.episode(index)
        # Validation remains centralized in NavigationDataset, including the
        # action-before-frame alignment, expert phase and pixel goal provenance.
        value={name:full[name].copy() for name in FIELDS}
        for array in value.values():array.flags.writeable=False
        self.misses+=1;self.validation_seconds+=time.monotonic()-start
        size=sum(x.nbytes for x in value.values())
        while self.cache and self.cache_bytes+size>self.cache_limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=sum(x.nbytes for x in old.values())
        if size<=self.cache_limit:
            self.cache[index]=value;self.cache_bytes+=size;self.peak_bytes=max(self.peak_bytes,self.cache_bytes)
        return value

    def stats(self):
        return dict(hits=self.hits,misses=self.misses,cache_bytes=self.cache_bytes,peak_bytes=self.peak_bytes,
                    budget_bytes=self.cache_limit,validation_seconds=self.validation_seconds,
                    includes_rgb=False,includes_recurrent_state=False)
