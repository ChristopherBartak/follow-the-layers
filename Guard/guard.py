"""Decide on whole connected edits. Never use withheld reference pixels."""
import numpy as np
from scipy import ndimage as nd

def blocks(shift,wide,field):
 valid=np.isfinite(shift)&np.isfinite(wide)
 changed=valid&(abs(wide-shift)>0.2)
 labels,n=nd.label(changed)
 if not n:return labels,None
 def sums(values):return np.bincount(labels.ravel(),weights=np.where(changed,values,0.).ravel(),minlength=n+1)[1:]
 count=sums(1.)
 borders=np.zeros(n);costs=np.zeros((2,n));jumps=np.zeros_like(costs)
 for axis in [0,1]:
  a,b=(slice(1,None),slice(None)),(slice(None,-1),slice(None))
  if axis:a,b=a[::-1],b[::-1]
  ok=valid[a]&valid[b]
  edge=(labels[a]!=labels[b])&ok
  ix=(labels[a]+labels[b])[edge]
  borders+=np.bincount(ix,minlength=n+1)[1:]
  own=np.maximum(labels[a],labels[b])
  pick=ok&(own>0)
  ix=own[pick]
  # Neighboring layers' local slope is a control for tilted papyrus.
  trend=(field[a]-field[b])[pick]
  for k,h in enumerate((shift,wide)):
   delta=(h[a]-h[b])[pick]
   err=abs(delta-trend)
   costs[k]+=np.bincount(ix,weights=np.clip(err-2,0,12),minlength=n+1)[1:]
   jumps[k]+=np.bincount(ix,weights=(abs(delta)>8)*1.,minlength=n+1)[1:]
 rows=np.stack([count,borders,*costs,*jumps,sums(abs(shift-field))/count,sums(abs(wide-field))/count,sums(abs(wide-shift))/count],1)
 return labels,rows
def protected(shift,wide,field):
 labels,rows=blocks(shift,wide,field)
 if rows is None:return shift.copy()
 accept=(rows[:,2]>rows[:,3])&(rows[:,4]>rows[:,5])
 return np.where(np.r_[False,accept][labels],wide,shift)
def correction(xs,site,clicks):
 from repair import correction as propose
 raw,offset,proposal,field=propose(xs,site,clicks)
 return raw,offset,protected(offset,proposal,field),field
