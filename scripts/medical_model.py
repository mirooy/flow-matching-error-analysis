"""Small time-conditioned U-Net. No stochastic layers or batch-dependent normalization."""
import torch
from torch import nn
import torch.nn.functional as F
class Block(nn.Module):
 def __init__(self,cin,cout):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU(),nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU())
 def forward(self,x):return self.net(x)
class UNet(nn.Module):
 def __init__(self,width=16):
  super().__init__();self.a=Block(2,width);self.b=Block(width,width*2);self.c=Block(width*2,width*4);self.d=Block(width*6,width*2);self.e=Block(width*3,width);self.out=nn.Conv2d(width,1,1)
 def forward(self,t,x):
  t=torch.as_tensor(t,device=x.device,dtype=x.dtype)
  if t.numel()==1:t=t.expand(x.shape[0])
  t=t.reshape(-1,1,1,1).expand(-1,1,28,28)
  a=self.a(torch.cat([x,t],1));b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2))
  d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='nearest'),b],1));e=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='nearest'),a],1))
  return self.out(e)
def features(x):
 """Fixed multiscale intensity features, not a medical-semantic representation."""
 return torch.cat([F.avg_pool2d(x,2).flatten(1)/14,F.avg_pool2d(x,4).flatten(1)/7],1)/(2**.5)
@torch.no_grad()
def fixed(net,z,solver,nfe):
 # Euler consumes one field call per step, Heun two. Reject invalid requests.
 if solver not in ('euler','heun'):raise ValueError('solver must be euler or heun')
 if isinstance(nfe,bool) or not isinstance(nfe,int) or nfe<=0:raise ValueError('NFE must be a positive integer')
 if solver=='heun' and nfe%2:raise ValueError('Heun requires an even NFE')
 steps=nfe if solver=='euler' else nfe//2;h=1/steps;x=z.clone()
 for i in range(steps):
  v=net(i*h,x)
  if solver=='euler':x=x+h*v
  else:x=x+h*(v+net((i+1)*h,x+h*v))/2
 return x
