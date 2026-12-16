import numpy as np
import torch

import phase1 as flow


DEGREE = 16
SIGMA = .25
SCALE = (1., .30)


def time_basis(t, transform=None):
    """The trial factor and its derivatives at arbitrary elapsed times."""
    t=np.asarray(t,dtype=float)
    k=2/np.log1p(flow.T_MAX/SIGMA)
    s=k*np.log1p(t/SIGMA)-1
    ds=k/(t+SIGMA)
    dds=-ds/(t+SIGMA)
    g=t*t/(t+SIGMA)
    dg=1-(SIGMA/(t+SIGMA))**2
    ddg=2*SIGMA**2/(t+SIGMA)**3
    c=np.polynomial.chebyshev.chebvander(s,DEGREE)
    first=c[:,:DEGREE]@DERIVATIVE
    second=c[:,:DEGREE-1]@SECOND_DERIVATIVE
    f=g[:,None]*c
    d=dg[:,None]*c+(g*ds)[:,None]*first
    dd=ddg[:,None]*c+(2*dg*ds+g*dds)[:,None]*first+(g*ds**2)[:,None]*second
    basis=np.stack((f,d,dd),axis=-2)
    return basis if transform is None else basis@transform


IDENTITY=np.eye(DEGREE+1)
DERIVATIVE=np.polynomial.chebyshev.chebder(IDENTITY,axis=0)
SECOND_DERIVATIVE=np.polynomial.chebyshev.chebder(IDENTITY,m=2,axis=0)


def orthogonalization():
    # Orthogonalize the response of the fixed temporal basis under the linear
    # drag residual. This uses only time coordinates, no carrier or trajectory.
    u=(np.arange(4096)+.5)/4096
    f=time_basis(flow.T_MAX*u**1.5)
    _,r=np.linalg.qr((f[:,1,:]+flow.TAU*f[:,2,:])/np.sqrt(len(u)))
    return np.linalg.solve(r,IDENTITY)


class DirectPINN(torch.nn.Module):
    """Single-query neural trajectory with exact initial position and velocity."""
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.Sequential(
            torch.nn.Linear(8,64),torch.nn.Tanh(),
            torch.nn.Linear(64,64),torch.nn.Tanh(),
            torch.nn.Linear(64,64),torch.nn.Tanh(),
            torch.nn.Linear(64,2*(DEGREE+1)))
        self.register_buffer("scale",torch.tensor(SCALE))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def coefficients(self,z):
        return self.layers(flow.features(z,torch)).reshape(-1,DEGREE+1,2)*self.scale


class DirectPredictor:
    def __init__(self,model,transform):
        self.layers=[(m.weight.detach().numpy().T.astype(float),m.bias.detach().numpy().astype(float))
                     for m in model.layers if isinstance(m,torch.nn.Linear)]
        self.scale=np.array(SCALE)
        self.transform=transform

    def predict(self,initial,times):
        z=np.asarray(initial,dtype=float).reshape(-1,4)
        t=np.broadcast_to(np.asarray(times,dtype=float),(len(z),))
        if not (np.isfinite(t).all() and (0 <= t).all() and (t <= flow.T_MAX+1e-10).all()):
            raise ValueError(f"Elapsed time must be in [0, {flow.T_MAX:g}].")
        a=flow.features(z,np)
        for w,b in self.layers[:-1]:
            a=np.tanh(a@w+b)
        w,b=self.layers[-1]
        coefficient=(a@w+b).reshape(-1,DEGREE+1,2)*self.scale
        correction=time_basis(t,self.transform)@coefficient
        q=z[:,:2]+t[:,None]*z[:,2:]+correction[:,0]
        v=z[:,2:]+correction[:,1]
        return np.concatenate((q,v),axis=1)

    def trace_grid(self,initial,ages,fractions):
        queries=np.repeat(initial,len(fractions),axis=0)
        times=(ages[:,None]*fractions).ravel()
        return self.predict(queries,times).reshape(len(ages),len(fractions),4)
