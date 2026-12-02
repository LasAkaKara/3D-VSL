"""Experimental batched bounded camera refinement; production stays on SciPy.

The objective matches calibrate.Bundle. The damped Gauss--Newton/IRLS steps and
stopping rules differ from SciPy TRF. Each frame has 18 local coordinates and
shares camera parameters and five log bone lengths with the other frames.
"""
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch


def skew(x):
    zero = torch.zeros_like(x[..., 0])
    a, b, c = x.unbind(-1)
    return torch.stack((zero, -c, b, c, zero, -a, -b, a, zero), -1).reshape(*x.shape[:-1], 3, 3)


def rotation_and_right_jacobian(x):
    theta2 = x.square().sum(-1)
    theta = theta2.clamp_min(1e-30).sqrt()
    small = theta2 < 1e-8
    a = torch.where(small, 1-theta2/6+theta2.square()/120, theta.sin()/theta)
    b = torch.where(small, .5-theta2/24+theta2.square()/720, (1-theta.cos())/theta.square())
    c = torch.where(small, 1/6-theta2/120+theta2.square()/5040,
                    (theta-theta.sin())/theta.pow(3))
    cross = skew(x)
    cross2 = cross @ cross
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    return eye+a[..., None, None]*cross+b[..., None, None]*cross2, \
        eye-b[..., None, None]*cross+c[..., None, None]*cross2


class TensorBundle:
    """Batch arbitrary takes with the same model; pad absent frames with zeros."""

    def __init__(self, bundles, device='cuda', dtype=torch.float64):
        if not bundles:
            raise ValueError('Empty start batch')
        self.bundles = bundles
        self.config = bundles[0].config
        self.frames = max(b.frames for b in bundles)
        self.focal_col = bundles[0].focal_col
        self.center_col = bundles[0].center_col
        self.camera_cols = bundles[0].point_col
        self.global_cols = self.camera_cols+5
        self.device, self.dtype = device, dtype
        for b in bundles[1:]:
            if (b.focal_col, b.center_col, b.point_col) != (
                    self.focal_col, self.center_col, self.camera_cols):
                raise ValueError('Batch requires the same intrinsics model')
        def tensor(x):
            return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)
        self.tensor = tensor
        self.K0 = tensor(np.stack([b.K0 for b in bundles]))
        self.wh = tensor(np.stack([b.dimensions for b in bundles]))
        pixels, weights, xyz, globals_, lower, upper, supports = [], [], [], [], [], [], []
        for b in bundles:
            p = np.zeros((self.frames*6, 3, 2))
            w = np.zeros((self.frames*6, 3))
            x = np.zeros((self.frames*6, 3))
            active = np.zeros(self.frames*6,dtype=bool)
            active[:b.frames*6] = b.supported
            p[active], w[active] = b.pixels, b.weights
            x[active] = b.x0[b.point_col:b.bone_col].reshape(-1, 3)
            supports.append(active.reshape(self.frames,6))
            pixels.append(p.reshape(self.frames, 6, 3, 2).transpose(0, 2, 1, 3))
            weights.append(w.reshape(self.frames, 6, 3).transpose(0, 2, 1))
            xyz.append(x.reshape(self.frames, 6, 3))
            globals_.append(np.r_[b.x0[:b.point_col], b.x0[b.bone_col:]])
            lower.append(np.r_[b.bounds[0][:b.point_col], b.bounds[0][b.bone_col:]])
            upper.append(np.r_[b.bounds[1][:b.point_col], b.bounds[1][b.bone_col:]])
        # Zero confidence does not suppress NaN arithmetic. CPU Bundle omits
        # these observation rows entirely; GPU keeps zero-valued padded rows.
        self.pixels = torch.nan_to_num(tensor(pixels))
        self.weights = tensor(weights)
        self.observed = self.weights > 0
        self.g, self.x = tensor(globals_), tensor(xyz)
        self.lower, self.upper = tensor(lower), tensor(upper)
        self.bones = torch.tensor([[0,1],[0,2],[2,4],[1,3],[3,5]], device=device)
        support = torch.as_tensor(np.stack(supports), device=device)
        self.bone_support = support[:, :, self.bones[:, 0]] & support[:, :, self.bones[:, 1]]
        self.eye6 = torch.eye(6, dtype=dtype, device=device)

    def evaluate(self, g, x, jacobian=False):
        B, F = x.shape[:2]
        cfg = self.config
        r1, jr1 = rotation_and_right_jacobian(g[:, :3])
        r2, jr2 = rotation_and_right_jacobian(g[:, 5:8])
        identity = torch.eye(3, device=x.device, dtype=x.dtype).expand(B, 3, 3)
        R = torch.stack((identity, r1, r2), 1)
        az, el = g[:, 3], g[:, 4]
        ca, sa, ce, se = az.cos(), az.sin(), el.cos(), el.sin()
        left = torch.stack((ce*ca, se, ce*sa), -1)
        t = torch.stack((torch.zeros_like(left), left, g[:, 8:11]), 1)
        focal = self.K0[:, :, 0, 0]
        if self.focal_col is not None:
            focal = g[:, self.focal_col:self.focal_col+3].exp()*self.wh[:, :, 0]
        center = self.K0[:, :, :2, 2]
        if self.center_col is not None:
            center = (g[:, self.center_col:self.center_col+6].reshape(B, 3, 2)+.5)*self.wh
        y = torch.einsum('bvkl,bfjl->bfvjk', R, x)+t[:, None, :, None, :]
        z = y[..., 2]
        denom = z.clamp_min(cfg.min_depth)
        uv = y[..., :2]/denom[..., None]*focal[:, None, :, None, None]
        confidence = self.weights.sqrt()/cfg.pixel_sigma
        pixel = (uv+center[:, None, :, None, :]-self.pixels)*confidence[..., None]
        depth = (z-cfg.min_depth).clamp_max(0)*cfg.depth_penalty*self.observed
        residual = torch.cat((pixel, depth[..., None]), -1).reshape(B, F, 54)
        a, b = self.bones[:, 0], self.bones[:, 1]
        delta = x[:, :, a]-x[:, :, b]
        length2 = delta.square().sum(-1).clamp_min(1e-16)
        bone = (.5*length2.log()-g[:, None, self.camera_cols:])/cfg.bone_log_sigma
        bone = bone*self.bone_support
        residual = torch.cat((residual, bone), -1)
        if not jacobian:
            return residual
        jy = torch.zeros((B,F,3,6,3,3), dtype=x.dtype, device=x.device)
        scale = focal[:, None, :, None]/denom*confidence
        jy[..., 0, 0] = scale
        jy[..., 1, 1] = scale
        jy[..., :2, 2] = -uv/denom[..., None]*confidence[..., None]*(z>cfg.min_depth)[..., None]
        jy[..., 2, 2] = cfg.depth_penalty*(z<cfg.min_depth)*self.observed
        jpixels = jy @ R[:, None, :, None]
        jpixels = (jpixels[..., None, :]*self.eye6[None,None,None,:,None,:,None]).reshape(B,F,54,18)
        jg = torch.zeros((B,F,3,6,3,self.global_cols), dtype=x.dtype, device=x.device)
        for v, jr, col in ((1,jr1,0),(2,jr2,5)):
            dy = -R[:, None, v, None] @ skew(x) @ jr[:, None, None]
            jg[:, :, v, :, :, col:col+3] = jy[:, :, v] @ dy
        dt = torch.stack((-ce*sa,-se*ca,torch.zeros_like(ca),ce,ce*ca,-se*sa), -1).reshape(B,3,2)
        jg[:, :, 1, :, :, 3:5] = jy[:, :, 1] @ dt[:, None, None]
        jg[:, :, 2, :, :, 8:11] = jy[:, :, 2]
        for v in range(3):
            if self.focal_col is not None:
                jg[:, :, v, :, :2, self.focal_col+v] = uv[:, :, v]*confidence[:, :, v, :, None]
            if self.center_col is not None:
                for axis in (0,1):
                    jg[:, :, v, :, axis, self.center_col+2*v+axis] = confidence[:, :, v]*self.wh[:,None,v,axis,None]
        jg = jg.reshape(B,F,54,self.global_cols)
        jbp = torch.zeros((B,F,5,18), dtype=x.dtype, device=x.device)
        jbg = torch.zeros((B,F,5,self.global_cols), dtype=x.dtype, device=x.device)
        derivative = delta/length2[...,None]/cfg.bone_log_sigma*self.bone_support[...,None]
        for i, (p,q) in enumerate(((0,1),(0,2),(2,4),(1,3),(3,5))):
            jbp[:,:,i,3*p:3*p+3] = derivative[:,:,i]
            jbp[:,:,i,3*q:3*q+3] = -derivative[:,:,i]
            jbg[:,:,i,self.camera_cols+i] = -self.bone_support[:,:,i].to(x.dtype)/cfg.bone_log_sigma
        return residual, torch.cat((jg,jbg),2), torch.cat((jpixels,jbp),2)

    def numpy_params(self, g, x):
        g, x = g.detach().cpu().numpy(), x.detach().cpu().numpy()
        return [np.r_[gg[:self.camera_cols], xx[:b.frames].reshape(-1,3)[b.supported].ravel(), gg[self.camera_cols:]]
                for b,gg,xx in zip(self.bundles,g,x)]


@dataclass
class SolverOptions:
    device: str = 'cuda'
    dtype: str = 'float64'
    max_iterations: int = 300
    damping: float = 1e-3


@torch.no_grad()
def solve_bundles(bundles, options=None):
    options = options or SolverOptions()
    device = torch.device(options.device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = perf_counter()
    tb = TensorBundle(bundles, device, getattr(torch, options.dtype))
    g, x = tb.g.clone(), tb.x.clone()
    B = len(bundles)
    damping = torch.full((B,), options.damping, device=device, dtype=g.dtype)
    done = torch.zeros(B, device=device, dtype=torch.bool)
    success = done.clone()
    iterations = torch.zeros(B, device=device, dtype=torch.int64)
    cost = (torch.hypot(torch.ones_like(tb.evaluate(g,x)),tb.evaluate(g,x))-1).sum((1,2))
    initial_cost = cost.clone()
    eye_p = torch.eye(18, dtype=g.dtype, device=device)
    eye_g = torch.eye(tb.global_cols, dtype=g.dtype, device=device)
    for iteration in range(options.max_iterations):
        if bool(done.all()):
            break
        residual,jg,jp = tb.evaluate(g,x,True)
        # IRLS gives the exact soft-L1 gradient and a positive GN approximation.
        root_weight = (1+residual.square()).pow(-.25)
        r = residual*root_weight
        jg = jg*root_weight[...,None]
        jp = jp*root_weight[...,None]
        hpp = jp.transpose(-1,-2) @ jp
        hpg = jp.transpose(-1,-2) @ jg
        hgg = (jg.transpose(-1,-2) @ jg).sum(1)
        bp = (jp.transpose(-1,-2) @ r[...,None]).squeeze(-1)
        bg = (jg.transpose(-1,-2) @ r[...,None]).sum(1).squeeze(-1)
        dpdiag = hpp.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8)
        dgdiag = hgg.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8)
        projected_bg = torch.where(((g<=tb.lower+1e-9)&(bg>0))|((g>=tb.upper-1e-9)&(bg<0)),0,bg)
        optimality = torch.maximum((projected_bg/dgdiag.sqrt()).abs().amax(-1),
                                   (bp/dpdiag.sqrt()).abs().amax((1,2)))
        stationary = optimality < tb.config.solver_tolerance
        success |= stationary & ~done
        done |= stationary
        app = hpp+torch.diag_embed(dpdiag*damping[:,None,None])+eye_p*1e-12
        agg = hgg+torch.diag_embed(dgdiag*damping[:,None])+eye_g*1e-12
        rhs = torch.cat((hpg,bp[...,None]),-1)
        elim,info_p = torch.linalg.solve_ex(app,rhs)
        schur = agg-(hpg.transpose(-1,-2) @ elim[...,:-1]).sum(1)
        reduced_bg = bg-(hpg.transpose(-1,-2) @ elim[...,-1:]).sum(1).squeeze(-1)
        dg,info_g = torch.linalg.solve_ex(schur,-reduced_bg)
        dp = -elim[...,-1]-(elim[...,:-1] @ dg[:,None,:,None]).squeeze(-1)
        candidate_g = (g+dg).maximum(tb.lower).minimum(tb.upper)
        candidate_x = x+dp.reshape_as(x)
        candidate_r = tb.evaluate(candidate_g,candidate_x)
        candidate_cost = (torch.hypot(torch.ones_like(candidate_r),candidate_r)-1).sum((1,2))
        valid = (info_p==0).all(-1)&(info_g==0)&torch.isfinite(candidate_cost)
        accepted = (candidate_cost<cost)&valid&~done
        reduction = cost-candidate_cost
        dg_actual = candidate_g-g
        step = torch.cat((dg_actual,dp.flatten(1)),1).norm(dim=-1)
        size = torch.cat((g,x.flatten(1)),1).norm(dim=-1)
        converged = accepted & ((reduction<tb.config.solver_tolerance*cost.clamp_min(1)) |
                                (step<tb.config.solver_tolerance*(size+tb.config.solver_tolerance)))
        g = torch.where(accepted[:,None],candidate_g,g)
        x = torch.where(accepted[:,None,None,None],candidate_x,x)
        cost = torch.where(accepted,candidate_cost,cost)
        iterations = torch.where(~done,iteration+1,iterations)
        success |= converged
        done |= converged
        damping = torch.where(accepted,damping/3,damping*10).clamp(1e-12,1e15)
        done |= damping>=1e15
    params = tb.numpy_params(g,x)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    elapsed = perf_counter()-started
    success, iterations = success.cpu().tolist(),iterations.cpu().tolist()
    solutions = []
    for i,(b,p) in enumerate(zip(bundles,params)):
        r = b.evaluate(p)
        grad = b.evaluate(p,True).T @ (r/np.hypot(1,r))
        active = np.where(p-b.bounds[0]<1e-4,-1,np.where(b.bounds[1]-p<1e-4,1,0))
        solutions.append(SimpleNamespace(x=p,success=success[i],status=1 if success[i] else 0,
             message='Experimental batched damped GN/IRLS; not SciPy TRF',nfev=iterations[i]+1,
             njev=iterations[i],cost=float(np.sum(np.hypot(1,r)-1)),
             optimality=float(np.max(np.abs(grad))),active_mask=active,
             initial_cost=float(initial_cost[i].cpu()),batch_seconds=elapsed))
    return solutions,{'seconds':elapsed,'starts':B,'iterations':iterations,'success':success,
                      'device':str(device),'dtype':options.dtype}
