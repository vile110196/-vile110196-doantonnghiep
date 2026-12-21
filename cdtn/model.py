"""Temporal multi-behavior graph encoder. All state is reset on replay."""
import torch
from torch import nn
from torch.nn import functional as F
from .reader import HistoryReader


class Time2Vec(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(1, dim)

    def forward(self, d):
        out = self.proj(d[:, None])
        return torch.cat([out[:, :1], out[:, 1:].sin()], 1)


def grouped_softmax(score, dst, n):
    index = dst[:, None].expand_as(score)
    peak = score.new_full((n, score.size(1)), -torch.inf)
    peak.scatter_reduce_(0, index, score.detach(), reduce="amax")
    exp = (score - peak[dst]).exp()
    return exp / torch.zeros_like(peak).index_add_(0, dst, exp)[dst]


class TemporalLayer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.att = nn.ModuleList(nn.Linear(3*dim, dim) for _ in range(4))
        self.key = nn.Parameter(torch.randn(4, dim) / dim**0.5)
        self.value = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(4))
        self.fuse = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x, src, dst, b, phi, penalty, mode, fusion, shared):
        n, dim = x.shape
        messages, masks = [], []
        for r in range(4):
            sel = b == r
            s, d = src[sel], dst[sel]
            channel = 0 if shared else r
            features = torch.cat([x[d], x[s], phi[sel]], dim=1)
            act = F.leaky_relu(self.att[channel](features), 0.2)
            score = (act * self.key[channel]).view(-1,self.heads,dim//self.heads).sum(2)
            if mode in ("attention", "both"):
                score = score - penalty[sel,None]
            weights = grouped_softmax(score, d, n)
            if mode in ("message", "both"):
                weights = weights * (-penalty[sel,None]).exp()
            val = self.value[channel](x[s]).view(-1,self.heads,dim//self.heads)
            msg = (val * weights[:,:,None]).reshape(-1,dim)
            messages.append(x.new_zeros(n,dim).index_add_(0,d,msg))
            masks.append(torch.bincount(d,minlength=n)>0)
        stack = torch.stack(messages,1)
        mask = torch.stack(masks,1)
        logits = self.fuse(stack).squeeze(-1)
        if fusion != "attention":
            w = [1,2,3,4] if fusion == "fixed" else [1]*4
            logits = x.new_tensor(w).log().expand_as(logits)
        beta = logits.masked_fill(~mask, -torch.finfo(x.dtype).max).softmax(1) * mask
        return (stack * beta[:,:,None]).sum(1), beta


class TAMB(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        self.event_stride = getattr(data,"horizon_seconds",9*86400)
        self.nu = len(data.users)
        dim = cfg.dim
        self.initial = nn.Parameter(torch.randn(self.nu+len(data.items),dim)*0.1)
        self.time = Time2Vec(dim)
        self.behavior = nn.Embedding(4, dim)
        self.base = nn.Parameter(torch.zeros(4))
        self.personal = nn.Embedding(self.nu,4)
        nn.init.zeros_(self.personal.weight)
        self.context = nn.Sequential(nn.Linear(2*dim+6,dim),nn.Tanh(),nn.Linear(dim,1))
        self.layers = nn.ModuleList(TemporalLayer(dim,cfg.heads) for _ in range(cfg.layers))
        self.gru = nn.GRUCell(dim,dim)
        self.gate = nn.Linear(2*dim,dim)
        self.transition = nn.GRUCell(dim*2,dim)
        self.mix = nn.Linear(2*dim,dim)
        self.project = nn.Linear(dim,dim,bias=False)
        self.q = nn.Parameter(torch.ones(4,dim))
        self.adaptive = cfg.model in ("M1","M3")
        self.sequence = cfg.model in ("M2","M3")
        self.reader = HistoryReader(data,cfg) if cfg.reader!="off" else None

    def reset(self):
        self.memory = self.output = self.initial.view_as(self.initial)
        self.count = self.initial.new_zeros(self.nu,4)
        self.last = self.initial.new_full((self.nu,),-1)
        self.history = self.initial.new_empty((0,4),dtype=torch.long)
        self.stats = []
        if self.reader is not None:
            self.reader.reset()

    def rate(self,u,b,start):
        mode = self.cfg.decay
        if mode == "auto":
            mode = "context" if self.adaptive else "behavior"
        if mode == "none":
            return self.base[b]*0
        if mode == "behavior":
            return F.softplus(self.base[b])
        if mode == "personal":
            return F.softplus(self.base[b] + self.personal(u).gather(1,b[:,None]).flatten())
        counts = self.count[u]
        total = counts.sum(1,keepdim=True)
        last = self.last[u]
        gap = torch.where(last>=0,start-last,0)
        ctx = torch.cat([counts/total.clamp_min(1), total.log1p(),
                         (gap[:,None]/3600).log1p()],1)
        state = self.memory[u]
        if self.cfg.no_state:
            state = torch.zeros_like(state)
        if self.cfg.no_context:
            ctx = torch.zeros_like(ctx)
        return F.softplus(self.context(torch.cat([state,ctx,self.behavior(b)],1)).flatten())

    def encode_sequence(self, edges, user, active):
        # Average behavior embeddings within a timestamp, never infer order inside a tie.
        length = self.cfg.length
        # Only users with new events need to be encoded this snapshot.
        index = torch.full((self.nu,),-1,device=active.device,dtype=torch.long)
        index[active] = torch.arange(len(active),device=active.device)
        affected = index[self.history[:,0]]>=0
        events = torch.cat([self.history[affected],edges])
        stride = self.event_stride
        keys, inv = torch.unique(index[events[:,0]]*stride+events[:,3],sorted=True,return_inverse=True)
        pair = torch.stack((keys//stride,keys%stride),dim=1)
        n = len(active)
        sizes = torch.bincount(pair[:,0],minlength=n)
        pos = length - (sizes.cumsum(0)[pair[:,0]] - torch.arange(len(pair),device=pair.device))
        self.history = torch.cat([self.history[~affected],events[pos[inv]>=0]])
        keep = pos>=0
        idx = pair[keep,0]*length + pos[keep]
        grouped = F.one_hot(events[:,2],4).float()
        hist = user.new_zeros(len(pair),4).index_add_(0,inv,grouped)
        features = user.new_zeros(n*length,4).index_copy_(0,idx,hist[keep]).view(n,length,4)
        times = user.new_zeros(n*length).index_copy_(0,idx,pair[keep,1].float()).view(n,length)
        state = torch.zeros_like(user)
        prev = user.new_full((n,),-1)
        for j in range(length):
            freq = features[:,j]
            valid = freq.sum(1)>0
            emb = F.normalize(freq,p=1,dim=1) @ self.behavior.weight
            dt = torch.where(prev>=0,times[:,j]-prev,0)
            phi = self.time((dt/3600).log1p())
            inp = torch.cat([emb,phi if not self.cfg.no_time else phi*0],1)
            state = torch.where(valid[:,None],self.transition(inp,state),state)
            prev = torch.where(valid,times[:,j],prev)
        gamma = self.mix(torch.cat([user,state],1)).sigmoid()
        return user + gamma*self.project(state)

    def advance(self, edges, start, end):
        if not len(edges):
            return
        u,i,b,t = edges.T
        if (t<start).any() or (t>=end).any():
            raise ValueError("Snapshot leakage")
        i = i + self.nu
        if self.reader is not None:
            self.reader.observe(edges)
        delay = ((end-t).float()/3600).log1p()
        phi = self.time(delay)
        if self.cfg.no_time:
            phi = phi*0
        rate = self.rate(u,b,start)
        nodes,inv = torch.unique(torch.cat([u,i]),return_inverse=True)
        dst = inv.roll(len(u))
        old = self.memory[nodes]
        x = old
        for layer in self.layers:
            x,beta = layer(x,inv,dst,b.repeat(2),phi.repeat(2,1),(rate*delay).repeat(2),
                           getattr(self,"location",self.cfg.location),self.cfg.fusion,self.cfg.shared)
        long = x if self.cfg.no_gru else self.gru(x,old)
        self.memory = self.memory.index_copy(0,nodes,long)
        z = self.gate(torch.cat([long,x],1)).sigmoid()
        out = long if self.cfg.no_gate else z*long+(1-z)*x
        updated = self.output.index_copy(0,nodes,out)
        if self.sequence:
            active = u.unique()
            seq = self.encode_sequence(edges,updated[active],active)
            updated = updated.index_copy(0,active,seq)
        self.output = updated
        self.count.index_add_(0,u,F.one_hot(b,4).float())
        self.last.scatter_reduce_(0,u,t.float(),reduce="amax")
        if not self.training:
            self.stats.append(dict(end=end,edges=len(edges),beta=beta.mean(0).tolist(),
                                   gate=z.mean().item(),decay=rate.mean().item()))

    def vectors(self):
        user, items = self.output[:self.nu], self.output[self.nu:]
        return (self.reader(user, items) if self.reader is not None else user), items
