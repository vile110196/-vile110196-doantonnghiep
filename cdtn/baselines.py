"""Causal prefix baselines. MBGCN and TGN are simplified research controls."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .model import Time2Vec


class Baseline(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        self.event_stride = getattr(data,"horizon_seconds",9*86400)
        self.nu = len(data.users)
        self.n = self.nu + len(data.items)
        self.initial = nn.Parameter(torch.randn(self.n,cfg.dim)*0.1)
        self.register_buffer("q",torch.ones(4,cfg.dim))
        if cfg.model == "mbgcn":
            self.weight = nn.Parameter(torch.zeros(4))
            self.transforms = nn.ModuleList(nn.Linear(cfg.dim,cfg.dim,bias=False) for _ in range(4))
        if cfg.model == "tgn":
            self.behavior = nn.Embedding(4,cfg.dim)
            self.time = Time2Vec(cfg.dim)
            self.gru = nn.GRU(3*cfg.dim,cfg.dim,batch_first=True)

    def reset(self):
        self.memory = self.output = self.initial.view_as(self.initial)
        self.last = self.initial.new_full((self.n,),-1)
        self.history = []
        self.graph_dirty = False
        self.stats = []

    def propagate(self, edges, initial):
        keys = (edges[:,0]*self.n+edges[:,1]).unique(sorted=True)
        u,i = keys//self.n, keys%self.n
        src = torch.cat([u,i+self.nu])
        dst = src.roll(len(u))
        scale = torch.bincount(src,minlength=self.n).clamp_min(1).float().rsqrt()
        x = total = initial
        for _ in range(self.cfg.layers):
            msg = x[src]*(scale[src]*scale[dst])[:,None]
            x = torch.zeros_like(x).index_add_(0,dst,msg)
            total = total+x
        return total/(self.cfg.layers+1)

    def advance(self, edges, start, end):
        if self.cfg.model in ("mf","popularity") or not len(edges):
            return
        if self.cfg.model == "tgn":
            self.events(edges)
            return
        self.history.append(edges)
        self.graph_dirty = True

    def refresh_graph(self):
        if not self.graph_dirty:
            return
        # Static graph models only need propagation when vectors are read.
        # A replay with no queries can accumulate edges without recomputing every prefix.
        history = torch.cat(self.history)
        if self.cfg.model == "lightgcn":
            self.output = self.propagate(history,self.initial)
        else:
            self.output = sum(w*self.propagate(history[history[:,2]==r],f(self.initial))
                              for r,(w,f) in enumerate(zip(self.weight.softmax(0),self.transforms)))
        self.graph_dirty = False

    def events(self, edges):
        # Each node sees an ordered stream, with a single message per timestamp.
        # Messages use static counterpart embeddings so streams can run in parallel.
        u,i,b,t = edges.T
        dst = torch.cat([u,i+self.nu])
        src = dst.roll(len(u))
        stride = self.event_stride
        pairs, inv, counts = torch.unique(dst*stride+t.repeat(2),
                                           return_inverse=True,return_counts=True)
        nodes, ts = pairs//stride,pairs%stride
        active, group, sizes = nodes.unique_consecutive(return_inverse=True,return_counts=True)
        offsets = sizes.cumsum(0)-sizes
        pos = torch.arange(len(nodes),device=nodes.device)-offsets[group]
        prev = torch.where(pos==0,self.last[nodes],ts.roll(1).float())
        phi = self.time((torch.where(prev<0,0,ts-prev)/3600).log1p())
        if self.cfg.no_time:
            phi = phi*0
        beh = self.behavior(b.repeat(2))
        msg = torch.cat([self.initial[src],beh*0 if self.cfg.shared else beh],1)
        avg = msg.new_zeros(len(nodes),msg.size(1)).index_add_(0,inv,msg)/counts[:,None]
        features = torch.cat([avg,phi],1)
        # Group similar lengths to bound padding for popular items.
        bins = sizes.float().log2().floor()
        results, ids = [], []
        for bucket in bins.unique():
            sel = bins==bucket
            idx = active[sel]
            length = sizes[sel]
            take = offsets[sel,None]+torch.arange(length.max(),device=nodes.device)
            seq = features[take.clamp_max(len(nodes)-1)]
            packed = pack_padded_sequence(seq,length.cpu(),batch_first=True,enforce_sorted=False)
            _, state = self.gru(packed,self.memory[idx][None])
            results.append(state[0])
            ids.append(idx)
        self.last[active] = ts[offsets+sizes-1].float()
        self.memory = self.memory.index_copy(0,torch.cat(ids),torch.cat(results))
        self.output = self.memory

    def vectors(self):
        self.refresh_graph()
        return self.output[:self.nu], self.output[self.nu:]
