"""Optional H3/H4 controls, separate from base M0–M3."""
from collections import defaultdict, deque

import torch
from torch import nn


class HistoryReader(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("category",torch.as_tensor(data.cat,dtype=torch.long))
        self.cat = nn.Embedding(len(data.categories),cfg.dim)
        self.behavior = nn.Embedding(4,cfg.dim)
        self.query = nn.Linear(cfg.dim,3*cfg.dim)
        self.key = nn.ModuleList(nn.Linear(cfg.dim,cfg.dim) for _ in range(3))
        self.value = nn.Linear(cfg.dim,cfg.dim,bias=False)
        self.reset()

    def reset(self):
        self.personal = defaultdict(lambda: deque(maxlen=self.cfg.budget))
        self.cross = defaultdict(lambda: deque(maxlen=self.cfg.budget))
        self.stats = []

    def observe(self, edges):
        # Input sorted by time then raw IDs. Ties are never linked directionally.
        for u,i,b,t in edges.tolist():
            self.personal[u].append((i,b,t))
            self.cross[i].append((u,t))

    def select(self,u):
        limit = self.cfg.budget
        own = list(reversed(self.personal.get(u,())))
        if not self.cfg.cross:
            return own,0
        # Three edge path u -> i -> v -> j. Count both extra edges per path.
        selected = own[:max(1,limit//2)]
        paths = []
        for i,_,t in selected:
            for v,t2 in reversed(self.cross[i]):
                if v==u or t2>=t:
                    continue
                other = next((e for e in reversed(self.personal[v]) if e[2]<t2 and e[0]!=i),None)
                if other is not None and len(selected)+2*len(paths)+2<=limit:
                    paths.append(other)
                    break
        return own[:limit-2*len(paths)]+paths,len(paths)

    def forward(self,users,items):
        n,dim = users.shape
        index = torch.zeros((n,self.cfg.budget,2),dtype=torch.long)
        valid = torch.zeros((n,self.cfg.budget),dtype=torch.bool)
        paths = 0
        for u in self.personal:
            entries,count = self.select(u)
            paths += count
            valid[u,:len(entries)] = True
            index[u,:len(entries)] = torch.tensor([e[:2] for e in entries])
        if not self.training:
            self.stats.append(dict(paths=paths,edges=int(valid.sum())+paths))
        i,b = index.to(users.device).unbind(-1)
        valid = valid.to(users.device)
        channels = [items[i],self.cat(self.category[i]),self.behavior(b)]
        keys = torch.stack([f(x) for f,x in zip(self.key,channels)],2)
        query = self.query(users).view(n,1,3,dim)
        if self.cfg.reader=="early":
            scores = (query.sum(2)*keys.sum(2)).sum(-1)/(3*dim**.5)
        else:
            scores = (query*keys).sum((-2,-1))/(3*dim)**.5
        weights = scores.masked_fill(~valid,-torch.finfo(scores.dtype).max).softmax(1)*valid
        return users + self.value((weights[:,:,None]*channels[0]).sum(1))
