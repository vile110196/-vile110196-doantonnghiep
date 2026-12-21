"""Sparse prefix features and ranking losses for the second experiment."""
import torch
from torch import nn
from torch.nn import functional as F

from .model import TAMB


class PairHistory(nn.Module):
    """Index pairs by u * catalog + i. Unknown pairs receive zero residual."""
    def __init__(self, users, items):
        super().__init__()
        self.users, self.items = users, items
        # Priors fixed before evaluation. Order: pv, fav, cart, buy, then recencies.
        self.weights = nn.Parameter(torch.tensor([.22,.65,1.2,.05,.5,.6,1.0,.05]))

    def reset(self):
        self.keys = self.weights.new_empty(0,dtype=torch.long)
        self.freq = self.weights.new_empty(0,4)
        self.last = self.weights.new_empty(0,4)
        self.offset = self.keys.new_zeros(self.users+1)
        self.end = 0

    def advance(self,edges,start,end):
        if start!=self.end or end<=start:
            raise ValueError("Non-contiguous pair history")
        if len(edges):
            u,i,b,t = edges.T
            if (t<start).any() or (t>=end).any():
                raise ValueError("Pair history outside snapshot")
            keys,inv = torch.unique(torch.cat([self.keys,u*self.items+i]),return_inverse=True)
            old,idx = inv.split([len(self.keys),len(u)])
            freq = self.weights.new_zeros(len(keys),4)
            last = self.weights.new_full((len(keys),4),-1)
            freq[old],last[old] = self.freq,self.last
            flat = idx*4+b
            freq.view(-1).index_add_(0,flat,torch.ones_like(t,dtype=freq.dtype))
            last.view(-1).scatter_reduce_(0,flat,t.float(),reduce="amax")
            self.keys,self.freq,self.last = keys,freq,last
            self.offset[1:] = torch.bincount(keys//self.items,minlength=self.users).cumsum(0)
        self.end = end

    def scores(self):
        recency = torch.exp((self.last-self.end)/86400)*(self.last>=0)
        return torch.cat([self.freq.log1p(),recency],1) @ self.weights

    def lookup(self,u,i,scores):
        key = u*self.items+i
        if not len(self.keys):
            return scores.sum().expand_as(key)
        idx = torch.searchsorted(self.keys,key).clamp_max(len(self.keys)-1)
        return scores[idx]*(self.keys[idx]==key)

    def add(self,matrix,users,scores,scale):
        # Only gather the rows in this ranking batch, not a user x item feature cube.
        lo,hi = self.offset[users],self.offset[users+1]
        sizes = hi-lo
        row = torch.arange(len(users),device=users.device).repeat_interleave(sizes)
        idx = torch.arange(len(row),device=row.device)+(lo-sizes.cumsum(0)+sizes)[row]
        matrix[row,self.keys[idx]%self.items] += scores[idx]*scale[row]


def hard_negatives(rows,neg,history,generator):
    """Replace up to half the uniform negatives by previously observed pairs."""
    if not len(history.keys) or not len(rows):
        return neg,0
    u = rows[:,0]
    keys = history.keys.cpu()
    offset = history.offset.cpu()
    lo,hi = offset[u],offset[u+1]
    idx = lo+(torch.rand(len(rows),generator=generator)*(hi-lo)).long()
    proposed = keys[idx.clamp_max(len(keys)-1)]
    positives = (u*history.items+rows[:,1]).unique(sorted=True)
    pos = torch.searchsorted(positives,proposed).clamp_max(len(positives)-1)
    take = (hi>lo)&(positives[pos]!=proposed)&(torch.rand(len(rows),generator=generator)<.5)
    return torch.where(take,proposed%history.items,neg),int(take.sum())


def balanced_loss(loss,b,weights):
    present = torch.bincount(b,minlength=4)
    mass = weights*(present>0)
    return ((loss*weights[b])/present[b]).sum()/mass.sum().clamp_min(1e-8)


class IntentOnly(nn.Module):
    def __init__(self,data,cfg):
        super().__init__()
        self.cfg = cfg
        self.pairs = PairHistory(len(data.users),len(data.items))
        self.register_buffer("initial",torch.zeros(1))

    def reset(self):
        self.stats = []
        self.pairs.reset()

    def advance(self,edges,start,end):
        self.pairs.advance(edges,start,end)

    def top_lists(self,counts,requests,k):
        # Unseen items use the same fallback order for all users. If h items
        # are seen, the best k unseen must lie in the first h+k fallback items.
        fallback = counts.log1p()*1e-6
        order = fallback.argsort(descending=True,stable=True)
        popular = counts.argsort(descending=True,stable=True)[:k].tolist()
        values = self.pairs.scores()
        if not torch.isfinite(values).all():
            raise FloatingPointError("Invalid intent score")
        result = []
        for _,uid in requests:
            if uid<0:
                result.append(popular)
                continue
            lo,hi = self.pairs.offset[uid:uid+2].tolist()
            items = self.pairs.keys[lo:hi]%len(counts)
            ids = torch.cat([items,order[:k+hi-lo]]).unique(sorted=True)
            scores = fallback[ids]
            scores[torch.searchsorted(ids,items)] += values[lo:hi]
            result.append(ids[scores.argsort(descending=True,stable=True)[:k]].tolist())
        return result

    def ranking(self,counts):
        pair_scores = self.pairs.scores()
        # Break unseen-item ties by prefix popularity, then ascending item ID.
        fallback = counts.log1p()*1e-6
        def score(ids):
            matrix = fallback.expand(len(ids),-1).clone()
            self.pairs.add(matrix,ids,pair_scores,counts.new_ones(len(ids)))
            return matrix
        return score


class Improved(TAMB):
    def __init__(self,data,cfg):
        super().__init__(data,cfg)
        self.location = "both" if cfg.model in ("M7","M8") else cfg.location
        self.hybrid = cfg.model=="M8"
        if cfg.model in ("M6","M7","M8"):
            self.pairs = PairHistory(len(data.users),len(data.items))
        if self.hybrid:
            self.blend = nn.Linear(cfg.dim+4,1)
            nn.init.zeros_(self.blend.weight)
            nn.init.zeros_(self.blend.bias)

    def reset(self):
        super().reset()
        if hasattr(self,"pairs"):
            self.pairs.reset()

    def advance(self,edges,start,end):
        super().advance(edges,start,end)
        if hasattr(self,"pairs"):
            self.pairs.advance(edges,start,end)

    def gate_weights(self,user):
        return self.blend(torch.cat([user,self.count.log1p()],1)).sigmoid().flatten()

    def ranking(self,counts):
        users,items = self.vectors()
        q = users*self.q[3]
        if not self.hybrid:
            return lambda ids:q[ids] @ items.T
        pair_scores = self.pairs.scores()
        alpha = self.gate_weights(users)
        def score(ids):
            matrix = (q[ids] @ items.T)*alpha[ids,None]
            self.pairs.add(matrix,ids,pair_scores,1-alpha[ids])
            return matrix
        return score


def snapshot_epoch(model,data,opt,rng,sample):
    """One Adam step per nonempty target window. Cut gradients at state boundaries."""
    cfg = model.cfg
    model.train()
    model.reset()
    plain = cfg.model=="M4"
    hybrid = cfg.model=="M8"
    total = steps = hard = pairs = 0
    weights = model.initial.new_tensor(cfg.weights)
    seen = torch.zeros(len(model.initial),dtype=torch.bool,device=cfg.device)
    train_days = getattr(data,"train_days",6)
    for k in range(train_days*data.per_day):
        opt.zero_grad(set_to_none=True)
        if k:
            old = data.edges(k-1).to(cfg.device)
            model.advance(old,(k-1)*data.width,k*data.width)
            if not plain:
                seen[old[:,0]] = True
                seen[old[:,1]+model.nu] = True
        rows = data.edges(k)
        if not len(rows):
            continue
        rows,neg = sample(rows,len(data.items),rng,cfg.negatives)
        if hasattr(model,"pairs"):
            neg,n = hard_negatives(rows,neg,model.pairs,rng)
            hard += n
        pairs += len(rows)
        if plain:
            buy = rows[:,2]==3
            rows,neg = rows[buy],neg[buy]
        if not len(rows) or (plain and not k):
            continue
        if not plain:
            users,items = model.vectors()
        if plain or hybrid:
            scores = model.pairs.scores()
        if hybrid:
            alpha = model.gate_weights(users)
        margins = []
        for batch,ns in zip(rows.split(cfg.batch),neg.split(cfg.batch)):
            u,i,b,_ = batch.to(cfg.device).T
            j = ns.to(cfg.device)
            if not plain:
                margin = (users[u]*model.q[b]*(items[i]-items[j])).sum(1)
            if plain or hybrid:
                intent = model.pairs.lookup(u,i,scores)-model.pairs.lookup(u,j,scores)
                margin = intent if plain else torch.where(
                    b==3,alpha[u]*margin+(1-alpha[u])*intent,margin)
            margins.append(margin)
        loss = F.softplus(-torch.cat(margins))
        b = rows[:,2].to(cfg.device)
        if plain:
            objective = loss.mean()
        elif cfg.model in ("M5","M6","M7","M8"):
            objective = balanced_loss(loss,b,weights)
        else:
            objective = (loss*weights[b]).mean()
        if not torch.isfinite(objective):
            raise FloatingPointError("BPR")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        opt.step()
        total += objective.item()
        steps += 1
        if not plain:
            mask = seen[:,None].clone()
            model.memory = torch.where(mask,model.memory.detach(),model.initial)
            model.output = torch.where(mask,model.output.detach(),model.initial)
    if not steps:
        raise ValueError("No trainable windows")
    model.optim_stats = dict(steps=steps,hard_draws=hard,sampled_pairs=pairs)
    return total/steps
