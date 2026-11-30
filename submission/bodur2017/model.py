"""Facility opening by Benders cuts, followed by complete scenario recourse.

The binary master contains facility decisions and scenario recourse estimates.
Transport-LP duals supply supporting cuts. For a large scenario set, weighted
strata provide a reduced planning sample; EVERY original scenario receives an
explicit feasible shipment plan and contributes to the reported objective.
Requires NumPy/SciPy, both present in the FrontierOR execution images.
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, eye, kron


SEARCH_METHODS = ('baseline', 'open-close-swap', 'scenario-cluster', 'reuse', 'adaptive', 'combined', 'combined-local', 'annealing-flow', 'tabu-flow', 'ils-flow', 'multistart-flow', 'annealing-wide', 'full-flow', 'benders-scip', 'benders-scip-shared', 'benders-scip-greedy')


def progress(message):
    import os, sys
    if os.environ.get('FRONTIER_PROGRESS') == '1':
        print(f'[facility] {message}',file=sys.stderr,flush=True)


class FacilityProblem:
    def __init__(self, data):
        self.sampling = 'strata'
        self.keep_cuts = False
        self.saved_cuts = {}
        self.f = int(data['num_facilities'])
        self.c = int(data['num_customers'])
        self.s = int(data['num_scenarios'])
        facilities = sorted(data['facilities'], key=lambda x: x['id'])
        scenarios = sorted(data['scenarios'], key=lambda x: x['id'])
        if self.f < 1 or self.c < 1 or self.s < 1:
            raise ValueError('Facility, customer and scenario counts must be positive')
        if [x['id'] for x in facilities] != list(range(self.f)) or [x['id'] for x in scenarios] != list(range(self.s)):
            raise ValueError('Expected consecutive zero-based facility and scenario IDs')
        self.capacity = np.asarray([x['capacity'] for x in facilities], dtype=float)
        self.fixed = np.asarray([x['opening_cost'] for x in facilities], dtype=float)
        self.cost = np.asarray(data['transportation_costs'], dtype=float)
        self.demand = np.asarray([x['demands'] for x in scenarios], dtype=float)
        self.probability = np.asarray([x['probability'] for x in scenarios], dtype=float)
        if self.cost.shape != (self.f, self.c) or self.demand.shape != (self.s, self.c):
            raise ValueError('Invalid transport/scenario dimensions')
        for array in (self.capacity, self.fixed, self.cost, self.demand, self.probability):
            if not np.isfinite(array).all():
                raise ValueError('Nonfinite facility-location data')
        if any(np.any(a < 0) for a in (self.capacity, self.cost, self.demand, self.probability)):
            raise ValueError('Negative capacity, demand, probability or transport cost')
        self.required = float(self.demand.sum(axis=1).max())
        if self.capacity.sum() < self.required - 1e-8:
            raise ValueError('Total capacity is insufficient for at least one scenario')
        self.supply_rows = kron(eye(self.f, format='csc'), np.ones((1, self.c)), format='csc')
        self.customer_rows = kron(np.ones((1, self.f)), eye(self.c, format='csc'), format='csc')
        # Cheapest arcs are shared by all scenarios, avoiding repeated sorting.
        self.arc_order = np.argsort(self.cost.ravel(), kind='stable').tolist()

    def greedy(self, opened, scenario):
        supply = self.capacity * opened
        unmet = self.demand[scenario].copy()
        y = np.zeros((self.f, self.c))
        for arc in self.arc_order:
            i, j = divmod(arc, self.c)
            quantity = min(supply[i], unmet[j])
            if quantity > 0:
                y[i, j] = quantity
                supply[i] -= quantity
                unmet[j] -= quantity
        if np.any(unmet > 1e-7):
            raise RuntimeError('Opening pattern does not admit feasible recourse')
        return y

    def transport(self, opened, scenario, seconds):
        result = linprog(self.cost.ravel(), A_ub=self.supply_rows,
                         b_ub=self.capacity * opened, A_eq=self.customer_rows,
                         b_eq=self.demand[scenario], bounds=(0, None), method='highs',
                         options={'time_limit': max(0.001, seconds)})
        if not result.success:
            return None
        allocation = result.x.reshape(self.f, self.c)
        if not self.valid_shipments(opened, scenario, allocation):
            return None
        # Q(x) >= beta*d + alpha*capacity*x, alpha <= 0.
        intercept = float(result.eqlin.marginals @ self.demand[scenario])
        coefficient = result.ineqlin.marginals * self.capacity
        if self.keep_cuts:
            cuts=self.saved_cuts.setdefault(int(scenario),[])
            cuts.append((intercept,coefficient.copy()))
            if len(cuts)>24:
                del cuts[0]
        return allocation, intercept, coefficient

    def valid_shipments(self, opened, k, allocation):
        return bool(np.isfinite(allocation).all() and np.all(allocation >= -1e-8)
                    and np.all(allocation.sum(axis=0) >= self.demand[k] - 1e-7)
                    and np.all(allocation.sum(axis=1) <= self.capacity * opened + 1e-7))

    def cluster_representatives(self, limit, seed):
        """Probability-weighted demand-pattern clustering with real medoids."""
        rng=np.random.default_rng(seed)
        mass=self.probability
        probabilities=mass/mass.sum() if mass.sum()>0 else np.full(self.s,1/self.s)
        # Demand at distinct customers remains a distinct coordinate.
        features=self.demand
        norms=np.sum(features*features,axis=1)
        centers=[int(rng.choice(self.s,p=probabilities))]
        closest=np.full(self.s,np.inf)
        for _ in range(1,limit):
            delta=np.sum((features-features[centers[-1]])**2,axis=1)
            closest=np.minimum(closest,delta)
            weights=closest*probabilities
            if weights.sum()<=1e-12:
                break
            centers.append(int(rng.choice(self.s,p=weights/weights.sum())))
        means=features[centers].copy()
        for _ in range(12):
            distances=np.maximum(0,norms[:,None]+np.sum(means*means,axis=1)[None,:]-2*features@means.T)
            labels=distances.argmin(axis=1)
            updated=means.copy()
            for group in range(len(means)):
                members=np.flatnonzero(labels==group)
                if len(members):
                    weights=mass[members]
                    updated[group]=np.average(features[members],axis=0,weights=weights) if weights.sum()>0 else features[members].mean(axis=0)
            if np.allclose(means,updated):
                break
            means=updated
        distances=np.maximum(0,norms[:,None]+np.sum(means*means,axis=1)[None,:]-2*features@means.T)
        labels=distances.argmin(axis=1)
        selected,weights=[],[]
        for group in range(len(means)):
            members=np.flatnonzero(labels==group)
            if len(members):
                selected.append(int(members[np.argmin(distances[members,group])]))
                weights.append(float(mass[members].sum()))
        return np.asarray(selected),np.asarray(weights)

    def representatives(self, seed, sample_limit=None):
        """Weighted strata preserve probability mass, including zero-probability inputs."""
        limit = min(self.s, max(6, min(16, 24000 // (self.f * self.c))))
        if sample_limit is not None:
            limit = min(self.s, sample_limit)
        if self.s <= limit:
            return np.arange(self.s), self.probability.copy()
        if self.sampling == 'cluster':
            return self.cluster_representatives(limit,seed)
        rng = np.random.default_rng(seed)
        order = np.argsort(self.demand.sum(axis=1), kind='stable')
        groups = np.array_split(order, limit)
        selected, weights = [], []
        for group in groups:
            probability = self.probability[group]
            total = float(probability.sum())
            # Choose a real scenario close to its stratum's weighted mean.
            center = np.average(self.demand[group], axis=0, weights=probability) if total > 0 else self.demand[group].mean(axis=0)
            deviation = np.sum((self.demand[group] - center) ** 2, axis=1)
            best = np.flatnonzero(deviation <= deviation.min() + 1e-10)
            selected.append(int(group[int(rng.choice(best))]))
            weights.append(total)
        return np.asarray(selected), np.asarray(weights)

    def plan_openings(self, deadline, seed, sample_limit=None, initial=None):
        sample, weights = self.representatives(seed, sample_limit)
        m = len(sample)
        current = np.ones(self.f, dtype=int) if initial is None else np.asarray(initial,dtype=int).copy()
        best, best_value = current.copy(), math.inf
        cuts = [(t,intercept,coefficient) for t,k in enumerate(sample) for intercept,coefficient in self.saved_cuts.get(int(k),[])] if self.keep_cuts else []
        progress(f'planning scenarios={m}, warm_start={initial is not None}, reused_cuts={len(cuts)}')
        seen = set()
        lower_bound = -math.inf
        for iteration in range(250):
            if time.monotonic() >= deadline:
                break
            signature = tuple(current.tolist())
            if signature in seen:
                break
            seen.add(signature)
            exact = True
            value = float(self.fixed @ current)
            for t, k in enumerate(sample):
                remaining = deadline - time.monotonic()
                if remaining < 0.02:
                    exact = False
                    break
                result = self.transport(current, int(k), min(remaining, 1.0))
                if result is None:
                    exact = False
                    break
                y, intercept, coefficient = result
                value += float(weights[t] * np.sum(self.cost * y))
                cuts.append((t, intercept, coefficient))
            if exact and value < best_value:
                best, best_value = current.copy(), value
            if exact and best_value - lower_bound <= 1e-6 * max(1, abs(best_value)):
                break
            remaining = deadline - time.monotonic()
            if remaining < 0.03 or not exact:
                break
            rr, cc, vv = [], [], []
            lower, upper = [self.required], [math.inf]
            for i, cap in enumerate(self.capacity):
                rr.append(0); cc.append(i); vv.append(cap)
            for t, intercept, coefficient in cuts:
                row = len(lower)
                lower.append(-math.inf); upper.append(-intercept)
                for i in np.flatnonzero(coefficient):
                    rr.append(row); cc.append(int(i)); vv.append(float(coefficient[i]))
                rr.append(row); cc.append(self.f+t); vv.append(-1)
            columns = self.f + m
            matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), columns)).tocsc()
            objective = np.r_[self.fixed, weights]
            answer = milp(objective, integrality=np.r_[np.ones(self.f), np.zeros(m)],
                          bounds=Bounds(0, np.r_[np.ones(self.f), np.full(m, np.inf)]),
                          constraints=LinearConstraint(matrix, lower, upper),
                          options={'time_limit': min(remaining * 0.95, 2.0), 'mip_rel_gap': 0.001})
            bound = getattr(answer, 'mip_dual_bound', None)
            if bound is not None:
                lower_bound = max(lower_bound, float(bound))
            if answer.x is None:
                break
            current = np.rint(answer.x[:self.f]).astype(int)
            if np.any((current != 0) & (current != 1)) or self.capacity @ current < self.required - 1e-7:
                break
        return best

    def improve_openings(self, incumbent, deadline, seed):
        """Screen open/close/swap moves; accept only full-distribution gains."""
        import os
        import sys
        verbose = os.environ.get('FRONTIER_PROGRESS') == '1'
        def log(message):
            if verbose:
                print(f'[facility-local] {message}', file=sys.stderr, flush=True)
        best = incumbent
        sample, weights = self.representatives(seed, sample_limit=8)
        expected_demand = self.probability @ self.demand
        seen = set()
        screened = evaluated = accepted = 0
        log(f'start objective={best["objective_value"]:.6f}, open={len(best["open_facilities"])}')
        for iteration in range(3):
            if deadline-time.monotonic() < 2:
                break
            opened = np.asarray([best['x'][str(i)] for i in range(self.f)], dtype=int)
            on, off = np.flatnonzero(opened), np.flatnonzero(1-opened)
            moves = {'open': [], 'close': [], 'swap': []}
            for close, add in ([(None, int(j)) for j in off]
                               + [(int(i), None) for i in on]
                               + [(int(i), int(j)) for i in on for j in off]):
                candidate = opened.copy()
                if close is not None: candidate[close] = 0
                if add is not None: candidate[add] = 1
                signature = tuple(candidate.tolist())
                if signature in seen or not candidate.any() or self.capacity @ candidate < self.required-1e-7:
                    continue
                # Fast lower bound ignoring capacities, used only for ranking.
                estimate = float(self.fixed @ candidate + expected_demand @ self.cost[candidate.astype(bool)].min(axis=0))
                kind = 'open' if close is None else 'close' if add is None else 'swap'
                moves[kind].append((estimate, signature, close, add))
            shortlist = []
            for group in moves.values():
                shortlist.extend(sorted(group)[:12])
            shortlist.sort()
            candidates = []
            # Keep most remaining time for explicit recourse in all scenarios.
            screen_end = time.monotonic() + min(6., max(0,deadline-time.monotonic())*.25)
            for _, signature, close, add in shortlist:
                if time.monotonic() >= screen_end:
                    break
                candidate=np.asarray(signature,dtype=int)
                value=float(self.fixed @ candidate)
                complete=True
                for k,weight in zip(sample,weights):
                    remaining=screen_end-time.monotonic()
                    if remaining <= .01:
                        complete=False; break
                    result=self.transport(candidate,int(k),min(.4,remaining))
                    if result is None:
                        complete=False; break
                    value+=float(weight*np.sum(self.cost*result[0]))
                if complete:
                    screened+=1
                    candidates.append((value,signature,close,add))
            log(f'round={iteration+1}, moves={sum(map(len,moves.values()))}, screened={len(candidates)}')
            improved=False
            for sampled, signature, close, add in sorted(candidates)[:3]:
                if deadline-time.monotonic() < 2:
                    break
                seen.add(signature)
                candidate=np.asarray(signature,dtype=int)
                shipments=[]
                for k in range(self.s):
                    if deadline-time.monotonic() < 1:
                        break
                    shipments.append(self.greedy(candidate,k))
                if len(shipments)!=self.s:
                    break
                optimal=0
                for k in np.argsort(-self.probability,kind='stable'):
                    remaining=deadline-time.monotonic()
                    if remaining < 1:
                        break
                    result=self.transport(candidate,int(k),min(.5,remaining*.5))
                    if result is not None:
                        allocation=np.maximum(result[0],0)
                        if self.valid_shipments(candidate,k,allocation) and np.sum(self.cost*allocation)<=np.sum(self.cost*shipments[k])+1e-7:
                            shipments[k]=allocation
                            optimal+=1
                proposed=self.serialize(candidate,shipments)
                evaluated+=1
                log(f'close={close}, open={add}, sample={sampled:.4f}, full={proposed["objective_value"]:.6f}, LP scenarios={optimal}/{self.s}')
                if proposed['objective_value'] < best['objective_value']-1e-7:
                    best=proposed
                    accepted+=1
                    improved=True
                    log(f'NEW BEST objective={best["objective_value"]:.6f}')
                    break
            if not improved:
                break
        log(f'finished screened={screened}, evaluated={evaluated}, accepted={accepted}, best={best["objective_value"]:.6f}')
        return best

    def metaheuristic(self, deadline, seed, strategy):
        """Search binary openings using quantized network-flow recourse.

        Quantization is only a scoring surrogate. Returned shipments use the
        original floating-point demands/capacities and are independently checked.
        """
        from ortools.graph.python import min_cost_flow
        rng=np.random.default_rng(seed)
        began=time.monotonic()
        budget=max(.01,deadline-began)
        quantity_scale=1000
        cost_scale=1000
        capacities=np.floor(self.capacity*quantity_scale).astype(np.int64)
        unit_cost=np.rint(self.cost.ravel()*cost_scale).astype(np.int64)
        sources=np.repeat(np.arange(1,self.f+1,dtype=np.int32),self.c)
        targets=np.tile(np.arange(self.f+1,self.f+self.c+1,dtype=np.int32),self.f)
        facility_arcs=np.arange(self.f,dtype=np.int32)
        all_open=np.ones(self.f,dtype=np.int64)
        counts={'evaluations':0,'iterations':0,'full_evaluations':0}

        def graph(demand):
            rounded=np.rint(demand*quantity_scale).astype(np.int64)
            g=min_cost_flow.SimpleMinCostFlow()
            g.add_arcs_with_capacity_and_unit_cost(np.zeros(self.f,dtype=np.int32),np.arange(1,self.f+1,dtype=np.int32),capacities,np.zeros(self.f,dtype=np.int64))
            g.add_arcs_with_capacity_and_unit_cost(sources,targets,np.full(self.f*self.c,int(rounded.sum()),dtype=np.int64),unit_cost)
            g.set_node_supply(0,int(rounded.sum()))
            g.set_nodes_supplies(np.arange(self.f+1,self.f+self.c+1,dtype=np.int32),-rounded)
            return g

        def score(opened, graphs, weights, stop):
            if not opened.any() or self.capacity@opened<self.required-1e-7:
                return math.inf
            value=float(self.fixed@opened)
            for g,weight in zip(graphs,weights):
                if time.monotonic()>=stop:
                    return math.inf
                g.set_arc_capacities(facility_arcs,capacities*opened)
                if g.solve()!=g.OPTIMAL:
                    return math.inf
                value+=float(weight)*g.optimal_cost()/(quantity_scale*cost_scale)
            return value

        # An inexpensive mean-demand descent supplies a starting plan, with no
        # Benders master or cuts. Keep all-open as a robust fallback.
        mass=float(self.probability.sum())
        mean=self.probability@self.demand/mass if mass>0 else self.demand.mean(axis=0)
        mean_graph=[graph(mean)]
        initial=all_open.copy()
        initial_cost=score(initial,mean_graph,[mass],deadline)
        construction_end=min(deadline,began+min(3.,budget*.08))
        for _ in range(self.f):
            chosen=None; value=initial_cost
            for i in rng.permutation(np.flatnonzero(initial)):
                candidate=initial.copy();candidate[i]=0
                trial=score(candidate,mean_graph,[mass],construction_end)
                if trial<value-1e-7:
                    chosen,value=candidate,trial
                if time.monotonic()>=construction_end:break
            if chosen is None:break
            initial,initial_cost=chosen,value

        # Stratification preserves probability mass; extra real scenarios make
        # the search less dependent on the original 6--16-scenario approximation.
        # Measure original-data shipment work to use the rest of the deadline
        # for search instead of leaving a fixed, overly generous tail reserve.
        probe_started=time.monotonic()
        probes=np.unique(np.linspace(0,self.s-1,min(5,self.s)).astype(int))
        for k in probes:
            self.greedy(initial,int(k))
            self.transport(initial,int(k),.25)
        final_reserve=min(budget*.6,max(2.0,(time.monotonic()-probe_started)/len(probes)*self.s*1.05+.3))
        sample_size=128 if strategy=='annealing-wide' else 64 if strategy=='ils-flow' else 32
        sample,weights=self.representatives(seed,sample_limit=sample_size)
        graphs=[graph(self.demand[int(k)]) for k in sample]
        search_fraction=.18 if strategy=='full-flow' else .52
        search_end=min(deadline-final_reserve-2,began+budget*search_fraction)
        progress(f'{strategy} sample={len(sample)}, final recourse reserve={final_reserve:.2f}s')
        cache={}; elite={}
        def evaluate(opened):
            key=tuple(opened.tolist())
            if key not in cache:
                cache[key]=score(opened,graphs,weights,search_end)
                counts['evaluations']+=1
                if math.isfinite(cache[key]):elite[key]=cache[key]
            return cache[key]
        current=initial.copy();current_cost=evaluate(current)
        other=evaluate(all_open)
        if other<current_cost:current,current_cost=all_open.copy(),other
        best,best_cost=current.copy(),current_cost
        progress(f'{strategy} start sampled={best_cost:.4f}, open={int(best.sum())}')
        tabu={}
        while time.monotonic()<search_end:
            counts['iterations']+=1
            iteration=counts['iterations']
            candidates=[]
            amount=16 if strategy in ('tabu-flow','ils-flow') else 1
            for _ in range(amount):
                candidate=current.copy()
                if rng.random()<.55:
                    change=rng.choice(self.f,1,replace=False)
                elif rng.random()<.8 and current.any() and (1-current).any():
                    change=np.array([rng.choice(np.flatnonzero(current)),rng.choice(np.flatnonzero(1-current))])
                else:
                    change=rng.choice(self.f,min(self.f,int(rng.integers(2,5))),replace=False)
                candidate[change]=1-candidate[change]
                if not candidate.any() or self.capacity@candidate<self.required-1e-7:continue
                value=evaluate(candidate)
                if not math.isfinite(value):continue
                if strategy=='tabu-flow' and any(tabu.get(int(i),0)>iteration for i in change) and value>=best_cost:
                    continue
                candidates.append((value,candidate,change))
                if time.monotonic()>=search_end:break
            if not candidates:continue
            value,candidate,change=min(candidates,key=lambda t:t[0])
            fraction=max(0,(search_end-time.monotonic())/max(.01,search_end-began))
            temperature=max(.1,abs(best_cost)*.002*fraction**2)
            accepted = strategy=='tabu-flow' or value<=current_cost or (strategy not in ('ils-flow','multistart-flow') and rng.random()<math.exp(max(-700,(current_cost-value)/temperature)))
            if accepted:
                current,current_cost=candidate,value
                for i in change:tabu[int(i)]=iteration+int(rng.integers(5,12))
            if value<best_cost-1e-7:
                best,best_cost=candidate.copy(),value
                progress(f'{strategy} iteration={iteration}, best sampled={value:.4f}, open={int(best.sum())}')
            if strategy=='ils-flow' and not accepted or strategy=='multistart-flow' and iteration%40==0:
                # Escape a local optimum with a feasible multi-facility change.
                current=best.copy()
                change=rng.choice(self.f,min(self.f,int(rng.integers(2,7))),replace=False)
                current[change]=1-current[change]
                for i in rng.permutation(np.flatnonzero(1-current)):
                    if current.any() and self.capacity@current>=self.required-1e-7:break
                    current[i]=1
                current_cost=evaluate(current)
            elif iteration%100==0 and strategy in ('annealing-flow','annealing-wide','full-flow'):
                current,current_cost=best.copy(),best_cost
        progress(f'{strategy} search finished: {counts["evaluations"]} patterns, {counts["iterations"]} iterations')

        # Rank elite patterns against EVERY original scenario. Cache graph
        # structures, updating only facility capacities for each candidate.
        full_graphs=[]
        full_end=deadline-final_reserve
        for demand in self.demand:
            if time.monotonic()>=full_end:break
            full_graphs.append(graph(demand))
        selected=best.copy(); full_best=math.inf
        if len(full_graphs)==self.s:
            elite_limit=6 if strategy=='full-flow' else 64
            full_seen=set()
            for key,_ in sorted(elite.items(),key=lambda t:t[1])[:elite_limit]:
                if time.monotonic()>=full_end:break
                candidate=np.asarray(key,dtype=np.int64)
                value=score(candidate,full_graphs,self.probability,full_end)
                if not math.isfinite(value):continue
                counts['full_evaluations']+=1
                full_seen.add(key)
                if value<full_best:
                    selected,full_best=candidate.copy(),value
                    progress(f'{strategy} full-scenario approximate best={value:.6f}, open={int(selected.sum())}')
            if strategy=='full-flow' and math.isfinite(full_best):
                # Local search accepted against the FULL scenario distribution,
                # not the sample. Sampled costs only order candidate proposals.
                while time.monotonic()<full_end:
                    proposals={}
                    for _ in range(18):
                        candidate=selected.copy()
                        if rng.random()<.65 and candidate.any() and (1-candidate).any():
                            change=[rng.choice(np.flatnonzero(candidate)),rng.choice(np.flatnonzero(1-candidate))]
                        else:
                            change=rng.choice(self.f,min(self.f,int(rng.integers(1,4))),replace=False)
                        candidate[change]=1-candidate[change]
                        key=tuple(candidate.tolist())
                        if key in full_seen or not candidate.any() or self.capacity@candidate<self.required-1e-7:continue
                        value=score(candidate,graphs,weights,full_end)
                        if math.isfinite(value):proposals[key]=value
                        if time.monotonic()>=full_end:break
                    if not proposals:continue
                    key=min(proposals,key=proposals.get)
                    candidate=np.asarray(key,dtype=np.int64)
                    full_seen.add(key)
                    value=score(candidate,full_graphs,self.probability,full_end)
                    if not math.isfinite(value):continue
                    counts['full_evaluations']+=1
                    if value<full_best:
                        selected,full_best=candidate,value
                        progress(f'full-flow accepted move: approximate full objective={value:.6f}')
        del full_graphs,graphs
        # Original floating-point feasibility is established before optional LP
        # refinement, so every scenario has a complete fallback allocation.
        shipments=[self.greedy(selected,k) for k in range(self.s)]
        solved=0
        for k in np.argsort(-self.probability,kind='stable'):
            remaining=deadline-time.monotonic()
            if remaining<1:break
            result=self.transport(selected,int(k),min(.5,remaining*.5))
            if result is not None:
                allocation=np.maximum(result[0],0)
                if self.valid_shipments(selected,k,allocation) and np.sum(self.cost*allocation)<=np.sum(self.cost*shipments[k])+1e-7:
                    shipments[k]=allocation;solved+=1
        result=self.serialize(selected,shipments)
        progress(f'{strategy} final={result["objective_value"]:.6f}, elites fully scored={counts["full_evaluations"]}, LP scenarios={solved}/{self.s}')
        return result

    def callback_benders(self, deadline, seed, share_cuts=False, greedy_start=False):
        """Full-distribution Benders in a persistent SCIP constraint handler."""
        import highspy
        from pyscipopt import Model, Conshdlr, SCIP_RESULT, quicksum, SCIP_PARAMSETTING
        from concurrent.futures import ThreadPoolExecutor
        from scipy.sparse import vstack
        problem=self
        groups=self.s if self.s<=250 else 32
        order=np.argsort(self.demand.sum(axis=1),kind='stable')
        group_of=np.empty(self.s,dtype=int)
        for g,indices in enumerate(np.array_split(order,groups)):group_of[indices]=g
        matrix=vstack([self.supply_rows,self.customer_rows],format='csr')
        cost=self.cost.ravel()

        class Deadline(Exception):pass
        class TransportWorker:
            def __init__(worker,indices):
                worker.indices=indices
                worker.lp=highspy.Highs()
                worker.lp.setOptionValue('output_flag',False)
                worker.lp.setOptionValue('threads',1)
                worker.lp.setOptionValue('presolve','off')
                worker.lp.setOptionValue('solver','simplex')
                worker.lp.setOptionValue('simplex_strategy',1)
                worker.lp.setOptionValue('primal_feasibility_tolerance',1e-8)
                worker.lp.setOptionValue('dual_feasibility_tolerance',1e-8)
                n=problem.f*problem.c
                worker.lp.addCols(n,cost,np.zeros(n),np.full(n,highspy.kHighsInf),0,np.zeros(n+1,dtype=np.int32),np.empty(0,dtype=np.int32),np.empty(0))
                worker.lp.addRows(problem.f+problem.c,np.r_[np.full(problem.f,-highspy.kHighsInf),problem.demand[0]],np.r_[problem.capacity,problem.demand[0]],matrix.nnz,matrix.indptr.astype(np.int32),matrix.indices.astype(np.int32),matrix.data)
                worker.rows=np.arange(problem.f+problem.c,dtype=np.int32)
            def evaluate(worker,opened,stop,primal=False):
                values=np.zeros(groups);intercepts=np.zeros(groups);coefficients=np.zeros((groups,problem.f));allocations=[]
                for k in worker.indices:
                    remaining=stop-time.monotonic()
                    if remaining<=.02:raise Deadline()
                    # HiGHS tracks accumulated runtime across reoptimizations.
                    worker.lp.setOptionValue('time_limit',worker.lp.getRunTime()+min(.5,remaining))
                    demand=problem.demand[k]
                    worker.lp.changeRowsBounds(problem.f+problem.c,worker.rows,np.r_[np.full(problem.f,-highspy.kHighsInf),demand],np.r_[problem.capacity*opened,demand])
                    worker.lp.run()
                    if worker.lp.getModelStatus()!=highspy.HighsModelStatus.kOptimal:raise Deadline()
                    sol=worker.lp.getSolution()
                    alpha=np.minimum(np.asarray(sol.row_dual[:problem.f]),0.)
                    # Project tiny numerical dual violations away. These duals
                    # remain feasible for every opening vector in the master.
                    beta=np.minimum(np.asarray(sol.row_dual[problem.f:]),np.min(problem.cost-alpha[:,None],axis=0))
                    g=group_of[k];p=problem.probability[k]
                    values[g]+=p*worker.lp.getObjectiveValue()
                    intercepts[g]+=p*float(beta@demand)
                    coefficients[g]+=p*alpha*problem.capacity
                    if primal:
                        allocation=np.maximum(np.asarray(sol.col_value).reshape(problem.f,problem.c),0.)
                        if not problem.valid_shipments(opened,k,allocation):raise RuntimeError('HiGHS returned invalid shipments')
                        allocations.append((int(k),allocation))
                return values,intercepts,coefficients,allocations

        workers=[TransportWorker(indices) for indices in np.array_split(order,min(2,self.s))]
        pool=ThreadPoolExecutor(max_workers=len(workers))
        def evaluate(opened,stop,primal=False):
            futures=[pool.submit(worker.evaluate,opened,stop,primal) for worker in workers]
            results=[];failure=None
            for future in futures:
                try:results.append(future.result())
                except Exception as error:failure=error
            if failure is not None:raise failure
            return tuple(sum((r[i] for r in results),np.zeros_like(results[0][i])) for i in range(3)),[item for r in results for item in r[3]]
        master=None
        try:
            best=np.ones(self.f,dtype=int)
            began=time.monotonic()
            # Initial full evaluation gives an actual incumbent, not an
            # optimistic theta-only master solution.
            initial,_=evaluate(best,deadline-1)
            initial_seconds=time.monotonic()-began
            reserve=max(3.,min(12.,initial_seconds*1.5+1.5))
            stop=deadline-reserve
            best_value=float(self.fixed@best+initial[0].sum())
            cache={tuple(best.tolist()):initial}
            seed_cuts=[initial]
            if greedy_start and time.monotonic()<stop-1:
                candidate=np.zeros(self.f,dtype=int)
                ranking=np.argsort(self.fixed/np.maximum(self.capacity,1e-12),kind='stable')
                for i in ranking:
                    candidate[i]=1
                    if self.capacity@candidate>=self.required-1e-7:break
                if not np.array_equal(candidate,best):
                    try:
                        greedy_data,_=evaluate(candidate,stop)
                        cache[tuple(candidate.tolist())]=greedy_data
                        seed_cuts.append(greedy_data)
                        value=float(self.fixed@candidate+greedy_data[0].sum())
                        progress(f'greedy warm-start objective={value:.6f}, open={int(candidate.sum())}')
                        if value<best_value:
                            best,best_value,initial=candidate,value,greedy_data
                    except Deadline:
                        pass
            progress(f'callback Benders: groups={groups}, workers={len(workers)}, initial objective={best_value:.6f}, full evaluation={initial_seconds:.2f}s')
            master=Model('full_scenario_benders');master.hideOutput()
            master.setPresolve(SCIP_PARAMSETTING.OFF)
            master.setIntParam('parallel/maxnthreads',1)
            master.setIntParam('randomization/randomseedshift',int(seed))
            master.setRealParam('limits/time',max(.01,stop-time.monotonic()))
            x=[master.addVar(vtype='B',name=f'x_{i}',obj=float(self.fixed[i])) for i in range(self.f)]
            theta=[master.addVar(lb=0.,obj=1.,name=f'theta_{g}') for g in range(groups)]
            master.addCons(quicksum(float(self.capacity[i])*x[i] for i in range(self.f))>=self.required)
            master.addCons(quicksum(x)>=1)
            cuts=0;checks=0;incomplete=False;safe_bound=-math.inf
            pending=[]
            def add_cuts(values,intercepts,coefficients,solution=None,force=False):
                nonlocal cuts
                added=False
                for g in range(groups):
                    if force or master.getSolVal(solution,theta[g])+1e-6<intercepts[g]+sum(coefficients[g,i]*master.getSolVal(solution,x[i]) for i in range(self.f)):
                        master.addCons(theta[g]>=float(intercepts[g])+quicksum(float(coefficients[g,i])*x[i] for i in range(self.f) if coefficients[g,i]),removable=False)
                        cuts+=1;added=True
                return added
            for seed_data in seed_cuts:add_cuts(*seed_data,force=True)
            warm=master.createSol()
            for i in range(self.f):master.setSolVal(warm,x[i],int(best[i]))
            for g in range(groups):master.setSolVal(warm,theta[g],float(initial[0][g])+1e-6)
            # Install the handler only after the known feasible warm start.
            master.addSol(warm)

            class Handler(Conshdlr):
                def candidate(handler,solution):
                    nonlocal best,best_value,checks,safe_bound,incomplete
                    raw=np.array([master.getSolVal(solution,v) for v in x])
                    if np.max(np.abs(raw-np.rint(raw)))>1e-6:return None
                    opened=np.rint(raw).astype(int)
                    if not opened.any() or problem.capacity@opened<problem.required-1e-7:return None
                    key=tuple(opened.tolist())
                    if key not in cache:
                        safe_bound=max(safe_bound,float(master.getDualbound()))
                        if time.monotonic()>=stop:raise Deadline()
                        data,_=evaluate(opened,stop)
                        cache[key]=data;checks+=1
                        if share_cuts:pending.append(data)
                        value=float(problem.fixed@opened+data[0].sum())
                        if value<best_value-1e-7:
                            best,best_value=opened,value
                            progress(f'callback Benders NEW BEST={value:.6f}, evaluations={checks}, cuts={cuts}')
                    return cache[key]
                def conscheck(handler,constraints,solution,check_integrality,check_lp_rows,print_reason,completely,**kwargs):
                    nonlocal incomplete
                    try:data=handler.candidate(solution)
                    except Deadline:
                        incomplete=True;master.interruptSolve()
                        return {'result':SCIP_RESULT.INFEASIBLE}
                    if data is None:return {'result':SCIP_RESULT.FEASIBLE}
                    violated=any(master.getSolVal(solution,theta[g])+1e-5<data[0][g] for g in range(groups))
                    return {'result':SCIP_RESULT.INFEASIBLE if violated else SCIP_RESULT.FEASIBLE}
                def consenfolp(handler,constraints,n_useful_conss,sol_infeasible):
                    nonlocal incomplete
                    if share_cuts:
                        added=False
                        while pending:
                            added=add_cuts(*pending.pop()) or added
                        if added:return {'result':SCIP_RESULT.CONSADDED}
                    try:data=handler.candidate(None)
                    except Deadline:
                        incomplete=True;master.interruptSolve()
                        # A redundant valid constraint prevents accepting an
                        # unchecked incumbent during termination.
                        master.addCons(quicksum(x)>=0)
                        return {'result':SCIP_RESULT.CONSADDED}
                    if data is not None and add_cuts(*data):return {'result':SCIP_RESULT.CONSADDED}
                    return {'result':SCIP_RESULT.FEASIBLE}
                def consenfops(handler,constraints,n_useful_conss,sol_infeasible,obj_infeasible):
                    return {'result':SCIP_RESULT.SOLVELP}
                def conslock(handler,constraint,locktype,nlockspos,nlocksneg):
                    for variable in x+theta:
                        master.addVarLocksType(variable,locktype,nlockspos+nlocksneg,nlockspos+nlocksneg)
            handler=Handler()
            master.includeConshdlr(handler,'scenario_recourse','full-scenario Benders recourse',sepapriority=-10,enfopriority=-10,chckpriority=-10,sepafreq=-1,propfreq=-1,needscons=False)
            if time.monotonic()<stop:
                master.optimize()
                lower=safe_bound if incomplete else float(master.getDualbound())
                status=str(master.getStatus())
            else:
                lower=-math.inf;status='not_started'
            try:
                _,allocations=evaluate(best,deadline-.5,primal=True)
                shipments=[None]*self.s
                for k,allocation in allocations:shipments[k]=allocation
            except Deadline:
                shipments=[self.greedy(best,k) for k in range(self.s)]
            result=self.serialize(best,shipments)
            if not math.isfinite(lower) or abs(lower)>1e19:lower=None
            gap=None if lower is None else max(0.,(result['objective_value']-lower)/max(1.,abs(result['objective_value'])))
            self.benders_stats={'lower_bound':lower,'objective':result['objective_value'],'relative_gap':gap,'status':status,'evaluations':checks,'cuts':cuts,'groups':groups,'all_scenarios':self.s,'incomplete_callback':incomplete,'shared_candidate_cuts':share_cuts,'greedy_start':greedy_start}
            import json
            progress('BENDERS_STATS '+json.dumps(self.benders_stats))
            return result
        finally:
            pool.shutdown(wait=True)
            if master is not None:master.freeProb()

    def serialize(self, opened, shipments):
        if self.capacity @ opened < self.required - 1e-7:
            raise RuntimeError('Final facility capacity validation failed')
        y = {}
        objective = float(self.fixed @ opened)
        for k, allocation in enumerate(shipments):
            if not self.valid_shipments(opened, k, allocation):
                raise RuntimeError(f'Invalid recourse in scenario {k}')
            objective += float(self.probability[k] * np.sum(self.cost * allocation))
            scenario = {}
            for i, row in enumerate(allocation):
                positive = np.flatnonzero(row > 0)
                if len(positive):
                    scenario[str(i)] = {str(int(j)): float(row[j]) for j in positive}
            y[str(k)] = scenario
        return {'objective_value': objective,
                'open_facilities': np.flatnonzero(opened).tolist(),
                'x': {str(i): int(v) for i, v in enumerate(opened)}, 'y': y}


def solve(instance, time_limit=56.0, seed=0, search="annealing-flow"):
    if search not in SEARCH_METHODS:
        raise ValueError("Unknown facility search method")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be positive and finite')
    start = time.monotonic()
    deadline = start + time_limit
    problem = FacilityProblem(instance)
    if search in ("benders-scip", "benders-scip-shared", "benders-scip-greedy"):
        return problem.callback_benders(deadline, seed, share_cuts=search.endswith("-shared"),greedy_start=search.endswith("-greedy"))
    if search in ("annealing-flow", "tabu-flow", "ils-flow", "multistart-flow", "annealing-wide", "full-flow"):
        return problem.metaheuristic(deadline, seed, search)
    cluster = search in ('scenario-cluster','combined','combined-local')
    reuse = search in ('reuse','combined','combined-local')
    adaptive = search in ('adaptive','combined','combined-local')
    problem.sampling = 'cluster' if cluster else 'strata'
    problem.keep_cuts = reuse
    planning_end = start + .45*time_limit
    if adaptive and time_limit>5:
        # Measure greedy plus LP work before reserving full-scenario recourse.
        probes=np.unique(np.linspace(0,problem.s-1,min(5,problem.s)).astype(int))
        before=time.monotonic()
        for k in probes:
            problem.greedy(np.ones(problem.f,dtype=int),int(k))
            problem.transport(np.ones(problem.f,dtype=int),int(k),.25)
        estimated=(time.monotonic()-before)/len(probes)*problem.s*1.5
        planning_seconds=min(.65*time_limit,max(.15*time_limit,time_limit-2*estimated-3))
        planning_end=min(deadline-2,time.monotonic()+planning_seconds)
        progress(f'adaptive recourse estimate={estimated:.2f}s, planning budget={planning_seconds:.2f}s')
    planning_started=time.monotonic()
    opened = problem.plan_openings(planning_end, seed)
    progress(f'first planning={time.monotonic()-planning_started:.2f}s, open={int(opened.sum())}')
    recourse_started=time.monotonic()
    if not np.any(opened):
        # The published output contract requires a nonempty facility witness,
        # including the degenerate case where all scenario demands are zero.
        opened[int(np.argmin(problem.fixed))] = 1
    shipments = [problem.greedy(opened, k) for k in range(problem.s)]
    # Exact transportation is optional; every unoptimized scenario already has
    # a feasible shipment plan. High-probability scenarios get priority.
    for k in np.argsort(-problem.probability, kind='stable'):
        remaining = deadline - time.monotonic()
        if remaining < max(0.05, min(1.5, 0.04*time_limit)):
            break
        result = problem.transport(opened, int(k), min(remaining * 0.8, 0.5))
        if result is not None:
            allocation = np.maximum(result[0], 0)
            if (problem.valid_shipments(opened, k, allocation)
                    and np.sum(problem.cost * allocation) <= np.sum(problem.cost * shipments[k]) + 1e-7):
                shipments[k] = allocation
    incumbent = problem.serialize(opened, shipments)
    recourse_elapsed=time.monotonic()-recourse_started
    progress(f'full recourse={recourse_elapsed:.2f}s, objective={incumbent["objective_value"]:.6f}')
    # Spend spare time checking a richer scenario approximation. Compare both
    # plans using the actual full scenario distribution, not sampled objectives.
    remaining = deadline - time.monotonic()
    if problem.s > 16 and remaining > 8:
        second_budget=min(remaining*.35,12)
        if adaptive:
            second_budget=max(0,min(remaining*.7,remaining-recourse_elapsed*1.3-2))
        candidate = problem.plan_openings(time.monotonic() + second_budget,
                                          seed, sample_limit=32, initial=opened if reuse else None)
        if not np.any(candidate):
            candidate[int(np.argmin(problem.fixed))] = 1
        if not np.array_equal(opened, candidate):
            alternative = [problem.greedy(candidate, k) for k in range(problem.s)]
            for k in np.argsort(-problem.probability, kind='stable'):
                remaining = deadline - time.monotonic()
                if remaining < 1.5:
                    break
                result = problem.transport(candidate, int(k), min(remaining * 0.8, 0.5))
                if result is not None:
                    allocation = np.maximum(result[0], 0)
                    if problem.valid_shipments(candidate, k, allocation):
                        alternative[k] = allocation
            proposed = problem.serialize(candidate, alternative)
            if proposed['objective_value'] < incumbent['objective_value']:
                incumbent = proposed
    if search in ("open-close-swap", "combined-local"):
        incumbent = problem.improve_openings(incumbent, deadline - 1., seed)
    return incumbent
