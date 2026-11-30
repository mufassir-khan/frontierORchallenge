"""Orienteering with prize-aware destroy-and-repair and CP-SAT segment repair.

The default search reserves up to 20 seconds for two-worker CP-SAT path
repairs. Every replacement preserves feasibility and improves prize, or keeps
prize while shortening travel. Legacy search modes remain available.
"""
from __future__ import annotations

import ast
import heapq
import math
import time

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


def _integer(value, name):
    number = float(value)
    if not math.isfinite(number) or number < 0 or number != int(number):
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(number)


class Orienteering:
    def __init__(self, instance):
        self.ids = sorted(int(key) for key in instance['prizes'])
        if len(self.ids) != instance['n'] or len(self.ids) < 3:
            raise ValueError('Expected at least three cities and one prize per city')
        self.index = {node: index for index, node in enumerate(self.ids)}
        self.depot = self.index[int(instance['depot'])]
        self.budget = _integer(instance['t0'], 't0')
        self.prize = [_integer(instance['prizes'][str(node)], 'prize') for node in self.ids]
        self.size = len(self.ids)
        self.distance = [[None] * self.size for _ in self.ids]
        for index in range(self.size):
            self.distance[index][index] = 0
        for key, value in instance['travel_times'].items():
            first, second = ast.literal_eval(key)
            a, b = self.index[first], self.index[second]
            cost = _integer(value, 'travel time')
            self.distance[a][b] = self.distance[b][a] = cost
        if any(value is None for row in self.distance for value in row):
            raise ValueError('Missing travel time in the complete graph')
        if self.prize[self.depot] != 0:
            raise ValueError('The depot prize must be zero')

    def length(self, tour):
        return sum(self.distance[a][b] for a, b in zip(tour, tour[1:]))

    def value(self, tour):
        return sum(self.prize[node] for node in tour[1:-1])

    def valid(self, tour):
        return (len(tour) >= 4 and tour[0] == tour[-1] == self.depot
                and len(set(tour[:-1])) == len(tour) - 1
                and self.length(tour) <= self.budget)

    def seed(self, deadline):
        """Choose a good triangle, or find a nonmetric cycle via shortest paths."""
        depot = self.depot
        others = [node for node in range(self.size) if node != depot]
        chosen, rank = None, None
        shortest, shortest_length = None, math.inf
        for offset, a in enumerate(others):
            for b in others[offset + 1:]:
                length = self.distance[depot][a] + self.distance[a][b] + self.distance[b][depot]
                if length <= self.budget:
                    if length < shortest_length:
                        shortest, shortest_length = [depot, a, b, depot], length
                    score = (self.prize[a] + self.prize[b], -length)
                    if rank is None or score > rank:
                        chosen, rank = [depot, a, b, depot], score
            if time.monotonic() >= deadline:
                break
        if chosen is not None:
            self.shortest_seed = shortest
            return chosen
        # The schema promises symmetry, but not triangle inequality. A feasible
        # longer cycle may exist even when every triangle exceeds the budget.
        for source in others:
            if time.monotonic() >= deadline:
                break
            labels = {source: 0}
            previous = {}
            queue = [(0, source)]
            while queue and time.monotonic() < deadline:
                length, node = heapq.heappop(queue)
                if labels[node] != length:
                    continue
                if node != source and self.distance[depot][source] + length + self.distance[node][depot] <= self.budget:
                    route = [node]
                    while route[-1] != source:
                        route.append(previous[route[-1]])
                    return [depot] + route[::-1] + [depot]
                for target in others:
                    if target == node:
                        continue
                    candidate = length + self.distance[node][target]
                    if candidate < labels.get(target, math.inf):
                        labels[target] = candidate
                        previous[target] = node
                        heapq.heappush(queue, (candidate, target))
        raise RuntimeError('No feasible tour with three cities was found')

    def expand_seed(self, initial, deadline):
        """Build several prize-aware starting tours before constrained search."""
        distances = np.asarray(self.distance, dtype=np.int64)
        prizes = np.asarray(self.prize, dtype=float)
        best = initial[:]

        def shorten(route):
            for _ in range(8):
                if time.monotonic() >= deadline or len(route) < 5:
                    break
                ends = np.asarray(route, dtype=int)
                first, second = ends[:-1], ends[1:]
                saving = (distances[first[:, None], first] + distances[second[:, None], second]
                          - distances[first, second][:, None] - distances[first, second])
                eligible = np.triu(np.ones(saving.shape, dtype=bool), 2)
                eligible[0, -1] = False
                eligible &= saving < 0
                if not np.any(eligible):
                    break
                row, column = np.unravel_index(np.argmin(np.where(eligible, saving, 0)), saving.shape)
                route[row + 1:column + 1] = reversed(route[row + 1:column + 1])
            return route

        for start in (getattr(self, 'shortest_seed', initial), initial):
            for exponent in (1.0, 0.7, 1.3):
                if time.monotonic() >= deadline:
                    return best
                route = start[:]
                for _ in range(3):
                    route = shorten(route)
                    total = self.length(route)
                    visited = set(route)
                    unused = [v for v in range(self.size) if v not in visited]
                    while unused and time.monotonic() < deadline:
                        candidates = np.asarray(unused, dtype=int)
                        endpoints = np.asarray(route, dtype=int)
                        extra = (distances[endpoints[:-1, None], candidates]
                                 + distances[candidates, endpoints[1:, None]]
                                 - distances[endpoints[:-1], endpoints[1:]][:, None])
                        positions = extra.argmin(axis=0)
                        increments = extra[positions, np.arange(len(unused))]
                        fits = total + increments <= self.budget
                        if not np.any(fits):
                            break
                        priority = (prizes[candidates] + 0.01) / np.maximum(0.1, increments) ** exponent
                        priority[~fits] = -np.inf
                        chosen = int(priority.argmax())
                        route.insert(int(positions[chosen]) + 1, unused.pop(chosen))
                        total += int(increments[chosen])
                    if self.valid(route) and (self.value(route), -self.length(route)) > (self.value(best), -self.length(best)):
                        best = route[:]
        return best

    def destroy_repair(self, initial, deadline, seed):
        """Prize-aware removal, randomized insertion, and route shortening."""
        import os
        import sys
        rng = np.random.default_rng(seed)
        distances = np.asarray(self.distance, dtype=np.int64)
        prizes = np.asarray(self.prize, dtype=float)
        best = current = initial[:]
        best_value = current_value = self.value(best)
        began = time.monotonic()
        iterations = 0
        counts = [0, 0, 0]
        gains = [1.0, 1.0, 1.0]
        verbose = os.environ.get('FRONTIER_PROGRESS') == '1'

        def shorten(route):
            for _ in range(12):
                if len(route) < 5 or time.monotonic() >= deadline:
                    break
                a = np.asarray(route[:-1]); b = np.asarray(route[1:])
                delta = distances[a[:, None], a] + distances[b[:, None], b] - distances[a, b][:, None] - distances[a, b]
                allowed = np.triu(np.ones(delta.shape, dtype=bool), 2)
                allowed[0, -1] = False
                delta = np.where(allowed, delta, 0)
                i, j = np.unravel_index(delta.argmin(), delta.shape)
                if delta[i, j] >= 0:
                    break
                route[i+1:j+1] = reversed(route[i+1:j+1])
            return route

        while time.monotonic() < deadline:
            iterations += 1
            # Diversify occasionally from the best tour, otherwise retain the
            # current accepted walk through the neighbourhood.
            route = (best if iterations % 15 == 0 else current)[:]
            interior = route[1:-1]
            amount = min(len(interior)-2, max(1, int(len(interior)*rng.uniform(.08, .35))))
            weights = np.asarray(gains) / (np.asarray(counts) + 1)
            probabilities = .2/3 + .8*weights/weights.sum()
            operator = int(rng.choice(3, p=probabilities))
            counts[operator] += 1
            if operator == 0:
                # Low prize relative to the travel saved by removing the city.
                a=np.asarray(route[:-2]); v=np.asarray(interior); b=np.asarray(route[2:])
                savings=distances[a,v]+distances[v,b]-distances[a,b]
                merit=prizes[v]/np.maximum(1, savings)
                ranked=np.argsort(merit*rng.uniform(.6,1.4,len(v)))
                removed=set(v[ranked[:amount]].tolist())
            elif operator == 1:
                # Remove a contiguous section to permit a different region.
                start=int(rng.integers(len(interior)))
                removed={interior[(start+j)%len(interior)] for j in range(amount)}
            else:
                removed=set(rng.choice(interior, amount, replace=False).tolist())
            route=shorten([v for v in route if v not in removed])
            exponent=float(rng.choice([.6, .85, 1., 1.2, 1.5]))
            for _ in range(3):
                route=shorten(route)
                length=self.length(route)
                visited=set(route)
                unused=np.asarray([v for v in range(self.size) if v not in visited],dtype=int)
                while len(unused) and time.monotonic()<deadline:
                    a=np.asarray(route[:-1]); b=np.asarray(route[1:])
                    increments=distances[a[:,None],unused]+distances[unused,b[:,None]]-distances[a,b][:,None]
                    positions=increments.argmin(axis=0)
                    costs=increments[positions,np.arange(len(unused))]
                    fits=length+costs<=self.budget
                    if not fits.any(): break
                    scores=(prizes[unused]+.01)/np.maximum(.1,costs)**exponent
                    scores*=rng.uniform(.8,1.2,len(unused))
                    scores[~fits]=-np.inf
                    chosen=int(scores.argmax())
                    route.insert(int(positions[chosen])+1,int(unused[chosen]))
                    length+=int(costs[chosen])
                    unused=np.delete(unused,chosen)
            if not self.valid(route):
                continue  # Removal can increase length on nonmetric instances.
            value=self.value(route)
            if (value,-self.length(route))>(best_value,-self.length(best)):
                gain=value-best_value
                gains[operator]+=max(1,gain)
                best,best_value=route[:],value
                if verbose:
                    print(f'[destroy-repair] iteration={iterations} best={value} travel={self.length(best)}/{self.budget}',file=sys.stderr,flush=True)
            remaining=max(0,(deadline-time.monotonic())/max(.001,deadline-began))
            temperature=max(.2,best_value*.003*remaining)
            if value>=current_value or rng.random()<math.exp(max(-700,(value-current_value)/temperature)):
                current,current_value=route,value
        if verbose:
            print(f'[destroy-repair] finished iterations={iterations} best={best_value}',file=sys.stderr,flush=True)
        return best

    def segment_repair(self, initial, deadline, seed):
        """Optimize short paths while freezing the rest of a feasible incumbent."""
        import os
        import random
        import sys
        from ortools.sat.python import cp_model

        problem = self
        began = time.monotonic()
        verbose = os.environ.get('FRONTIER_PROGRESS') == '1'
        if verbose:
            print(f'[segment-repair] starting objective={self.value(initial)} workers=2', file=sys.stderr, flush=True)
        rng = random.Random(seed)
        best = initial[:]
        attempts = improvements = 0
        while time.monotonic() < deadline - .1:
            count = min(rng.choice([6, 8, 12, 16]), len(best) - 3)
            left = rng.randrange(0, len(best) - count - 2)
            right = left + count + 1
            original = best[left:right + 1]
            anchors = [original[0], original[-1]]
            outside = set(best[:left + 1] + best[right:])
            unused = [v for v in range(problem.size) if v not in outside and v not in original]
            # Prefer high-prize vertices close to the removed path, with randomized
            # ranking so repeated neighborhoods do not always use the same pool.
            ranked = sorted(unused, key=lambda v: (
                problem.prize[v] * rng.uniform(.7, 1.3)
                / max(1, min(problem.distance[v][u] for u in original)) ** 2), reverse=True)
            vertices = anchors + original[1:-1] + ranked[:max(10, 30 - count)]
            n = len(vertices)
            distance = problem.distance
            budget = problem.budget - problem.length(best) + problem.length(original)
            model = cp_model.CpModel()
            edges = {}
            arcs = [(1, 0, model.new_constant(1))]
            selected = {}
            for i in range(2, n):
                selected[i] = model.new_bool_var(f'y{i}')
                arcs.append((i, i, selected[i].Not()))
            for i in range(n):
                if i == 1:
                    continue
                for j in range(1, n):
                    if i == j:
                        continue
                    if distance[vertices[i]][vertices[j]] > budget:
                        continue
                    edge = model.new_bool_var(f'e{i}_{j}')
                    edges[i, j] = edge
                    arcs.append((i, j, edge))
            model.add_circuit(arcs)
            travel = sum(distance[vertices[i]][vertices[j]] * var for (i, j), var in edges.items())
            model.add(travel <= budget)
            # At least two prize cities must remain in the whole route.
            model.add(sum(selected.values()) >= max(0, 2 - len(set(best[1:-1]) - set(original[1:-1]))))
            prize = sum(problem.prize[vertices[i]] * var for i, var in selected.items())
            model.maximize(prize * (problem.budget + 1) - travel)
            old_edges = set(zip(original, original[1:]))
            for (i, j), var in edges.items():
                model.add_hint(var, int((vertices[i], vertices[j]) in old_edges))
            for i, var in selected.items():
                model.add_hint(var, int(vertices[i] in original))
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 2
            solver.parameters.random_seed = rng.randrange(2**30)
            solver.parameters.max_time_in_seconds = min(.5, max(.001, deadline - time.monotonic() - .02))
            if time.monotonic() >= deadline:
                break
            status = solver.solve(model)
            attempts += 1
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                continue
            successors = {i: j for (i, j), var in edges.items() if solver.boolean_value(var)}
            path = [0]
            while path[-1] != 1 and len(path) <= n:
                path.append(successors[path[-1]])
            candidate = best[:left] + [vertices[i] for i in path] + best[right + 1:]
            if not problem.valid(candidate):
                raise RuntimeError('Invalid CP-SAT replacement')
            if (problem.value(candidate), -problem.length(candidate)) > (problem.value(best), -problem.length(best)):
                best = candidate
                improvements += 1
                if verbose:
                    print(f'[segment-repair] attempt={attempts} best={problem.value(best)} travel={problem.length(best)} elapsed={time.monotonic()-began:.2f}', file=sys.stderr, flush=True)
        if verbose:
            print(f'[segment-repair] finished attempts={attempts} improvements={improvements} best={self.value(best)}', file=sys.stderr, flush=True)
        return best


    def output(self, route):
        if not self.valid(route):
            raise RuntimeError('Invalid orienteering incumbent')
        nodes = [self.ids[node] for node in route]
        return {'objective_value': float(self.value(route)),
                'visited_nodes': nodes[:-1],
                'edges': [[a, b] for a, b in zip(nodes, nodes[1:])],
                'tour': nodes}

    def genetic_candidate(self, incumbent, deadline, seed):
        try:
            import pyvrp
            from pyvrp.stop import MaxRuntime
        except ImportError:
            return None
        model = pyvrp.Model()
        locations = [model.add_location(0, 0) for _ in self.distance]
        model.add_depot(locations[self.depot])
        clients = [node for node in range(self.size) if node != self.depot]
        client_index = {node: index for index, node in enumerate(clients)}
        for node in clients:
            model.add_client(locations[node], prize=self.prize[node] * (self.budget + 1), required=False)
        model.add_vehicle_type(num_available=1, max_distance=self.budget)
        for a, row in enumerate(self.distance):
            for b, value in enumerate(row):
                model.add_edge(locations[a], locations[b], distance=value)
        data = model.data()
        warm = pyvrp.Solution(data, [pyvrp.Route(data, [pyvrp.Activity(pyvrp.ActivityType.CLIENT, client_index[node])
                                     for node in incumbent[1:-1]], 0)])
        remaining = deadline - time.monotonic()
        if remaining <= 0.02:
            return incumbent
        result = model.solve(stop=MaxRuntime(remaining), seed=seed, display=False,
                             collect_stats=False, initial_solution=warm)
        if result.best.is_feasible() and len(result.best.routes()) == 1:
            candidate = [self.depot] + [clients[activity.idx] for activity in result.best.routes()[0]
                                        if activity.is_client()] + [self.depot]
            # PyVRP has no minimum-visit constraint. A too-short tour is rejected
            # here, leaving the verified three-city incumbent intact.
            if self.valid(candidate) and (self.value(candidate), -self.length(candidate)) > (self.value(incumbent), -self.length(incumbent)):
                return candidate
        return incumbent


def solve(instance, time_limit=56.0, seed=0, search="segment-repair"):
    if search not in ("baseline", "destroy-repair", "hybrid", "segment-repair"):
        raise ValueError("Unknown search method")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be positive and finite')
    deadline = time.monotonic() + time_limit
    problem = Orienteering(instance)
    best = problem.seed(deadline)
    if problem.size > 60:
        preparation_end = min(deadline, time.monotonic() + min(7.0, time_limit * 0.15))
        best = problem.expand_seed(best, preparation_end)
    if time.monotonic() >= deadline or problem.value(best) == sum(problem.prize):
        return problem.output(best)
    if search == 'segment-repair':
        repair_seconds = min(20.0, max(0.0, deadline - time.monotonic()) * .5)
        best = problem.destroy_repair(best, deadline - repair_seconds, seed)
        return problem.output(problem.segment_repair(best, deadline - .1, seed))
    if search == 'destroy-repair':
        return problem.output(problem.destroy_repair(best, deadline - .1, seed))
    if search == 'hybrid':
        try:
            candidate = problem.genetic_candidate(best, time.monotonic() + max(0, deadline-time.monotonic())*.5, seed)
        except (ImportError, ValueError, RuntimeError, TypeError, AttributeError):
            candidate = None
        if candidate is not None:
            best = candidate
        return problem.output(problem.destroy_repair(best, deadline - .1, seed))
    if problem.size > 60 and deadline - time.monotonic() > 1:
        try:
            candidate = problem.genetic_candidate(best, deadline - 0.1, seed)
        except (ImportError, ValueError, RuntimeError, TypeError, AttributeError):
            candidate = None  # Optional acceleration must not discard a feasible tour.
        if candidate is not None:
            return problem.output(candidate)

    manager = pywrapcp.RoutingIndexManager(problem.size, 1, problem.depot)
    routing = pywrapcp.RoutingModel(manager)
    travel = routing.RegisterTransitMatrix(problem.distance)
    routing.SetArcCostEvaluatorOfAllVehicles(travel)
    routing.AddDimension(travel, 0, problem.budget, True, 'Travel')
    scale = problem.budget + 1
    if sum(problem.prize) * scale + problem.budget >= 2**62:
        raise ValueError('Objective exceeds safe integer range')
    active = []
    for node, prize in enumerate(problem.prize):
        if node == problem.depot:
            continue
        index = manager.NodeToIndex(node)
        routing.AddDisjunction([index], prize * scale)
        active.append(routing.ActiveVar(index))
    routing.solver().Add(routing.solver().Sum(active) >= 2)
    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.LOCAL_CHEAPEST_INSERTION
    parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    parameters.log_search = False
    parameters.sat_parameters.num_search_workers = 1
    parameters.sat_parameters.random_seed = int(seed) & 0x7fffffff
    parameters.time_limit.FromMilliseconds(max(1, int((deadline - time.monotonic()) * 1000)))
    routing.CloseModelWithParameters(parameters)
    assignment = routing.ReadAssignmentFromRoutes([best[1:-1]], True)
    remaining = deadline - time.monotonic()
    if remaining > 0.01:
        parameters.time_limit.FromMilliseconds(max(1, int(remaining * 1000)))
        if assignment is not None:
            assignment = routing.SolveFromAssignmentWithParameters(assignment, parameters)
        else:
            assignment = routing.SolveWithParameters(parameters)
        if assignment is not None:
            index = routing.Start(0)
            candidate = [problem.depot]
            for _ in range(problem.size + 1):
                index = assignment.Value(routing.NextVar(index))
                candidate.append(manager.IndexToNode(index))
                if routing.IsEnd(index):
                    break
            if problem.valid(candidate) and (problem.value(candidate), -problem.length(candidate)) >= (problem.value(best), -problem.length(best)):
                best = candidate
    return problem.output(best)
