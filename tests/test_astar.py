"""
A* heuristic tests (fix plan 1.2–1.4).

Run from project root:
    python -m unittest tests.test_astar -v
"""

import math
import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch_geometric.data import Data

from src.planning.astar import PhysicsAwareAStar, build_networkx_graph


def _data(pos, edges):
    pos = torch.tensor(pos, dtype=torch.float32)
    ei = torch.tensor(edges, dtype=torch.long).t()
    ei = torch.cat([ei, ei.flip(0)], dim=1)               # undirected
    return Data(x=torch.zeros(len(pos), 11), pos=pos, edge_index=ei)


def _dijkstra(G, s, g):
    return nx.dijkstra_path_length(G, s, g, weight="cost")


def _detour_graph():
    """0=start (0,0), 3=goal (400,0). Direct route 0-1-3 through a high-risk node 1;
    safe detour 0-2-3 via (200,300). The detour is optimal for the true cost
    (0.36 vs 3.59), but is longer in pixels, which is what the legacy heuristic sees."""
    d = _data([[0, 0], [200, 0], [200, 300], [400, 0]], [(0, 1), (1, 3), (0, 2), (2, 3)])
    risks = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    return d, risks


def _random_graph(seed, n=120):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 512, (n, 2))
    G = nx.random_geometric_graph(n, 0.18, pos={i: tuple(p / 512) for i, p in enumerate(pos)}, seed=seed)
    comp = max(nx.connected_components(G), key=len)
    idx = sorted(comp)
    remap = {o: i for i, o in enumerate(idx)}
    edges = [(remap[a], remap[b]) for a, b in G.edges() if a in remap and b in remap]
    d = _data(pos[idx].tolist(), edges)
    d.x[:, 2] = torch.from_numpy(rng.uniform(0, 1, len(idx))).float()   # slope feature
    risks = rng.uniform(0, 1, len(idx)).astype(np.float32)
    return d, risks


class TestAdmissibleMatchesDijkstra(unittest.TestCase):
    def test_detour_graph(self):
        d, r = _detour_graph()
        G, nd = build_networkx_graph(d, r, None)
        opt = _dijkstra(G, 0, 3)
        traj = PhysicsAwareAStar(heuristic="admissible").plan(G, nd, 0, 3)
        self.assertAlmostEqual(traj.total_cost, opt, places=9)
        self.assertEqual([w.node_id for w in traj.waypoints], [0, 2, 3])

    def test_random_graphs(self):
        for seed in range(20):
            d, r = _random_graph(seed)
            G, nd = build_networkx_graph(d, r, None)
            nodes = sorted(G.nodes())
            s, g = nodes[0], nodes[-1]
            opt = _dijkstra(G, s, g)
            traj = PhysicsAwareAStar(heuristic="admissible").plan(G, nd, s, g)
            self.assertAlmostEqual(traj.total_cost, opt, places=9, msg=f"seed {seed}")


class TestLegacyHeuristicDocumentsBug(unittest.TestCase):
    def test_legacy_takes_risky_direct_route(self):
        d, r = _detour_graph()
        G, nd = build_networkx_graph(d, r, None)
        opt = _dijkstra(G, 0, 3)
        traj = PhysicsAwareAStar(heuristic="physics_weighted_legacy", heuristic_weight=1.5).plan(G, nd, 0, 3)
        self.assertGreater(traj.total_cost, opt * 1.5)          # far from optimal
        self.assertEqual([w.node_id for w in traj.waypoints], [0, 1, 3])

    def test_legacy_overestimates_by_orders_of_magnitude(self):
        d, r = _detour_graph()
        G, nd = build_networkx_graph(d, r, None)
        h = PhysicsAwareAStar(heuristic="physics_weighted_legacy").heuristic_fn(G, nd, 3)
        self.assertGreater(h(0) / _dijkstra(G, 0, 3), 10.0)


class TestConsistency(unittest.TestCase):
    def test_h_is_consistent_on_every_edge(self):
        for seed in range(10):
            d, r = _random_graph(seed)
            G, nd = build_networkx_graph(d, r, np.random.default_rng(seed).uniform(0, 0.5, len(r)))
            goal = sorted(G.nodes())[-1]
            h = PhysicsAwareAStar(heuristic="admissible").heuristic_fn(G, nd, goal)
            self.assertEqual(h(goal), 0.0)
            for a, b, c in G.edges(data="cost"):
                self.assertLessEqual(h(a), c + h(b) + 1e-12, f"seed {seed} edge {a}->{b}")

    def test_c_min_at_least_distance_weight_for_nonnegative_risk(self):
        d, r = _random_graph(3)
        G, _ = build_networkx_graph(d, r, None)
        self.assertGreaterEqual(G.graph["c_min"], 0.25 - 1e-12)   # exp(3*0) * 0.25
        self.assertGreater(G.graph["tile_diag"], 0)

    def test_c_min_follows_configured_distance_weight(self):
        d, r = _random_graph(4)
        G, _ = build_networkx_graph(d, np.zeros_like(r), None,
                                    cost_params={"risk_weight": 0.6, "dist_weight": 0.5,
                                                 "slope_weight": 0.0, "risk_exp_scale": 3.0})
        self.assertAlmostEqual(G.graph["c_min"], 0.5, places=9)   # zero risk, zero slope term


class TestPrecision(unittest.TestCase):
    def test_edge_costs_are_float64_with_float32_risks(self):
        d, r = _random_graph(5)
        G, _ = build_networkx_graph(d, r.astype(np.float32), None)
        for _, _, c in G.edges(data="cost"):
            self.assertIs(type(c), float)


class TestUncertaintyPenalty(unittest.TestCase):
    """fix plan 4.1: cost *= 1 + k * mean(u_norm_i, u_norm_j), u_norm = clip(u / scale, 0, 1)."""

    def setUp(self):
        self.d, self.r = _random_graph(7)
        self.u = np.random.default_rng(7).uniform(0, 0.03, len(self.r))   # E005-like variances

    def _costs(self, G):
        return {(a, b): c for a, b, c in G.edges(data="cost")}

    def test_default_k0_is_no_op(self):
        G0, _ = build_networkx_graph(self.d, self.r, None)
        G1, _ = build_networkx_graph(self.d, self.r, self.u)
        self.assertEqual(self._costs(G0), self._costs(G1))

    def test_continuous_multiplier(self):
        G0, _ = build_networkx_graph(self.d, self.r, None)
        G1, _ = build_networkx_graph(self.d, self.r, self.u, uncertainty_k=2.0, uncertainty_scale=0.02)
        c0, c1 = self._costs(G0), self._costs(G1)
        un = np.clip(self.u.astype(np.float32).astype(np.float64) / 0.02, 0, 1)   # input cast to float32
        for (a, b), c in c0.items():
            self.assertAlmostEqual(c1[(a, b)], c * (1 + 2.0 * 0.5 * (un[a] + un[b])), places=12)

    def test_legacy_threshold_mode(self):
        u = self.u.copy()
        u[0] = 0.5                                       # only node 0 above 0.3
        G0, _ = build_networkx_graph(self.d, self.r, None)
        G1, _ = build_networkx_graph(self.d, self.r, u, uncertainty_mode="threshold_legacy")
        c0, c1 = self._costs(G0), self._costs(G1)
        for (a, b), c in c0.items():
            self.assertAlmostEqual(c1[(a, b)], c * (2.0 if a == 0 else 1.0), places=12)

    def test_continuous_requires_scale(self):
        with self.assertRaises(ValueError):
            build_networkx_graph(self.d, self.r, self.u, uncertainty_k=1.0)

    def test_astar_still_optimal_with_penalty(self):
        G, nd = build_networkx_graph(self.d, self.r, self.u, uncertainty_k=2.0, uncertainty_scale=0.02)
        nodes = sorted(G.nodes())
        opt = _dijkstra(G, nodes[0], nodes[-1])
        t = PhysicsAwareAStar(heuristic="admissible").plan(G, nd, nodes[0], nodes[-1])
        self.assertAlmostEqual(t.total_cost, opt, places=9)


class TestConfigAndStats(unittest.TestCase):
    def test_defaults_from_config(self):
        p = PhysicsAwareAStar()
        self.assertEqual(p.heuristic, "admissible")
        self.assertEqual(p.heuristic_weight, 1.0)

    def test_legacy_keyword_keeps_old_behaviour(self):
        p = PhysicsAwareAStar(use_physics_heuristic=True)
        self.assertEqual((p.heuristic, p.heuristic_weight), ("physics_weighted_legacy", 1.5))
        self.assertEqual(PhysicsAwareAStar(use_physics_heuristic=False).heuristic, "euclidean_legacy")

    def test_return_stats_counts_expansions(self):
        d, r = _detour_graph()
        G, nd = build_networkx_graph(d, r, None)
        traj, st = PhysicsAwareAStar().plan(G, nd, 0, 3, return_stats=True)
        self.assertIsNotNone(traj)
        self.assertGreaterEqual(st["expanded"], 2)          # closed nodes; goal not counted

    def test_wa_star_weight_bounds_suboptimality(self):
        for seed in range(10):
            d, r = _random_graph(seed)
            G, nd = build_networkx_graph(d, r, None)
            nodes = sorted(G.nodes())
            opt = _dijkstra(G, nodes[0], nodes[-1])
            t = PhysicsAwareAStar(heuristic="admissible", heuristic_weight=2.0).plan(G, nd, nodes[0], nodes[-1])
            self.assertLessEqual(t.total_cost, 2.0 * opt + 1e-9)


if __name__ == "__main__":
    unittest.main()
