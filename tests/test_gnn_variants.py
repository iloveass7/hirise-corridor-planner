"""
GNN ablation variants (fix plan 3.1–3.5).

Run from project root:
    python -m unittest tests.test_gnn_variants -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch_geometric.data import Data

from src.models.gnn_model import PhysicsAwareGNN
from src.models.gnn_variants import (
    EDGE_FEATURE_DIM,
    build_gnn_model,
    compute_edge_features,
    fit_feature_stats,
    soft_target_loss,
)


def _graph(seed=0, n=30):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 11, generator=g)
    src = torch.arange(n)
    ei = torch.stack([torch.cat([src, (src + 1) % n]), torch.cat([(src + 1) % n, src])])
    return Data(x=x, edge_index=ei, pos=torch.rand(n, 2, generator=g) * 512)


BASE = {"in_features": 11, "hidden_dim": 32, "heads": 4, "physics_lambda_init": 0.1,
        "dropout_l1": 0.3, "dropout_l2": 0.2, "ffn_dropout": 0.1, "physics_indices": [2, 3]}


class TestFactory(unittest.TestCase):
    def test_legacy_config_builds_original_model_and_loads_checkpoint(self):
        ck = torch.load("checkpoints/gnn_noleak_s42.pt", map_location="cpu", weights_only=False)
        m = build_gnn_model(ck["config"]["model"])
        self.assertIs(type(m), PhysicsAwareGNN)
        m.load_state_dict(ck["model_state_dict"], strict=True)

    def test_forward_logits_matches_forward(self):
        m = PhysicsAwareGNN(**{k: v for k, v in BASE.items()}).eval()
        d = _graph()
        self.assertTrue(torch.allclose(torch.sigmoid(m.forward_logits(d.x, d.edge_index)),
                                       m(d.x, d.edge_index)))


class TestMLP(unittest.TestCase):
    def test_output_ignores_edges(self):
        m = build_gnn_model({**BASE, "type": "mlp"}).eval()
        d = _graph()
        a = m(d.x, d.edge_index)
        b = m(d.x, torch.empty(2, 0, dtype=torch.long))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(((a > 0) & (a < 1)).all())


class TestResidualOutput(unittest.TestCase):
    def test_starts_exactly_at_baseline(self):
        d = _graph()
        for t in ("physics_gatv2", "mlp", "gatv2_anti_smooth"):
            m = build_gnn_model({**BASE, "type": t, "residual_output": True}).eval()
            if t == "gatv2_anti_smooth":
                m.core.set_feature_stats(*fit_feature_stats([d]))
            p = m(d.x, d.edge_index)
            base = d.x[:, 5].clamp(1e-4, 1 - 1e-4)
            self.assertTrue(torch.allclose(p, base, atol=1e-6), t)

    def test_gradient_reaches_correction(self):
        d = _graph()
        m = build_gnn_model({**BASE, "type": "physics_gatv2", "residual_output": True})
        m(d.x, d.edge_index).sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()))


class TestAntiOversmoothing(unittest.TestCase):
    def test_feature_stats_from_given_graphs_only(self):
        a, b = _graph(1), _graph(2)
        mean, std = fit_feature_stats([a])
        self.assertTrue(torch.allclose(mean, a.x.mean(0)))
        self.assertTrue(torch.allclose(std, a.x.std(0, unbiased=False).clamp_min(1e-6)))
        self.assertFalse(torch.allclose(mean, torch.cat([a.x, b.x]).mean(0)))

    def test_forward_and_layer_outputs(self):
        d = _graph()
        m = build_gnn_model({**BASE, "type": "gatv2_anti_smooth"})
        m.core.set_feature_stats(*fit_feature_stats([d]))
        m.eval()
        p = m(d.x, d.edge_index)
        self.assertEqual(p.shape, (30,))
        hs = m.layer_outputs(d.x, d.edge_index)
        self.assertEqual(len(hs), 2)
        self.assertTrue(any(isinstance(mod, torch.nn.LayerNorm) for mod in m.modules()))
        self.assertFalse(any(isinstance(mod, torch.nn.BatchNorm1d) for mod in m.modules()))

    def test_edge_features_change_output(self):
        d = _graph()
        cfg = {**BASE, "type": "gatv2_anti_smooth", "edge_features": True}
        m = build_gnn_model(cfg)
        m.core.set_feature_stats(*fit_feature_stats([d]))
        m.eval()
        e1 = torch.rand(d.edge_index.shape[1], EDGE_FEATURE_DIM)
        self.assertFalse(torch.allclose(m(d.x, d.edge_index, edge_attr=e1),
                                        m(d.x, d.edge_index, edge_attr=e1 * 5)))


class TestEdgeFeatures(unittest.TestCase):
    def test_values_on_hand_built_graph(self):
        pm = torch.zeros(4, 6, dtype=torch.int16)
        pm[:, 3:] = 1                                   # two nodes, vertical boundary of 4 px
        x = torch.zeros(2, 11)
        x[:, 5] = torch.tensor([0.2, 0.9])              # H_learned
        x[:, 7] = torch.tensor([0.5, 0.1])              # intensity mean
        x[:, 8] = torch.tensor([0.05, 0.25])            # intensity std
        d = Data(x=x, edge_index=torch.tensor([[0, 1], [1, 0]]),
                 pos=torch.tensor([[1.0, 1.5], [4.0, 1.5]]), pixel_membership=pm)
        e = compute_edge_features(d)
        self.assertEqual(e.shape, (2, EDGE_FEATURE_DIM))
        diag = (4 ** 2 + 6 ** 2) ** 0.5
        expect = torch.tensor([0.7, 0.4, 0.2, 4 / 6, 3.0 / diag])   # boundary / tile side
        self.assertTrue(torch.allclose(e[0], expect, atol=1e-6), e[0])
        self.assertTrue(torch.allclose(e[0], e[1]))

    def test_no_label_information_used(self):
        d = _graph()
        d.pixel_membership = torch.zeros(8, 8, dtype=torch.int16)
        e1 = compute_edge_features(d)
        d.y = torch.rand(30)
        d.y_haz_frac = torch.rand(30)
        self.assertTrue(torch.equal(e1, compute_edge_features(d)))


class TestSoftTarget(unittest.TestCase):
    def test_weighted_bce_on_fraction(self):
        p = torch.tensor([0.2, 0.7, 0.5])
        frac = torch.tensor([0.0, 1.0, float("nan")])
        w = torch.tensor([10.0, 30.0, 5.0])
        loss = soft_target_loss(p, frac, w)
        bce = -(10 * torch.log(torch.tensor(0.8)) + 30 * torch.log(torch.tensor(0.7))) / 40
        self.assertAlmostEqual(float(loss), float(bce), places=6)


class TestTrainValidateLogging(unittest.TestCase):
    def test_validate_runs_for_every_variant(self):
        from torch_geometric.loader import DataLoader
        from scripts.train_gnn import validate
        from src.data.hazard_rule import load_hazard_rule
        gs = []
        for i in range(2):
            d = _graph(i)
            d.y = torch.rand(30)
            d.pixel_membership = torch.zeros(8, 8, dtype=torch.int16)
            d.edge_feat = compute_edge_features(d)
            del d.pixel_membership
            gs.append(d)
        for cfg in ({"residual_output": True}, {"type": "mlp"}, {"type": "gatv2_anti_smooth", "edge_features": True}):
            m = build_gnn_model({**BASE, **cfg})
            r = validate(m, DataLoader(gs, batch_size=2), torch.device("cpu"), rule=load_hazard_rule("legacy_v2"))
            self.assertIn("cos_sim_layer2", r, cfg)


class TestPredictNodes(unittest.TestCase):
    def test_matches_direct_call_and_handles_edge_features(self):
        from src.models.gnn_variants import predict_nodes
        d = _graph()
        d.pixel_membership = torch.zeros(8, 8, dtype=torch.int16)
        m = build_gnn_model(BASE).eval()
        self.assertTrue(np.allclose(predict_nodes(m, d, torch.device("cpu")),
                                    m(d.x, d.edge_index).detach().numpy()))
        me = build_gnn_model({**BASE, "type": "gatv2_anti_smooth", "edge_features": True}).eval()
        out = predict_nodes(me, d, torch.device("cpu"))
        ref = me(d.x, d.edge_index, edge_attr=compute_edge_features(d)).detach().numpy()
        self.assertTrue(np.allclose(out, ref))

    def test_load_gnn_uses_factory(self):
        from scripts.evaluate_dem_v2 import load_gnn
        m = load_gnn(Path("checkpoints/gnn_noleak_s42.pt"), torch.device("cpu"))
        self.assertIs(type(m), PhysicsAwareGNN)
        self.assertFalse(m.training)


if __name__ == "__main__":
    unittest.main()
