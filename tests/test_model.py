"""
Unit tests for model components (no GPU required, no model weights downloaded).
Uses tiny random dimensions to test shapes and forward-pass correctness.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch
from torch_geometric.data import HeteroData

from src.model.fusion import FeatureFusion
from src.model.heads import TaskHeads
from src.graph.schema import EDGE_TYPES


def make_dummy_heterodata(N: int = 10) -> HeteroData:
    data = HeteroData()
    data["node"].x = torch.randint(0, 40, (N,))
    data["node"].attr = torch.rand(N, 3)
    for rel in EDGE_TYPES:
        # Random sparse edges
        n_edges = max(1, N // 3)
        src = torch.randint(0, N, (n_edges,))
        dst = torch.randint(0, N, (n_edges,))
        data["node", rel, "node"].edge_index = torch.stack([src, dst])
    return data


class TestRGCNEncoder:
    def test_forward_shape(self):
        from src.model.rgcn import RGCNEncoder
        from src.graph.schema import NUM_NODE_TYPES, NUM_EDGE_TYPES

        rgcn = RGCNEncoder(
            num_node_types=NUM_NODE_TYPES,
            num_edge_types=NUM_EDGE_TYPES,
            node_embed_dim=8,
            hidden_dim=16,
            out_dim=16,
        )
        data = make_dummy_heterodata(N=12)
        batch = torch.zeros(12, dtype=torch.long)
        out = rgcn(data, batch)
        assert out.shape == (1, 16)

    def test_forward_batched(self):
        from src.model.rgcn import RGCNEncoder
        from src.graph.schema import NUM_NODE_TYPES, NUM_EDGE_TYPES
        from torch_geometric.data import Batch

        rgcn = RGCNEncoder(
            num_node_types=NUM_NODE_TYPES,
            num_edge_types=NUM_EDGE_TYPES,
            node_embed_dim=8,
            hidden_dim=16,
            out_dim=16,
        )
        graphs = [make_dummy_heterodata(N=8) for _ in range(3)]
        batched = Batch.from_data_list(graphs)
        batch_vec = batched["node"].batch
        out = rgcn(batched, batch_vec)
        assert out.shape == (3, 16)

    def test_no_edges_does_not_crash(self):
        from src.model.rgcn import RGCNEncoder
        from src.graph.schema import NUM_NODE_TYPES, NUM_EDGE_TYPES

        rgcn = RGCNEncoder(
            num_node_types=NUM_NODE_TYPES,
            num_edge_types=NUM_EDGE_TYPES,
            node_embed_dim=8,
            hidden_dim=16,
            out_dim=16,
        )
        data = HeteroData()
        data["node"].x = torch.randint(0, 40, (5,))
        data["node"].attr = torch.rand(5, 3)
        for rel in EDGE_TYPES:
            data["node", rel, "node"].edge_index = torch.zeros((2, 0), dtype=torch.long)

        batch = torch.zeros(5, dtype=torch.long)
        out = rgcn(data, batch)
        assert out.shape == (1, 16)


class TestFeatureFusion:
    def test_output_shapes(self):
        fusion = FeatureFusion(
            encoder_proj_dim=16,
            rgcn_out_dim=8,
            tabular_input_dim=4,
            tabular_proj_dim=6,
        )
        B = 3
        enc = torch.randn(B, 16)
        graph = torch.randn(B, 8)
        tab = torch.randn(B, 4)

        fused, fused_t3 = fusion(enc, graph, tabular=tab)
        assert fused.shape == (B, 24)       # 16 + 8
        assert fused_t3.shape == (B, 30)    # 16 + 8 + 6

    def test_no_tabular_pads_zeros(self):
        fusion = FeatureFusion(
            encoder_proj_dim=16,
            rgcn_out_dim=8,
            tabular_input_dim=4,
            tabular_proj_dim=6,
        )
        B = 2
        enc = torch.randn(B, 16)
        graph = torch.randn(B, 8)

        fused, fused_t3 = fusion(enc, graph, tabular=None)
        assert fused.shape == (B, 24)
        assert fused_t3.shape == (B, 30)
        # Last 6 dims of fused_t3 should be zeros
        assert fused_t3[:, 24:].abs().sum() == 0


class TestTaskHeads:
    def test_output_shapes(self):
        heads = TaskHeads(
            fused_dim=24,
            t3_input_dim=30,
            head_hidden=16,
            dropout=0.0,
            t1_classes=10,
            t2_classes=2,
            t3_classes=8,
        )
        B = 4
        fused = torch.randn(B, 24)
        fused_t3 = torch.randn(B, 30)
        t1, t2, t3 = heads(fused, fused_t3)
        assert t1.shape == (B, 10)
        assert t2.shape == (B, 2)
        assert t3.shape == (B, 8)

    def test_gradients_flow(self):
        heads = TaskHeads(fused_dim=24, t3_input_dim=30, head_hidden=16, dropout=0.0)
        fused = torch.randn(4, 24, requires_grad=True)
        fused_t3 = torch.randn(4, 30, requires_grad=True)
        t1, t2, t3 = heads(fused, fused_t3)
        loss = t1.sum() + t2.sum() + t3.sum()
        loss.backward()
        assert fused.grad is not None
        assert fused_t3.grad is not None


class TestDetectorConfig:
    def test_from_config_file(self):
        """Verify config YAML → DetectorConfig parsing without downloading weights."""
        import yaml, tempfile, os
        from unittest.mock import patch, MagicMock

        cfg = {
            "model": {
                "encoder_name": "microsoft/codebert-base",
                "encoder_hidden_dim": 768,
                "encoder_proj_dim": 64,
                "lora_r": 4,
                "lora_alpha": 8,
                "lora_dropout": 0.1,
                "quantization": "none",
                "max_seq_len": 512,
            },
            "graph": {
                "edge_types": ["ast_child", "control_flow", "data_flow"],
                "node_embed_dim": 8,
                "rgcn_hidden_dim": 16,
                "rgcn_num_layers": 1,
            },
            "fusion": {"tabular_input_dim": 4, "tabular_proj_dim": 4},
            "heads": {
                "head_hidden_dim": 8,
                "dropout": 0.0,
                "t1_num_classes": 10,
                "t2_num_classes": 2,
                "t3_num_classes": 8,
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        from src.model.detector import DetectorConfig
        try:
            # Test config parsing only — mock SLMEncoder to avoid network calls
            with patch("src.model.detector.SLMEncoder") as mock_enc:
                mock_enc.return_value = MagicMock()
                mock_enc.return_value.proj_dim = 64
                from src.model.detector import SCDetector
                model = SCDetector.from_config_file(tmp)
                assert model.cfg.encoder_proj_dim == 64
                assert model.cfg.t1_classes == 10
                assert model.cfg.t2_classes == 2
                assert model.cfg.t3_classes == 8
                assert model.cfg.quantization == "none"
        finally:
            os.unlink(tmp)
