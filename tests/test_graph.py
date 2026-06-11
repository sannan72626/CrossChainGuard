"""Unit tests for graph extraction and building — no GPU or Slither required."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch

from src.graph.schema import (
    NODE_TYPES, NUM_NODE_TYPES, NUM_EDGE_TYPES,
    solidity_node_to_idx, rust_node_to_idx, node_type_to_idx, EDGE_TYPE_TO_IDX,
)
from src.graph.pruner import TFIDFPruner
from src.graph.extractor_evm import EVMExtractor
from src.graph.extractor_solana import SolanaExtractor, SolanaOnChainFeatures
from src.graph.builder import build_hetero_graph, GraphPipeline


SAMPLE_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract Reentrancy {
    mapping(address => uint256) public balances;

    function deposit() external payable {
        balances[msg.sender] += msg.value;
    }

    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount);
        (bool ok,) = msg.sender.call{value: amount}("");
        require(ok);
        balances[msg.sender] -= amount;
    }
}
"""

SAMPLE_RUST = """
use anchor_lang::prelude::*;

#[program]
pub mod token_program {
    use super::*;

    pub fn transfer(ctx: Context<Transfer>, amount: u64) -> Result<()> {
        let from = &mut ctx.accounts.from;
        require!(from.balance >= amount, ErrorCode::InsufficientFunds);
        from.balance -= amount;
        ctx.accounts.to.balance += amount;
        Ok(())
    }
}
"""


class TestSchema:
    def test_node_types_count(self):
        assert NUM_NODE_TYPES == len(NODE_TYPES)
        assert NUM_NODE_TYPES > 0

    def test_unk_is_zero(self):
        assert NODE_TYPES[0] == "UNK"
        assert node_type_to_idx("UNK") == 0
        assert node_type_to_idx("nonexistent_xyz") == 0

    def test_solidity_mapping(self):
        idx = solidity_node_to_idx("FunctionDefinition")
        assert idx == node_type_to_idx("FunctionDef")
        assert idx != 0

    def test_rust_mapping(self):
        idx = rust_node_to_idx("ItemFn")
        assert idx == node_type_to_idx("FunctionDef")
        assert idx != 0

    def test_edge_types(self):
        assert NUM_EDGE_TYPES == 3
        assert "ast_child" in EDGE_TYPE_TO_IDX
        assert "control_flow" in EDGE_TYPE_TO_IDX
        assert "data_flow" in EDGE_TYPE_TO_IDX


class TestEVMExtractor:
    def setup_method(self):
        self.extractor = EVMExtractor()

    def test_fallback_on_simple_contract(self):
        graph = self.extractor._extract_fallback(SAMPLE_SOL, "eth")
        assert graph.num_nodes > 0
        assert len(graph.node_type_indices) == graph.num_nodes
        assert len(graph.node_attrs) == graph.num_nodes

    def test_all_type_indices_valid(self):
        graph = self.extractor._extract_fallback(SAMPLE_SOL, "eth")
        for idx in graph.node_type_indices:
            assert 0 <= idx < NUM_NODE_TYPES

    def test_chain_stored(self):
        graph = self.extractor._extract_fallback(SAMPLE_SOL, "bsc")
        assert graph.chain == "bsc"

    def test_empty_contract(self):
        graph = self.extractor._extract_fallback("pragma solidity ^0.8.0;", "eth")
        assert graph.num_nodes >= 1  # at least root node

    def test_extract_dispatches_fallback_when_slither_unavailable(self):
        # Even if Slither isn't installed, extract() must return a valid graph
        graph = self.extractor.extract(SAMPLE_SOL, "eth")
        assert graph.num_nodes >= 1


class TestSolanaExtractor:
    def setup_method(self):
        self.extractor = SolanaExtractor()

    def test_fallback_extracts_functions(self):
        graph = self.extractor._extract_fallback(SAMPLE_RUST)
        assert graph.num_nodes > 0
        assert graph.chain == "solana"

    def test_onchain_features_shape(self):
        features = SolanaOnChainFeatures()
        lst = features.to_list()
        assert len(lst) == 16

    def test_onchain_features_from_metadata(self):
        meta = {
            "mint_authority": None,  # revoked
            "freeze_authority": "somekey",  # not revoked
            "lp_info": {"locked": True, "lock_duration_days": 180},
            "trades": {"buy_volume": 100, "sell_volume": 50},
            "holders": {"top_pct": 0.05, "count": 500},
            "creator": {"sold": False},
            "failed_sells": 0,
        }
        f = self.extractor.extract_onchain_features(meta)
        assert f.mint_authority_revoked == 1.0
        assert f.freeze_authority_revoked == 0.0
        assert f.lp_locked == 1.0
        assert abs(f.lp_lock_duration_norm - 180 / 365.0) < 0.01
        lst = f.to_list()
        assert len(lst) == 16
        assert all(0.0 <= v <= 5.0 for v in lst)  # all normalised


class TestTFIDFPruner:
    def test_fit_and_score(self):
        seqs = [[1, 2, 3], [1, 1, 4], [2, 3, 5]]
        pruner = TFIDFPruner(max_nodes=2)
        pruner.fit(seqs)
        assert pruner._fitted

    def test_no_prune_below_max(self):
        from src.graph.builder import build_hetero_graph
        extractor = EVMExtractor()
        raw = extractor._extract_fallback(SAMPLE_SOL, "eth")
        graph = build_hetero_graph(raw)
        N = graph["node"].x.size(0)

        pruner = TFIDFPruner(max_nodes=N + 100)
        pruner.fit([raw.node_type_indices])
        pruned = pruner.prune(graph, raw.node_type_indices)
        assert pruned["node"].x.size(0) == N

    def test_prune_reduces_nodes(self):
        extractor = EVMExtractor()
        raw = extractor._extract_fallback(SAMPLE_SOL * 10, "eth")  # bigger contract
        graph = build_hetero_graph(raw)
        N = graph["node"].x.size(0)

        if N <= 3:
            pytest.skip("Contract too small to prune")

        pruner = TFIDFPruner(max_nodes=3)
        pruner.fit([raw.node_type_indices])
        pruned = pruner.prune(graph, raw.node_type_indices)
        assert pruned["node"].x.size(0) == 3

    def test_state_dict_roundtrip(self):
        pruner = TFIDFPruner(max_nodes=5)
        pruner.fit([[1, 2, 3], [4, 5, 1]])
        sd = pruner.state_dict()
        pruner2 = TFIDFPruner()
        pruner2.load_state_dict(sd)
        assert pruner2.max_nodes == 5
        assert pruner2._fitted


class TestGraphBuilder:
    def test_heterodata_structure(self):
        extractor = EVMExtractor()
        raw = extractor._extract_fallback(SAMPLE_SOL, "eth")
        data = build_hetero_graph(raw)

        assert "node" in data.node_types
        assert data["node"].x.dtype == torch.long
        assert data["node"].attr.dtype == torch.float
        assert data["node"].attr.shape[1] == 3

    def test_edge_types_present(self):
        from src.graph.schema import EDGE_TYPES
        extractor = EVMExtractor()
        raw = extractor._extract_fallback(SAMPLE_SOL, "eth")
        data = build_hetero_graph(raw)
        for rel in EDGE_TYPES:
            key = ("node", rel, "node")
            assert key in data.edge_types

    def test_pipeline_evm(self):
        pipeline = GraphPipeline()
        data = pipeline(SAMPLE_SOL, "eth")
        assert data["node"].x.size(0) >= 1

    def test_pipeline_solana(self):
        pipeline = GraphPipeline()
        data = pipeline(SAMPLE_RUST, "solana")
        assert data["node"].x.size(0) >= 1
