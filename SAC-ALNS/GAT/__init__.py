"""
Package GAT cho GAT-DSAC-ALNS.

Phase A (pretraining):  python -m GAT.collect  ->  python -m GAT.pretrain
Phase B (DSAC):         from GAT import load_frozen_encoder
"""
from .schema import SCHEMA_ID, NODE_DIM, EDGE_DIM
# The routing contract lives in alns.vrp; re-exported for convenience
from alns.vrp.routing import evaluate_schedule, validate_complete, objective, objective_parts
from alns.vrp.actions import ActionRegistry, OperatorBridge
from .graph_builder import GraphBuilder
from .normalization import FeatureNormalizer
from .model import RoutingGATEncoder
from .heads import AuxHeads
from .checkpoint import (
    load_frozen_encoder, FrozenGraphEncoder, assert_encoder_excluded,
)
