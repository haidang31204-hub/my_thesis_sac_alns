"""
Package GAT cho GAT-DSAC-ALNS.

Giai đoạn A (pretrain):  python -m GAT.collect  ->  python -m GAT.pretrain
Giai đoạn B (DSAC):      from GAT import load_frozen_encoder
"""
from .schema import SCHEMA_ID, NODE_DIM, EDGE_DIM
# Routing contract nằm trong alns.vrp; re-export để tiện dùng
from alns.vrp.routing import evaluate_schedule, validate_complete, objective, objective_parts
from alns.vrp.actions import ActionRegistry, OperatorBridge
from .graph_builder import GraphBuilder
from .normalization import FeatureNormalizer
from .model import RoutingGATEncoder
from .heads import AuxHeads
from .checkpoint import (
    load_frozen_encoder, FrozenGraphEncoder, assert_encoder_excluded,
)
