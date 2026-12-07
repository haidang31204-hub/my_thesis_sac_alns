from .solution import CvrptwState
from .destroyopt import (
    create_random_customer_removal_operator,
    create_random_route_removal_operator,
    create_related_removal_operator,
    create_string_removal_operator,
    create_worst_removal_operator,
    create_sequence_removal_operator,
)
from .repairopt import (
    create_greedy_repair_operator,
    create_criticality_repair_operator,
    create_regret_repair_operator,
)
from .initial import clarke_wright_tw

# Routing contract (dùng chung cho ALNS, GAT, DSAC)
from .routing import (
    evaluate_schedule, validate_complete, objective, objective_parts, sa_accept, count_splits,
)
from .actions import ActionRegistry, OperatorBridge, DESTROY_FACTORIES, REPAIR_FACTORIES
from .instances import load_instance_dir, generate_instances, make_split, load_or_create_instances
from .contract import load_config, merge_contract
