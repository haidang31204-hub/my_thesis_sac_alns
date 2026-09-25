# --- START OF FILE config.py ---
import numpy as np
import os

# --- PATH SETTINGS ---
DATA_PATH = "data"
if not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH)

MC_FILENAME = os.path.join(DATA_PATH, "MC_alpha_samples.csv")

# --- PROBLEM SETTINGS ---
SEED = 3
T = 8               # Number of time periods
N_PRODUCTS = 3      # Number of product types (Products are 0, 1, 2...)
NUM_SCENARIOS = 200 # Number of scenarios
FIXED_PARAMS = False

# --- CONSTRAINT SETTINGS ---
F = 0.0             # Disassembly operation time factor
K = 100000          # Big-M for setup constraint (Max production capacity theoretical)
MAX_CAPACITY_Z = 300 # Limit for Z variable
MAX_INVENTORY = 500

# --- ALNS / PPO SETTINGS (Placeholder for future) ---
N_ITERATIONS = 1000
PU = 5 # Penalty for unsatisfied constraints (if using soft constraints)

# --- DATA GENERATION ---
if SEED is not None:
    np.random.seed(SEED)

def load_parameters():
    """
    Hàm này đóng gói việc sinh dữ liệu để đảm bảo tính nhất quán
    khi gọi ở các module khác nhau.
    """
    # Initialize dictionaries/arrays
    params = {}
    
    # Range of products and periods
    products = list(range(N_PRODUCTS))
    periods = list(range(1, T + 1))
    
    if FIXED_PARAMS:
        params['C'] = np.array([300 for _ in periods])      # Capacity per period (Index 0 is period 1)
        params['s'] = np.array([500 for _ in periods])      # Setup cost
        params['u'] = np.array([20 for _ in periods])       # Overtime cost
        
        params['R'] = np.array([np.random.randint(1, 4) for _ in products]) # Yield
        params['h'] = np.array([20 for _ in products])      # Holding cost
        params['b'] = np.array([40 for _ in products])      # Backlog cost
        params['I0'] = np.array([500 for _ in products])    # Initial Inventory
        
        # Demand D[(i, t)] transform to matrix [N, T]
        D_matrix = np.zeros((N_PRODUCTS, T))
        for i in products:
            for t_idx, t in enumerate(periods):
                D_matrix[i, t_idx] = 300
        params['D'] = D_matrix
        
    else:
        # Random Parameters
        params['C'] = np.array([300 for _ in periods])
        params['s'] = np.array([500 for _ in periods])
        params['u'] = np.array([30 for _ in periods])
        
        params['R'] = np.array([np.random.randint(1, 4) for _ in products])
        params['h'] = np.array([10 for _ in products])
        params['b'] = np.array([100 for _ in products])
        params['I0'] = np.array([np.random.randint(100, 200) for _ in products])
        
        D_matrix = np.zeros((N_PRODUCTS, T))
        for i in products:
            for t_idx, t in enumerate(periods):
                D_matrix[i, t_idx] = np.random.randint(150, 500)
        params['D'] = D_matrix

    # Lead times
    L_min = np.array([np.random.randint(1, 3) for _ in products])
    L_max = np.array([int(L_min[i] + np.random.randint(2, 3)) for i in products])
    params['L_min'] = L_min
    params['L_max'] = L_max

    return params, products, periods