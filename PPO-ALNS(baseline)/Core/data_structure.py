# --- START OF FILE data_structure.py ---
import numpy as np
import config as cfg
from MC_sampling import mc_sampling

class CDLSInstance:
    """
    Class này chứa toàn bộ dữ liệu "bất biến" của bài toán.
    Giúp tránh việc truyền hàng đống tham số vào các hàm.
    """
    def __init__(self):
        # 1. Load parameters
        self.params, self.products, self.periods = cfg.load_parameters()
        
        # 2. Load Scenario Matrix (Alpha)
        # Shape: (N, T, T, Scenarios)
        self.alpha = mc_sampling(save_csv=True, auto_load=True)
        
        # Shortcuts for cleaner code
        self.T = cfg.T
        self.N = cfg.N_PRODUCTS
        self.S = cfg.NUM_SCENARIOS
        self.C = self.params['C'] # Capcity
        self.s = self.params['s'] # Setup cost
        self.u = self.params['u'] # Overtime cost
        self.h = self.params['h'] # Holding cost
        self.b = self.params['b'] # Backlog cost
        self.R = self.params['R'] # Yield
        self.I0 = self.params['I0'] # Initial Inventory
        self.D = self.params['D'] # Demand matrix (N, T)

class CDLSSolution:
    """
    Class này đại diện cho một lời giải của bài toán (State).
    Trong ALNS, ta sẽ liên tục tạo ra các object CDLSSolution mới.
    """
    def __init__(self, instance: CDLSInstance, plan_Z=None):
        self.inst = instance
        
        # Decision Variable: Z (Disassembly Quantity)
        # Matrix shape: (T,) vector or (T) list. 
        # Z[t] là lượng tháo dỡ tại kỳ t (index 0)
        if plan_Z is None:
            self.Z = np.zeros(self.inst.T, dtype=int)
        else:
            self.Z = np.array(plan_Z, dtype=int)
            
        # Derived Variables (được tính toán sau khi có Z)
        self.Y = np.zeros(self.inst.T, dtype=int) # Setup (Binary)
        self.O = np.zeros(self.inst.T, dtype=float) # Overtime
        
        # Objective Value
        self.total_cost = float('inf')
        self.is_evaluated = False
        
        # Detailed costs
        self.setup_cost = 0
        self.overtime_cost = 0
        self.holding_cost = 0
        self.backlog_cost = 0

    def evaluate(self):
        """
        Đây là hàm thay thế cho Solver.
        Nó tính toán chi phí dựa trên simulation qua các kịch bản.
        """
        if self.is_evaluated:
            return self.total_cost

        T = self.inst.T
        N = self.inst.N
        S = self.inst.S
        
        # --- 1. Deterministic Costs (Stage 1) ---
        # Tính Y (Setup) và O (Overtime) dựa trên Z
        for t in range(T):
            if self.Z[t] > 0:
                self.Y[t] = 1
            else:
                self.Y[t] = 0
            
            # Overtime logic: F*Z <= C + O  => O >= F*Z - C
            # cfg.F = 0 in code params, but keeping logic generic
            needed_cap = cfg.F * self.Z[t] 
            available_cap = self.inst.C[t]
            self.O[t] = max(0, needed_cap - available_cap)

        self.setup_cost = np.sum(self.inst.s * self.Y)
        self.overtime_cost = np.sum(self.inst.u * self.O)

        # --- 2. Stochastic Costs (Stage 2 - Simulation) ---
        # Cần tính Inventory (H) và Backlog (B) cho từng kịch bản
        # Inventory Balance: I_t = I_{t-1} + Arrivals_t - Demand_t
        
        total_holding = 0
        total_backlog = 0
        
        # Vector hóa tính toán Arrivals:
        # Arrivals[i, t, gamma] = Sum_{tau=0 to t} (Z[tau] * R[i] * alpha[i, tau, t, gamma])
        
        # yield_Z shape: (N, T_tau) -> lượng linh kiện i bung ra tại tau (chưa xét time lag)
        # self.Z shape: (T,)
        # self.inst.R shape: (N,)
        yield_Z = np.outer(self.inst.R, self.Z) # (N, T_tau)
        
        # Tính toán Arrivals cho tất cả sản phẩm, thời gian, kịch bản cùng lúc
        # Sử dụng einsum để nhân và cộng: 
        # yield_Z (i, tau) * alpha (i, tau, t, gamma) -> sum over tau -> arrivals (i, t, gamma)
        arrivals = np.einsum('it,itks->iks', yield_Z, self.inst.alpha)
        
        # Tính Inventory Balance theo thời gian
        # State Inventory: shape (N, Scenarios)
        current_inv = np.tile(self.inst.I0[:, np.newaxis], (1, S)) # Copy I0 cho tất cả scenario
        
        for t in range(T):
            # Demand tại t: shape (N, 1) broadcast to (N, S)
            d_t = self.inst.D[:, t][:, np.newaxis]
            
            # Arr tại t: shape (N, S)
            arr_t = arrivals[:, t, :]
            
            # Balance equation
            net_inventory = current_inv + arr_t - d_t
            
            # Tách thành H (dương) và B (âm)
            H_t = np.maximum(net_inventory, 0)
            B_t = np.maximum(-net_inventory, 0)
            
            # Cập nhật Inventory cho kỳ sau (Backlog được carry over dưới dạng số âm trong net_inv)
            current_inv = net_inventory 
            
            # Tính cost kỳ này (nhân với vector chi phí h và b)
            # Sum over products and scenarios
            # cost = (h*H + b*B) / S
            h_cost_t = np.sum(self.inst.h[:, np.newaxis] * H_t)
            b_cost_t = np.sum(self.inst.b[:, np.newaxis] * B_t)
            
            total_holding += h_cost_t
            total_backlog += b_cost_t

        # Average over scenarios
        self.holding_cost = total_holding / S
        self.backlog_cost = total_backlog / S
        
        # --- 3. Total Cost ---
        self.total_cost = (self.setup_cost + self.overtime_cost + 
                           self.holding_cost + self.backlog_cost)
        
        self.is_evaluated = True
        return self.total_cost

    def copy(self):
        """Tạo bản sao để ALNS thay đổi mà không ảnh hưởng bản gốc"""
        new_sol = CDLSSolution(self.inst, self.Z.copy())
        new_sol.total_cost = self.total_cost
        new_sol.is_evaluated = self.is_evaluated
        return new_sol

    def print_summary(self):
        if not self.is_evaluated:
            self.evaluate()
        print("-" * 30)
        print(f"Solution Summary (Cost: {self.total_cost:,.2f})")
        print(f"Plan Z: {self.Z}")
        print(f"  - Setup Cost:   {self.setup_cost:,.2f}")
        print(f"  - Overtime Cost:{self.overtime_cost:,.2f}")
        print(f"  - Exp Holding:  {self.holding_cost:,.2f}")
        print(f"  - Exp Backlog:  {self.backlog_cost:,.2f}")
        print("-" * 30)

# --- TESTING DATA STRUCTURE ---
if __name__ == "__main__":
    # 1. Init Instance (Load Data & MC Samples)
    instance = CDLSInstance()
    
    # 2. Create a Dummy Solution (e.g., Produce 100 every period)
    initial_Z = [100] * cfg.T
    sol = CDLSSolution(instance, initial_Z)
    
    # 3. Evaluate
    cost = sol.evaluate()
    sol.print_summary()
    
    # Check if calculation is fast?
    import time
    start = time.time()
    for _ in range(100): # Test 100 evaluations
        sol.is_evaluated = False # Force re-calc
        sol.evaluate()
    end = time.time()
    print(f"Time for 100 evals: {end - start:.4f}s")