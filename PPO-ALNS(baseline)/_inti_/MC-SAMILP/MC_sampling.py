# --- START OF FILE MC_sampling.py ---
import numpy as np
import pandas as pd
import os
import config as cfg # Import config mới

def mc_sampling(save_csv=True, auto_load=True, filename=cfg.MC_FILENAME):
    """
    Returns:
        alpha_matrix: Numpy array shape (N_PRODUCTS, T, T, NUM_SCENARIOS)
        Thay vì dictionary lồng nhau, ta dùng ma trận 4 chiều để tính toán vector hóa.
        Indices: [product_idx, tau_idx (production period), t_idx (arrival period), scenario_idx]
        Lưu ý: Index thời gian trong numpy sẽ chạy từ 0 đến T-1 (tương ứng period 1 đến T)
    """
    
    # Kích thước ma trận: N x T x T x Scenarios
    # Lưu ý: cfg.T là số giai đoạn. Matrix index 0 -> T-1.
    
    if auto_load and os.path.exists(filename):
        print(f"Loading alpha_samples from {filename}")
        df = pd.read_csv(filename)
        # Reshape lại từ flat csv
        data = df.to_numpy() # shape (N*T*T, Scenarios)
        # Cần reshape cẩn thận khớp với logic lưu
        # Logic lưu cũ: len(N) * (T+1) * (T+1) -> đây là điểm cần fix vì index cũ có bao gồm số 0 dummy
        
        # Để đơn giản và an toàn, ta sinh lại nếu logic load phức tạp, 
        # hoặc ta tái cấu trúc logic sinh bên dưới để chuẩn index 0.
        pass # Tạm thời fallback xuống sinh mới để đảm bảo index chuẩn cho ALNS
    
    print("Generating new alpha_samples via Monte Carlo sampling...")
    if cfg.SEED is not None:
        np.random.seed(cfg.SEED)

    # Lead time realization L: Shape (N, T, Scenarios)
    # Tương ứng Period 1..T (index 0..T-1)
    params, products, _ = cfg.load_parameters()
    L_min = params['L_min']
    L_max = params['L_max']
    
    L = np.zeros((cfg.N_PRODUCTS, cfg.T, cfg.NUM_SCENARIOS), dtype=int)
    
    for i in range(cfg.N_PRODUCTS):
        # Sinh ngẫu nhiên Leadtime cho từng sản phẩm, từng kỳ, từng kịch bản
        L[i, :, :] = np.random.randint(L_min[i], L_max[i] + 1, size=(cfg.T, cfg.NUM_SCENARIOS))

    # Alpha: (N, T_prod, T_arr, Scenarios)
    # T_prod: tau (thời điểm sản xuất/tháo dỡ)
    # T_arr: t (thời điểm hàng về kho)
    alpha = np.zeros((cfg.N_PRODUCTS, cfg.T, cfg.T, cfg.NUM_SCENARIOS), dtype=np.int8)

    for gamma in range(cfg.NUM_SCENARIOS):
        for i in range(cfg.N_PRODUCTS):
            for tau in range(cfg.T): # tau chạy từ 0 đến T-1
                for t in range(cfg.T): # t chạy từ 0 đến T-1
                    # Logic: Nếu (thời gian hàng về t) - (thời gian sx tau) >= Leadtime thực tế
                    # Lưu ý: trong code cũ t, tau chạy từ 1. Ở đây 0-based index nên logic trừ nhau vẫn đúng.
                    # Ví dụ: sx tại 0 (period 1), L=1 -> về tại 1 (period 2). 1 - 0 >= 1 (True).
                    
                    # Chỉ xét nếu t >= tau (hàng về sau khi sx)
                    if t >= tau: 
                        if (t - tau) >= L[i, tau, gamma]:
                            alpha[i, tau, t, gamma] = 1
                        else:
                            alpha[i, tau, t, gamma] = 0
                    else:
                        alpha[i, tau, t, gamma] = 0

    if save_csv:
        # Flatten để lưu: (N * T * T, Scenarios)
        data_flat = alpha.reshape(cfg.N_PRODUCTS * cfg.T * cfg.T, cfg.NUM_SCENARIOS)
        df = pd.DataFrame(data_flat)
        df.to_csv(filename, index=False)
        print(f"Saved alpha_samples into {filename}")

    return alpha