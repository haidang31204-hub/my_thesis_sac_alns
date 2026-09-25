import pulp as lp
import pandas as pd
from Model import model_solver
from parameters import *

model, Z, Y, O, H, B = model_solver()
print(" Model solved successfully.")

#  Disassembly Decision (Y)
df_Y = pd.DataFrame({
    "Period": list(range(1, T + 1)),
    "Disassembly_Decision(Yt)": [lp.value(Y[t]) for t in range(1, T + 1)]
})

#  Disassembly Quantity (Z)
df_Z = pd.DataFrame({
    "Period": list(range(1, T + 1)),
    "Disassembly_Quantity(Zt)": [lp.value(Z[t]) for t in range(1, T + 1)]
})

# Inventory Level (H)
records_H = []
for i in N:
    for t in range(1, T + 1):
        for gamma in range(1, num_scenarios + 1):
            records_H.append([i, t, gamma, lp.value(H[i][t][gamma])])
df_H = pd.DataFrame(records_H, columns=["Component(i)", "Period(t)", "Scenario(gamma)", "Inventory_Level"])
df_H_mean = df_H.groupby(["Component(i)", "Period(t)"])["Inventory_Level"].mean().reset_index()
#Backlog Level (B)
records_B = []
for i in N:
    for t in range(1, T + 1):
        for gamma in range(1, num_scenarios + 1):
            records_B.append([i, t, gamma, lp.value(B[i][t][gamma])])
df_B = pd.DataFrame(records_B, columns=["Component(i)", "Period(t)", "Scenario(gamma)", "Backlog_Level"])
df_B_mean = df_B.groupby(["Component(i)", "Period(t)"])["Backlog_Level"].mean().reset_index()
# Export to excel
output_file = "results_summary.xlsx"
with pd.ExcelWriter(output_file, engine="xlsxwriter") as writer:
    df_Y.to_excel(writer, sheet_name="Disassembly_Decision", index=False)
    df_Z.to_excel(writer, sheet_name="Disassembly_Quantity", index=False)
    df_H.to_excel(writer, sheet_name="Inventory_Level", index=False)
    df_B.to_excel(writer, sheet_name="Backlog_Level", index=False)
    df_H_mean.to_excel(writer, sheet_name="Inventory_levelmean",index=False)
    df_B_mean.to_excel(writer, sheet_name="Backlog_levelmean",index=False)
    
print(f"Results exported successfully to '{output_file}'")
print(f"Sheets created")
