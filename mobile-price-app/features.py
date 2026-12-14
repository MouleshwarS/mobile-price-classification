import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PRICE_RANGE_NAMES = {
    0: "0 — Low Cost",
    1: "1 — Medium Cost",
    2: "2 — High Cost",
    3: "3 — Very High Cost",
}

BINARY_FEATURES = [
    "blue",
    "dual_sim",
    "four_g",
    "three_g",
    "touch_screen",
    "wifi",
]

RAW_COLUMNS = [
    "battery_power",
    "blue",
    "clock_speed",
    "dual_sim",
    "fc",
    "four_g",
    "int_memory",
    "m_dep",
    "mobile_wt",
    "n_cores",
    "pc",
    "px_height",
    "px_width",
    "ram",
    "sc_h",
    "sc_w",
    "talk_time",
    "three_g",
    "touch_screen",
    "wifi",
]


def add_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    X_new = df_in.copy()

    # 1. Display resolution & physical screen dimensions
    X_new["Total_Pixels"] = X_new["px_width"] * X_new["px_height"]
    X_new["Pixel_Diagonal"] = np.hypot(X_new["px_width"], X_new["px_height"])
    X_new["Screen_Area_cm2"] = X_new["sc_h"] * X_new["sc_w"]
    X_new["Screen_Diagonal_cm"] = np.hypot(X_new["sc_h"], X_new["sc_w"])

    # 2. Approximate pixel density (PPI) & display aspect ratio
    screen_diag_in = X_new["Screen_Diagonal_cm"] / 2.54
    X_new["Approx_PPI"] = X_new["Pixel_Diagonal"] / (screen_diag_in + 1e-5)
    X_new["Pixel_Aspect_Ratio"] = X_new["px_width"] / (X_new["px_height"] + 1e-5)

    # 3. Hardware, battery, & camera aggregations
    X_new["Total_Camera_MP"] = X_new["fc"] + X_new["pc"]
    X_new["RAM_Per_Core"] = X_new["ram"] / (X_new["n_cores"] + 1e-5)
    X_new["Battery_Per_Gram"] = X_new["battery_power"] / (X_new["mobile_wt"] + 1e-5)

    # 4. Total wireless & hardware feature count
    X_new["Connectivity_Score"] = (
        X_new["blue"]
        + X_new["dual_sim"]
        + X_new["four_g"]
        + X_new["three_g"]
        + X_new["touch_screen"]
        + X_new["wifi"]
    )
    return X_new


class LinearResidualMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 30,
        num_classes: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.linear_skip = nn.Linear(input_dim, num_classes)
        self.residual_branch = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.residual_output = nn.Linear(32, num_classes)

        nn.init.zeros_(self.residual_output.weight)
        nn.init.zeros_(self.residual_output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_skip(x) + self.residual_output(self.residual_branch(x))