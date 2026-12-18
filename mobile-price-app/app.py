import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib import colormaps
import seaborn as sns

sns.set_style("whitegrid")
import torch

import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

from features import (
    PRICE_RANGE_NAMES,
    RAW_COLUMNS,
    add_domain_features,
    LinearResidualMLP,
)


# --- Loading the required files ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
preprocessor = joblib.load("preprocessor.joblib")

model = LinearResidualMLP(input_dim=30, num_classes=4, dropout=0.2).to(device)
model.load_state_dict(
    torch.load("residual_mlp_mobile_price.pth", map_location=device, weights_only=True)
)
model.eval()

PAGE_SIZE = 50


def build_raw_dataframe(
    battery_power,
    blue,
    clock_speed,
    dual_sim,
    fc,
    four_g,
    int_memory,
    m_dep,
    mobile_wt,
    n_cores,
    pc,
    px_height,
    px_width,
    ram,
    sc_h,
    sc_w,
    talk_time,
    three_g,
    touch_screen,
    wifi,
) -> pd.DataFrame:
    row = {
        "battery_power": battery_power,
        "blue": int(blue),
        "clock_speed": clock_speed,
        "dual_sim": int(dual_sim),
        "fc": fc,
        "four_g": int(four_g),
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": int(three_g),
        "touch_screen": int(touch_screen),
        "wifi": int(wifi),
    }
    return pd.DataFrame([row], columns=RAW_COLUMNS)


def predict_single_device(
    battery_power,
    blue,
    clock_speed,
    dual_sim,
    fc,
    four_g,
    int_memory,
    m_dep,
    mobile_wt,
    n_cores,
    pc,
    px_height,
    px_width,
    ram,
    sc_h,
    sc_w,
    talk_time,
    three_g,
    touch_screen,
    wifi,
):
    df_raw = build_raw_dataframe(
        battery_power,
        blue,
        clock_speed,
        dual_sim,
        fc,
        four_g,
        int_memory,
        m_dep,
        mobile_wt,
        n_cores,
        pc,
        px_height,
        px_width,
        ram,
        sc_h,
        sc_w,
        talk_time,
        three_g,
        touch_screen,
        wifi,
    )
    df_feat = add_domain_features(df_raw)
    X_proc = preprocessor.transform(df_feat)

    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    prob_dict = {PRICE_RANGE_NAMES[i]: float(probs[i]) for i in range(4)}

    derived_html = f"""
    <div style="
        border: 1px solid var(--border-color-primary);
        border-radius: 10px;
        padding: 14px;
        background: var(--background-fill-secondary);
        margin-top: 6px;
    ">
        <div style="font-weight: 600; font-size: 16px; margin-bottom: 10px; color: var(--body-text-color);">
            Derived Hardware & Display Metrics
        </div>
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;">
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Total Display Resolution</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Total_Pixels'].iloc[0] / 1e6:.2f} MP <span style="font-size: 13px; font-weight: 400; color: var(--body-text-color-subdued);">({int(px_width)}×{int(px_height)})</span></div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Approx. Pixel Density</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Approx_PPI'].iloc[0]:.0f} PPI</div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">RAM per CPU Core</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['RAM_Per_Core'].iloc[0]:.0f} MB / core</div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Battery Energy Density</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Battery_Per_Gram'].iloc[0]:.2f} mAh / g</div>
            </div>
            <div style="grid-column: span 2; padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Combined Camera & Connectivity</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{int(df_feat['Total_Camera_MP'].iloc[0])} MP Total Camera &nbsp;|&nbsp; {int(df_feat['Connectivity_Score'].iloc[0])} / 6 Wireless & UI Features</div>
            </div>
        </div>
    </div>
    """
    return prob_dict, derived_html


def plot_ram_sensitivity(
    battery_power,
    blue,
    clock_speed,
    dual_sim,
    fc,
    four_g,
    int_memory,
    m_dep,
    mobile_wt,
    n_cores,
    pc,
    px_height,
    px_width,
    ram,
    sc_h,
    sc_w,
    talk_time,
    three_g,
    touch_screen,
    wifi,
):
    base_df = build_raw_dataframe(
        battery_power,
        blue,
        clock_speed,
        dual_sim,
        fc,
        four_g,
        int_memory,
        m_dep,
        mobile_wt,
        n_cores,
        pc,
        px_height,
        px_width,
        ram,
        sc_h,
        sc_w,
        talk_time,
        three_g,
        touch_screen,
        wifi,
    )
    ram_grid = np.linspace(256, 16384, 120)
    sweep_df = pd.concat([base_df] * len(ram_grid), ignore_index=True)
    sweep_df["ram"] = ram_grid

    sweep_feat = add_domain_features(sweep_df)
    X_proc = preprocessor.transform(sweep_feat)

    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    fig = Figure(figsize=(12, 5))
    ax = fig.add_subplot(111)
    palette = colormaps["viridis"](np.linspace(0.15, 0.88, 4))
    for i in range(4):
        ax.plot(
            ram_grid,
            probs[:, i] * 100,
            label=PRICE_RANGE_NAMES[i],
            linewidth=2.4,
            color=palette[i],
        )

    ax.axvline(
        ram,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Current RAM ({int(ram)} MB)",
    )
    ax.set_title(
        "Hardware Scaling: Predicted Price Tier Probability vs. RAM Capacity",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("RAM Capacity (MB)", fontsize=12)
    ax.set_ylabel("Predicted Probability (%)", fontsize=12)
    ax.set_ylim(-2, 104)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.tight_layout()
    return fig


def get_page_slice(df_preview: pd.DataFrame | None, page_idx: int):
    if df_preview is None or len(df_preview) == 0:
        return (
            pd.DataFrame(),
            0,
            "<div style='text-align:center; padding-top:6px;'><b>Showing 0 predictions</b></div>",
            gr.update(interactive=False),
            gr.update(interactive=False),
        )

    total_rows = len(df_preview)
    total_pages = max(1, (total_rows + PAGE_SIZE - 1) // PAGE_SIZE)
    page_idx = max(0, min(page_idx, total_pages - 1))

    start = page_idx * PAGE_SIZE
    end = min(start + PAGE_SIZE, total_rows)
    page_df = df_preview.iloc[start:end]

    status = (
        f"<div style='text-align:center; padding-top:6px;'>"
        f"Showing <b>{start + 1:,}–{end:,}</b> of <b>{total_rows:,}</b> predictions "
        f"&nbsp;|&nbsp; Page <b>{page_idx + 1}</b> / <b>{total_pages}</b>"
        f"</div>"
    )
    return (
        page_df,
        page_idx,
        status,
        gr.update(interactive=page_idx > 0),
        gr.update(interactive=page_idx < total_pages - 1),
    )


def go_prev_page(df_preview: pd.DataFrame | None, page_idx: int):
    return get_page_slice(df_preview, page_idx - 1)


def go_next_page(df_preview: pd.DataFrame | None, page_idx: int):
    return get_page_slice(df_preview, page_idx + 1)


def predict_batch_csv(csv_file):
    if csv_file is None:
        raise gr.Error("Please upload a CSV file first.")

    df_in = pd.read_csv(csv_file.name)
    missing_cols = [c for c in RAW_COLUMNS if c not in df_in.columns]
    if missing_cols:
        raise gr.Error(
            f"Missing required columns: {missing_cols[:5]} (total {len(missing_cols)} missing)"
        )
    if len(df_in) == 0:
        raise gr.Error("The uploaded CSV file is empty.")
    if df_in[RAW_COLUMNS].isna().any().any():
        raise gr.Error(
            "The uploaded CSV contains missing (NaN) values. Please clean or impute them first."
        )

    df_feat = add_domain_features(df_in[RAW_COLUMNS])
    X_proc = preprocessor.transform(df_feat)

    preds_all, confs_all = [], []
    batch_size = 1024
    with torch.no_grad():
        for start in range(0, len(X_proc), batch_size):
            batch_t = torch.tensor(
                X_proc[start : start + batch_size], dtype=torch.float32, device=device
            )
            probs = torch.softmax(model(batch_t), dim=1)
            confs, preds = probs.max(dim=1)
            preds_all.append(preds.cpu().numpy())
            confs_all.append(confs.cpu().numpy())

    pred_classes = np.concatenate(preds_all)
    top_confs = np.concatenate(confs_all)

    # Drop any dummy 'price_range' column from test.csv before appending predictions
    df_out = df_in.drop(columns=["price_range"], errors="ignore").copy()
    df_out["price_range"] = pred_classes
    df_out["Predicted_Tier"] = [PRICE_RANGE_NAMES[c] for c in pred_classes]
    df_out["Confidence"] = np.round(top_confs.astype(np.float64), 4)

    # Summary distribution plot
    counts = pd.Series(pred_classes).value_counts().reindex(range(4), fill_value=0)
    counts_values = counts.to_numpy(dtype=np.int64)
    labels = [PRICE_RANGE_NAMES[i] for i in range(4)]

    fig = Figure(figsize=(9, 4.2))
    ax = fig.add_subplot(111)
    bars = ax.barh(labels[::-1], counts_values[::-1], color="#4f46e5", alpha=0.88)
    ax.set_title(
        f"Predicted Price Tier Distribution ({len(df_out):,} Devices)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Number of Devices")
    ax.grid(axis="x", alpha=0.3)
    max_count = max(counts_values) if len(counts_values) > 0 else 1
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + max_count * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w):,}",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()

    out_path = os.path.join(tempfile.gettempdir(), "test_predictions.csv")
    df_out.to_csv(out_path, index=False)

    preview_cols = (["id"] if "id" in df_out.columns else []) + [
        "ram",
        "battery_power",
        "px_width",
        "px_height",
        "price_range",
        "Predicted_Tier",
        "Confidence",
    ]
    df_preview = df_out[preview_cols].reset_index(drop=True)
    page_df, page_idx, status, prev_upd, next_upd = get_page_slice(df_preview, 0)

    return fig, out_path, df_preview, page_idx, page_df, status, prev_upd, next_upd


# --- Device Presets (Modernized Specs Calibrated to Model Decision Boundaries) ---
EXAMPLES = [
    # 0: Low Cost (Modern entry-level: 4G, octa-core, HD+ display, 1 GB RAM / 32 GB)
    [1800, True, 1.8, True, 5, True, 32, 0.8, 192, 8, 13, 720, 1600, 1024, 16, 7, 14, True, True, True],
    # 1: Medium Cost (Modern budget: 4G, 2.0 GHz octa-core, FHD+ display, 2 GB RAM / 64 GB)
    [2400, True, 2.0, True, 8, True, 64, 0.8, 188, 8, 16, 1080, 1920, 2048, 16, 7, 16, True, True, True],
    # 2: High Cost (Upper mid-range: 2.4 GHz octa-core, FHD+ display, 3 GB RAM / 64 GB)
    [3200, True, 2.4, True, 16, True, 64, 0.7, 182, 8, 20, 1080, 1980, 3072, 16, 7, 18, True, True, True],
    # 3: Very High Cost (Flagship: 3.0 GHz octa-core, QHD+ display, 8 GB RAM, 5000 mAh battery)
    [5000, True, 3.0, True, 20, True, 64, 0.7, 195, 8, 20, 1440, 2000, 8192, 17, 8, 20, True, True, True],
]


# --- Gradio Interface ---
with gr.Blocks(title="Mobile Price Tier Predictor") as demo:
    gr.Markdown(
        """
        # Mobile Price Tier Predictor
        Powered by a **Linear Residual MLP** trained on hardware, display resolution, battery, and connectivity telemetry (4 market price tiers).
        """
    )

    with gr.Tabs():
        # TAB 1: Interactive Single-Device Simulator
        with gr.Tab("1. Single-Device Spec Simulator"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("### Core Compute & Memory")
                    with gr.Row():
                        ram = gr.Slider(256, 16384, value=4096, step=32, label="RAM (MB)")
                        int_memory = gr.Slider(32, 512, value=128, step=2, label="Internal Storage (GB)")
                        n_cores = gr.Slider(1, 8, value=4, step=1, label="CPU Cores")
                        clock_speed = gr.Slider(0.5, 4.0, value=1.8, step=0.1, label="Clock Speed (GHz)")

                    gr.Markdown("### Display & Camera Optics")
                    with gr.Row():
                        px_width = gr.Slider(1080, 3120, value=1680, step=10, label="Pixel Width")
                        px_height = gr.Slider(720, 1440, value=840, step=10, label="Pixel Height")
                        sc_h = gr.Slider(5, 19, value=13, step=1, label="Screen Height (cm)")
                        sc_w = gr.Slider(0, 18, value=7, step=1, label="Screen Width (cm)")

                    with gr.Row():
                        pc = gr.Slider(8, 108, value=32, step=1, label="Primary Camera (MP)")
                        fc = gr.Slider(4, 32, value=8, step=1, label="Front Camera (MP)")

                    gr.Markdown("### Battery, Chassis & Connectivity")
                    with gr.Row():
                        battery_power = gr.Slider(500, 5000, value=2500, step=10, label="Battery (mAh)")
                        talk_time = gr.Slider(2, 20, value=12, step=1, label="Talk Time (hrs)")
                        mobile_wt = gr.Slider(80, 200, value=142, step=1, label="Weight (g)")
                        m_dep = gr.Slider(0.1, 1.0, value=0.5, step=0.1, label="Depth (cm)")

                    with gr.Row():
                        blue = gr.Checkbox(value=True, label="Bluetooth")
                        dual_sim = gr.Checkbox(value=True, label="Dual SIM")
                        three_g = gr.Checkbox(value=True, label="3G")
                        four_g = gr.Checkbox(value=True, label="4G LTE")
                        touch_screen = gr.Checkbox(value=True, label="Touch Screen")
                        wifi = gr.Checkbox(value=True, label="Wi-Fi")

                    predict_btn = gr.Button("Predict Price Tier", variant="primary")

                with gr.Column(scale=2):
                    gr.Markdown("### Predicted Price Tier Probabilities")
                    label_out = gr.Label(num_top_classes=4, label="Price Range Confidence")
                    derived_out = gr.HTML()

            inputs_list = [
                battery_power,
                blue,
                clock_speed,
                dual_sim,
                fc,
                four_g,
                int_memory,
                m_dep,
                mobile_wt,
                n_cores,
                pc,
                px_height,
                px_width,
                ram,
                sc_h,
                sc_w,
                talk_time,
                three_g,
                touch_screen,
                wifi,
            ]

            gr.Examples(
                examples=EXAMPLES,
                inputs=inputs_list,
                label="One-Click Market Tier Presets (Click any row to load hardware profile)",
            )

            predict_btn.click(
                fn=predict_single_device,
                inputs=inputs_list,
                outputs=[label_out, derived_out],
            )
            gr.on(
                triggers=[comp.change for comp in inputs_list],
                fn=predict_single_device,
                inputs=inputs_list,
                outputs=[label_out, derived_out],
            )

        # TAB 2: RAM Sensitivity Sweep
        with gr.Tab("2. RAM Sensitivity Curve"):
            gr.Markdown(
                "Sweeps **RAM Capacity** from `256 MB` to `16,384 MB` while holding all other hardware and display specs from **Tab 1** fixed, illustrating how memory drives price tier transitions."
            )
            sweep_btn = gr.Button("Generate RAM Sensitivity Curve", variant="primary")
            sensitivity_plot = gr.Plot(label="Hardware Pricing Sensitivity Profile")

            sweep_btn.click(
                fn=plot_ram_sensitivity,
                inputs=inputs_list,
                outputs=sensitivity_plot,
            )

        # TAB 3: Batch Catalog / test.csv Predictor
        with gr.Tab("3. Batch CSV Predictor (test.csv)"):
            gr.Markdown(
                "Upload `test.csv` (or any 20-feature device catalog CSV) to run batch inference and download `test_predictions.csv`. Any dummy `price_range` column in `test.csv` is automatically replaced."
            )
            with gr.Row():
                csv_input = gr.File(label="Upload Device CSV (.csv)", file_types=[".csv"])
                csv_output = gr.File(label="Download Predictions CSV (test_predictions.csv)")

            batch_btn = gr.Button("Run Batch Inference", variant="primary")
            batch_plot = gr.Plot(label="Catalog Price Tier Distribution")

            batch_df_state = gr.State(value=None)
            batch_page_state = gr.State(value=0)

            with gr.Row():
                prev_page_btn = gr.Button(f"← Previous {PAGE_SIZE}", size="sm", scale=1, interactive=False)
                page_status = gr.Markdown(
                    "<div style='text-align:center; padding-top:6px;'>Run batch inference to view predictions.</div>"
                )
                next_page_btn = gr.Button(f"Next {PAGE_SIZE} →", size="sm", scale=1, interactive=False)

            batch_preview = gr.Dataframe(label="Predictions Preview")

            batch_btn.click(
                fn=predict_batch_csv,
                inputs=csv_input,
                outputs=[
                    batch_plot,
                    csv_output,
                    batch_df_state,
                    batch_page_state,
                    batch_preview,
                    page_status,
                    prev_page_btn,
                    next_page_btn,
                ],
            )
            prev_page_btn.click(
                fn=go_prev_page,
                inputs=[batch_df_state, batch_page_state],
                outputs=[batch_preview, batch_page_state, page_status, prev_page_btn, next_page_btn],
            )
            next_page_btn.click(
                fn=go_next_page,
                inputs=[batch_df_state, batch_page_state],
                outputs=[batch_preview, batch_page_state, page_status, prev_page_btn, next_page_btn],
            )

    # Populate Tab 1 outputs on initial page load
    demo.load(
        fn=predict_single_device,
        inputs=inputs_list,
        outputs=[label_out, derived_out],
    )

tech_theme = Base(
    primary_hue=colors.indigo,
    secondary_hue=colors.cyan,
    neutral_hue=colors.slate,
    text_size=sizes.text_lg,
    font=[
        fonts.GoogleFont("Inter"),
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ],
    font_mono=[
        fonts.GoogleFont("IBM Plex Mono"),
        "ui-monospace",
        "SFMono-Regular",
        "monospace",
    ],
)

if __name__ == "__main__":
    demo.launch(
        theme=tech_theme,
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        pwa=True,
    )
