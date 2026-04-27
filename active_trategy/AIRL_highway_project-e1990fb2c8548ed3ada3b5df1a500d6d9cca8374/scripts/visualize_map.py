import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _arc_points(center, radius, start_deg, end_deg, n=120):
    start = np.deg2rad(start_deg)
    end = np.deg2rad(end_deg)

    # 按最短方向生成角度序列，兼容跨 0° 的情况
    delta = (end - start + np.pi) % (2 * np.pi) - np.pi
    theta = np.linspace(start, start + delta, n)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return x, y


def visualize_map(
    map_json: Path,
    save_path: Path,
    show_lane_id: bool = False,
    show_line_symbols: bool = True,
    show: bool = True,
):
    with map_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    lanes = data.get("lanes", [])
    if not lanes:
        raise ValueError(f"地图文件中未找到 lanes: {map_json}")

    fig, ax = plt.subplots(figsize=(9, 9))

    symbol_map = {
        "NONE": "N",
        "CONTINUOUS": "C",
        "STRIPED": "S",
    }

    for lane in lanes:
        lane_type = lane.get("type")
        line_types = lane.get("line_types", ["NONE", "NONE"])
        lane_symbol = "-".join(symbol_map.get(t, "?") for t in line_types)

        if lane_type == "StraightLane":
            start = lane["start"]
            end = lane["end"]
            ax.plot([start[0], end[0]], [start[1], end[1]], linewidth=2)
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            if show_lane_id:
                ax.text(mx, my, lane.get("id", ""), fontsize=7)
            if show_line_symbols:
                ax.text(mx, my + 0.9, lane_symbol, fontsize=7, color="tab:blue", ha="center")

        elif lane_type == "CircularLane":
            center = lane["center"]
            radius = lane["radius"]
            start_deg = lane["start_angle"]
            end_deg = lane["end_angle"]
            x, y = _arc_points(center, radius, start_deg, end_deg)
            ax.plot(x, y, linewidth=2)
            mid_idx = len(x) // 2
            if show_lane_id:
                ax.text(x[mid_idx], y[mid_idx], lane.get("id", ""), fontsize=7)
            if show_line_symbols:
                ax.text(x[mid_idx], y[mid_idx] + 0.9, lane_symbol, fontsize=7, color="tab:blue", ha="center")

    if show_line_symbols:
        ax.text(
            0.01,
            0.01,
            "Line symbols: N=NONE, C=CONTINUOUS, S=STRIPED",
            transform=ax.transAxes,
            fontsize=9,
            color="tab:blue",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="tab:blue")
        )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_title("Custom Intersection Map Preview")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    # 自动边界
    all_x, all_y = [], []
    for lane in lanes:
        if lane["type"] == "StraightLane":
            all_x.extend([lane["start"][0], lane["end"][0]])
            all_y.extend([lane["start"][1], lane["end"][1]])
        elif lane["type"] == "CircularLane":
            c = lane["center"]
            r = lane["radius"]
            all_x.extend([c[0] - r, c[0] + r])
            all_y.extend([c[1] - r, c[1] + r])

    if all_x and all_y:
        margin = 5
        ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
        ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    print(f"地图预览已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    map_json = project_root / "maps" / "my_left_turn_map.json"
    save_path = project_root / "maps" / "my_left_turn_map_preview.png"
    visualize_map(map_json=map_json, save_path=save_path, show_lane_id=False, show_line_symbols=True, show=True)
