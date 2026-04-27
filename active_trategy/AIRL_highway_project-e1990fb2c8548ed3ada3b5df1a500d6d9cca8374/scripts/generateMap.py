import json
from pathlib import Path

import numpy as np
from highway_env.road.lane import CircularLane, StraightLane

from intersection_env1 import IntersectionEnv


def _line_type_name(line_type) -> str:
    if line_type is None:
        return "NONE"
    return getattr(line_type, "name", str(line_type))


def _lane_to_dict(_from: str, _to: str, index: int, lane) -> dict:
    data = {
        "id": f"{_from}->{_to}",
        "index": [_from, _to, index],
        "type": type(lane).__name__,
        "width": float(getattr(lane, "width", 0.0)),
        "line_types": [_line_type_name(t) for t in getattr(lane, "line_types", [])],
        "priority": int(getattr(lane, "priority", 0)),
        "speed_limit": float(getattr(lane, "speed_limit", 0.0)),
    }

    if isinstance(lane, StraightLane):
        data.update({
            "start": [float(v) for v in lane.start],
            "end": [float(v) for v in lane.end],
        })
    elif isinstance(lane, CircularLane):
        data.update({
            "center": [float(v) for v in lane.center],
            "radius": float(lane.radius),
            "start_angle": float(np.degrees(lane.start_phase)),
            "end_angle": float(np.degrees(lane.end_phase)),
            "clockwise": bool(lane.clockwise),
        })

    return data


def export_map(json_path: Path) -> None:
    env = IntersectionEnv()
    env.reset()

    lanes = []
    graph = env.road.network.graph
    for _from in sorted(graph.keys()):
        for _to in sorted(graph[_from].keys()):
            lane_list = graph[_from][_to]
            for index, lane in enumerate(lane_list):
                lanes.append(_lane_to_dict(_from, _to, index, lane))

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"lanes": lanes}, f, indent=4, ensure_ascii=False)

    env.close()
    print(f"地图 JSON 文件已生成: {json_path}")
    print(f"共导出车道: {len(lanes)} 条")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    output = project_root / "maps" / "my_left_turn_map.json"
    export_map(output)