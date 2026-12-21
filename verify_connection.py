"""Parse turbine.scad and plade_design.scad to verify and compile the turbine-to-ski connection."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import tempfile
from pathlib import Path


def _read_scalar(text: str, name: str) -> float:
    match = re.search(rf"(?m)^\s*{re.escape(name)}\s*=\s*([-+]?\d+(?:\.\d+)?)\s*;", text)
    if not match:
        raise ValueError(f"scalar '{name}' not found")
    return float(match.group(1))


def _read_array_2d(text: str, name: str) -> list[list[float]]:
    match = re.search(rf"(?ms)^\s*{re.escape(name)}\s*=\s*\[(.*?)\]\s*;", text)
    if not match:
        raise ValueError(f"array '{name}' not found")
    body = re.sub(r"//[^\n]*", "", match.group(1))
    rows = re.findall(r"\[([^\[\]]+)\]", body)
    return [[float(v.strip()) for v in row.split(",") if v.strip()] for row in rows]


def _smooth_sector_val(u: float, sp: float, sc: float, rp: float, bf: float) -> float:
    sa = sp * (1.0 - rp)
    if u < bf:
        t = 0.5 * (1.0 - math.cos(math.pi * (u / bf)))
        return sp + (sa - sp) * t
    ue = (u - bf) / (1.0 - bf)
    return sa + (sc - sa) * (ue ** 0.85)


def _pipe_arc_pos(s: float, yaw_deg: float, pitch_deg: float, r_arc: float) -> list[float]:
    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    sign_y = 1.0 if yaw_deg > 0 else (-1.0 if yaw_deg < 0 else 0.0)
    sign_p = 1.0 if pitch_deg > 0 else (-1.0 if pitch_deg < 0 else 0.0)
    x_xy = (
        r_arc * s
        if abs(yaw_deg) < 0.1
        else (r_arc / abs(yaw_rad)) * math.sin(math.radians(abs(yaw_deg) * s))
    )
    y_xy = (
        0.0
        if abs(yaw_deg) < 0.1
        else -sign_y * (r_arc / abs(yaw_rad)) * (1.0 - math.cos(math.radians(abs(yaw_deg) * s)))
    )
    z_arc = (
        0.0
        if abs(pitch_deg) < 0.1
        else sign_p * (r_arc / max(abs(pitch_rad), 0.1)) * (1.0 - math.cos(math.radians(abs(pitch_deg) * s)))
    )
    c_half = math.cos(math.radians(pitch_deg * s * 0.5))
    return [x_xy * c_half, y_xy * c_half, z_arc]


def _rot_z(p: list[float], ang_deg: float) -> list[float]:
    c = math.cos(math.radians(ang_deg))
    s = math.sin(math.radians(ang_deg))
    return [p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]]


def load_turbine_params(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    ports = _read_array_2d(text, "outlet_ports")
    lugs = _read_array_2d(text, "technic_pin_grid_coords")
    return {
        "r_imp_max": _read_scalar(text, "impeller_od") / 2.0,
        "conductor_base_gap": _read_scalar(text, "conductor_base_gap"),
        "conductor_expansion": _read_scalar(text, "conductor_expansion"),
        "tongue_blend_deg": _read_scalar(text, "tongue_blend_deg"),
        "impeller_bot_z": _read_scalar(text, "impeller_bot_z"),
        "backplate_z_gap": _read_scalar(text, "backplate_z_gap"),
        "conductor_height": _read_scalar(text, "conductor_height"),
        "wall_thickness": _read_scalar(text, "wall_thickness"),
        "small_outlet_id": _read_scalar(text, "small_outlet_id"),
        "small_outlet_od": _read_scalar(text, "small_outlet_od"),
        "large_outlet_id": _read_scalar(text, "large_outlet_id"),
        "export_port_stub": _read_scalar(text, "export_port_stub"),
        "pipe_bend_radius": _read_scalar(text, "pipe_bend_radius"),
        "nozzle_straight_len": _read_scalar(text, "nozzle_straight_len"),
        "port_weight_M": _read_scalar(text, "port_weight_M"),
        "port_weight_N": _read_scalar(text, "port_weight_N"),
        "technic_pitch": _read_scalar(text, "technic_pitch"),
        "outlet_ports": ports,
        "technic_pin_grid_coords": lugs,
    }


def load_ski_params(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    hole_rows = int(_read_scalar(text, "hole_rows"))
    hole_cols = int(_read_scalar(text, "hole_cols"))
    hole_d = _read_scalar(text, "hole_diameter")
    row_pitch_y = _read_scalar(text, "row_pitch_y")
    margin_y = _read_scalar(text, "margin_y")
    plate_width_x = _read_scalar(text, "plate_width_x")
    plate_length_y = (hole_rows - 1) * row_pitch_y + 2.0 * margin_y
    plate_thickness = _read_scalar(text, "plate_thickness")
    wall_thickness = _read_scalar(text, "wall_thickness")
    channel_aspect_ratio = _read_scalar(text, "channel_aspect_ratio")
    diameter_scale_factor = _read_scalar(text, "diameter_scale_factor")
    intake_height = _read_scalar(text, "intake_height")
    intake_pipe_id = _read_scalar(text, "intake_pipe_id")
    intake_pipe_od = _read_scalar(text, "intake_pipe_od")
    lego_holes = int(_read_scalar(text, "lego_holes"))
    lego_height = _read_scalar(text, "lego_height")
    lego_z_offset = _read_scalar(text, "lego_z_offset")
    lego_bay_index = int(_read_scalar(text, "lego_bay_index"))
    lego_offset_x = _read_scalar(text, "lego_offset_x")

    total_holes = hole_rows * hole_cols
    single_area = Math_pi = math.pi * (hole_d / 2.0) ** 2
    spine_eq_center = diameter_scale_factor * 2.0 * math.sqrt(((total_holes / 2.0) * single_area) / math.pi)
    spine_h_center = spine_eq_center * math.sqrt(channel_aspect_ratio)
    spine_top_outer_z = plate_thickness + 0.15 + spine_h_center + wall_thickness
    intake_top_z = spine_top_outer_z + intake_height

    first_y = margin_y
    last_y = plate_length_y - margin_y
    bay_idx = min(max(0, lego_bay_index), max(0, hole_rows - 2))
    lego_y_front = first_y + (bay_idx + 0.5) * row_pitch_y
    lego_y_back = last_y - (bay_idx + 0.5) * row_pitch_y

    return {
        "plate_width_x": plate_width_x,
        "plate_length_y": plate_length_y,
        "mid_x": plate_width_x / 2.0,
        "mid_y": plate_length_y / 2.0,
        "lego_y_front": lego_y_front,
        "lego_y_back": lego_y_back,
        "lego_y_span": lego_y_back - lego_y_front,
        "lego_holes": lego_holes,
        "lego_offset_x": lego_offset_x,
        "lego_top_z": plate_thickness + lego_height + lego_z_offset,
        "lego_z_offset": lego_z_offset,
        "intake_id": intake_pipe_id,
        "intake_od": intake_pipe_od,
        "intake_top_z": intake_top_z,
    }


def conductor_inner_r(tp: dict, ang_deg: float) -> float:
    sorted_ports = sorted(tp["outlet_ports"], key=lambda p: p[0])
    total_flow = sum(p[1] for p in sorted_ports)
    mean_flow = total_flow / len(sorted_ports)
    max_flow = max(p[1] for p in sorted_ports)
    t0, t1, t2, t3 = [p[0] for p in sorted_ports]
    a = ((ang_deg % 360.0) + 360.0) % 360.0
    sec = 0 if (a >= t3 or a < t0) else (1 if a < t1 else (2 if a < t2 else 3))
    span = (360.0 - t3 + t0) if sec == 0 else (t1 - t0 if sec == 1 else (t2 - t1 if sec == 2 else t3 - t2))
    prog = (
        ((a - t3) if a >= t3 else (a + 360.0 - t3))
        if sec == 0
        else ((a - t0) if sec == 1 else ((a - t1) if sec == 2 else (a - t2)))
    ) / span
    prev_sec = (sec + 3) % 4
    bf = min(0.35, tp["tongue_blend_deg"] / span)
    sp = sorted_ports[prev_sec][1] / mean_flow
    sc = sorted_ports[sec][1] / mean_flow
    rp = min(1.0, (sorted_ports[prev_sec][1] / max_flow) * 0.85)
    exp_val = _smooth_sector_val(prog, sp, sc, rp, bf)
    return tp["r_imp_max"] + tp["conductor_base_gap"] + tp["conductor_expansion"] * exp_val


def nozzle_tip_world(tp: dict, port: list[float]) -> list[float]:
    start_angle_deg, flow_pct, target_yaw, target_pitch = port[:4]
    stub_len = port[4] if len(port) > 4 else tp["export_port_stub"]
    bore_d = tp["small_outlet_id"] if flow_pct <= 25.0 else tp["large_outlet_id"]
    port_yaw = (tp["port_weight_N"] * target_yaw) / (tp["port_weight_M"] + tp["port_weight_N"])
    rem_yaw = target_yaw - port_yaw
    r_peak = conductor_inner_r(tp, start_angle_deg - 1.5)
    y_pivot = -(r_peak - bore_d * 0.28)
    turn_mag = max(abs(rem_yaw), abs(target_pitch))
    arc_len = max(5.0, tp["pipe_bend_radius"] * (turn_mag / 45.0))
    straight_len = tp["nozzle_straight_len"] + 0.1
    chamber_bot_z = tp["impeller_bot_z"] - tp["backplate_z_gap"]
    port_center_z = chamber_bot_z + tp["conductor_height"] / 2.0

    p_end = _pipe_arc_pos(1.0, rem_yaw, target_pitch, arc_len)
    dir_end = [
        math.cos(math.radians(target_pitch)) * math.cos(math.radians(rem_yaw)),
        -math.cos(math.radians(target_pitch)) * math.sin(math.radians(rem_yaw)),
        math.sin(math.radians(target_pitch)),
    ]
    p_tip_local = [
        (stub_len - 0.1) + p_end[0] + dir_end[0] * straight_len,
        p_end[1] + dir_end[1] * straight_len,
        p_end[2] + dir_end[2] * straight_len,
    ]
    p = _rot_z(p_tip_local, -port_yaw)
    p = [p[0], p[1] + y_pivot, p[2] + port_center_z]
    return _rot_z(p, start_angle_deg + 90.0)


def solve_port_alignment(tp: dict, port: list[float], target_xy: list[float]) -> tuple[float, float, float]:
    best_err = 1e9
    best_yaw = port[2]
    best_stub = port[4] if len(port) > 4 else tp["export_port_stub"]
    for stub_i in range(4, 65):
        stub = stub_i * 0.25
        for yaw_i in range(-60, 361):
            yaw = yaw_i * 0.5
            cand = [port[0], port[1], yaw, -90.0, stub]
            tip = nozzle_tip_world(tp, cand)
            err = math.hypot(tip[0] - target_xy[0], tip[1] - target_xy[1])
            if err < best_err:
                best_err = err
                best_yaw = yaw
                best_stub = stub
    return best_yaw, best_stub, best_err


def compile_scad(openscad: Path, scad_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_stl = Path(tmp) / f"{scad_path.stem}.stl"
        res = subprocess.run(
            [str(openscad), "-o", str(out_stl), str(scad_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"OpenSCAD failed for {scad_path}:\n{res.stderr}\n{res.stdout}")
        print(f"OpenSCAD compiled {scad_path.name} -> {out_stl.stat().st_size} bytes STL")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turbine", type=Path, default=Path("turbine.scad"))
    parser.add_argument("--ski", type=Path, default=Path("plade_design.scad"))
    parser.add_argument(
        "--openscad",
        type=Path,
        default=Path(r"C:\Program Files\OpenSCAD\openscad.exe"),
    )
    parser.add_argument("--ski-inward-steps", type=int, default=1, help="LEGO steps (8mm) the ski plates are shifted inward.")
    parser.add_argument("--solve", action="store_true", help="Solve optimal yaw and stub_len from SCAD parameters.")
    parser.add_argument("--compile", action="store_true", help="Compile both SCAD files with OpenSCAD.")
    args = parser.parse_args()

    tp = load_turbine_params(args.turbine)
    sp = load_ski_params(args.ski)

    pitch = tp["technic_pitch"]
    right_lugs = sorted([g for g in tp["technic_pin_grid_coords"] if g[0] == 5], key=lambda g: g[1])
    left_lugs = sorted([g for g in tp["technic_pin_grid_coords"] if g[0] == -5], key=lambda g: g[1])
    lug_y_span = (right_lugs[-1][1] - right_lugs[0][1]) * pitch
    lug_y_mid = ((right_lugs[-1][1] + right_lugs[0][1]) / 2.0) * pitch
    inner_hole_offset = ((sp["lego_holes"] - 1) / 2.0 - args.ski_inward_steps) * pitch
    right_intake_xy = [right_lugs[0][0] * pitch + inner_hole_offset - sp["lego_offset_x"], lug_y_mid]
    left_intake_xy = [left_lugs[0][0] * pitch - inner_hole_offset - sp["lego_offset_x"], lug_y_mid]

    print(f"Technic Y span: turbine={lug_y_span:.2f} mm, ski={sp['lego_y_span']:.2f} mm")
    print(f"Ski intake targets (innermost hole): right={right_intake_xy}, left={left_intake_xy}")

    print(
        f"Pipe match (silicone sleeve): turbine ID/OD={tp['small_outlet_id']:.2f}/{tp['small_outlet_od']:.2f} mm, "
        f"ski ID/OD={sp['intake_id']:.2f}/{sp['intake_od']:.2f} mm"
    )
    turbine_bot_z_on_1lego_spacer = sp["lego_top_z"] + 7.8
    pipe_gap_z = turbine_bot_z_on_1lego_spacer - sp["intake_top_z"]
    print(
        f"Vertical gap (with 1.0 LEGO=7.8mm spacer above {sp['lego_top_z']:.2f}mm ski mount): "
        f"turbine_bot_z={turbine_bot_z_on_1lego_spacer:.2f} mm, ski_intake_top_z={sp['intake_top_z']:.2f} mm, "
        f"gap={pipe_gap_z:.2f} mm"
    )

    for port in tp["outlet_ports"]:
        if port[1] <= 25.0:
            tip = nozzle_tip_world(tp, port)
            target = right_intake_xy if tip[0] > 0 else left_intake_xy
            err_xy = math.hypot(tip[0] - target[0], tip[1] - target[1])
            print(
                f"Port {port[0]:.0f} deg ({port[1]:.0f}%): tip=({tip[0]:.2f}, {tip[1]:.2f}, {tip[2]:.2f}), "
                f"target=({target[0]:.2f}, {target[1]:.2f}), xy_err={err_xy:.3f} mm"
            )
            if args.solve:
                best_yaw, best_stub, best_err = solve_port_alignment(tp, port, target)
                print(
                    f"  -> solved: horiz_yaw={best_yaw:.1f} deg, vert_pitch=-90.0 deg, "
                    f"stub_len={best_stub:.2f} mm (xy_err={best_err:.3f} mm)"
                )

    if args.compile:
        compile_scad(args.openscad, args.turbine)
        compile_scad(args.openscad, args.ski)


if __name__ == "__main__":
    main()
