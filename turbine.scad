// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Features:
//   1. Adjustable Blade Hub Starting Position (`blade_hub_start_u`) &
//      Leading-Edge Pitch Angle (`inducer_hub_pitch_deg` + `inducer_tip_pitch_deg`).
//   2. Configurable Aerodynamic Nose Cone (`use_nose_cone = true`) with center
//      alignment peg so you can tighten the M2 motor screws first, then snap
//      on the nose cone (auto-laid-out flat on bed in `"impeller_print"`).
//   3. Configurable Open-Face (1-Piece) or Shrouded (2-Piece) Impeller.
//   4. Flat-Bottom Base + Flat-Mating Top Lid + 4x LEGO Technic Pin Lugs.
// ==========================================

// --- Render Mode ---
// Options: "cutaway", "assembly", "housing", "housing_cutaway", "housing_print",
//          "impeller", "impeller_cutaway", "impeller_print"
part_to_render = "cutaway";

// --- T-Motor P1604 Official Dimensions (mm) ---
motor_bell_od = 20.8;         // P1604 outer bell diameter
motor_height = 15.5;          // P1604 body height (base to prop seat)
motor_mount_sq = 9.0;         // 9x9 mm square mounting hole spacing (4x M2)
motor_screw_d = 2.2;          // M2 clearance hole diameter
motor_cbore_d = 4.2;          // M2 screw head counterbore diameter
motor_center_hole_d = 5.4;    // Center C-clip / bearing relief hole
motor_shaft_d = 1.60;         // 1.5mm T-mount center shaft hole (PETG tolerance)
motor_tmount_pitch = 5.0;     // 5.0mm M2 T-mount screw spacing on impeller hub
motor_radial_gap = 0.8;       // Radial air gap between motor bell and impeller cup

// --- 3D Turbo-Style Impeller Parametrics ---
use_impeller_shroud = false;  // false = 1-piece open impeller (no ring); true = 2-piece shrouded

impeller_od = 66.0;           // Outer tip diameter of impeller (mm)
impeller_height = 10.5;       // Total impeller height from backplate to inducer eye (mm)
impeller_disc_t = 1.6;        // Bottom carrier backplate thickness (mm)
hub_cap_t = 2.6;              // Reinforced T-mount top cap thickness (mm)

num_blades = 8;              // Number of 3D blades
blade_t_root = 1.25;          // Blade thickness at hub (mm)
blade_t_tip  = 1.05;          // Blade thickness at outer tip (mm)

// --- Leading-Edge Start & Pitch Angle Controls (Blue Arrow Control) ---
blade_hub_start_u     = 0.0; // Where blade root starts down the hub slope (0.0 = top rim, 0.14 = 14% down)
inducer_hub_pitch_deg = 50.0; // Leading-edge pitch lean at the hub root (tilts the vertical start edge!)
inducer_tip_pitch_deg = 62.0; // Leading-edge pitch lean at the outer intake tip
exducer_sweep_deg     = 48.0; // Backward sweep at outer discharge rim (CCW rotation)
blade_camber_deg      = 00.0; // Smooth mid-span curvature
inducer_hub_r_add     = 1.2;  // Top hub cap radius margin outside motor cup wall (mm)

// --- Aerodynamic Impeller Nose Cone ---
use_nose_cone         = true; // true = adds snap-on aerodynamic spinner nose cone on top of motor cap
nose_cone_height      = 9.5;  // Height of the nose cone above the motor cap (mm)
nose_cone_tip_r       = 1.6;  // Rounded aerodynamic tip radius (mm)
nose_cone_peg_d       = 3.0;  // Center alignment peg diameter (or false-free press fit into hub center)
nose_cone_peg_h       = 2.2;  // Alignment peg length (mm)

shroud_eye_id = 46.0;         // Intake eye inner diameter at top of impeller (mm)
shroud_outer_ratio = 0.90;    // Upper blade/shroud contour reaches 90% of impeller OD
shroud_exit_z_ratio = 0.48;   // Height ratio where upper blade/shroud contour ends
shroud_thickness = 1.2;       // Shroud ring wall thickness (used when use_impeller_shroud = true)

// --- Contour-Hugging Clearance & Smooth Volute Conductor ---
shroud_running_gap = 1.0;     // Tight running clearance between spinning blades/shroud & housing lid (mm)
backplate_z_gap    = 1.0;     // Axial clearance under impeller backplate (mm)
conductor_base_gap = 2.2;     // Radial gap right after cutwater tongue (mm)
conductor_expansion = 6.2;    // Dynamic radial expansion into each tangential outlet (mm)
conductor_height   = 11.5;    // Height of outer volute collector channel (mm)
tongue_blend_deg   = 14.0;    // Smooth rounded cutwater tongue blend angle (deg)
volute_corner_r    = 2.2;     // Rounded fillet radius along inner bottom volute wall (mm)

wall_thickness = 2.2;         // Housing outer wall thickness (mm)
base_pedestal_h = 4.0;        // Thickness of bottom motor mounting plate (mm)
intake_bell_h = 5.0;          // Smooth bellmouth entry height above impeller eye (mm)
housing_split_lip = 1.4;      // Raised outer alignment rim height on bottom housing part (mm)
lip_radial_clearance = 0.20;  // PETG slip-fit clearance between top lid disc and bottom rim (mm)
arm_cutout_clearance = 0.25;  // Side clearance in bottom rim cutouts for top Technic arms (mm)
wire_slot_w = 5.5;
wire_slot_h = 2.5;

// --- Flexible LEGO Technic Vertical Pin Mounting & Lid Alignment Lugs ---
technic_pitch   = 8.0;        // Standard LEGO Technic grid pitch (mm)

// Define each Technic pin position in grid units [grid_x, grid_y] (multiplied by technic_pitch = 8.0 mm).
technic_pin_grid_coords = [
    [ 5,  4],   // Top-Right lug    (+40.0 mm, +32.0 mm)
    [-5,  4],   // Top-Left lug     (-40.0 mm, +32.0 mm)
    [-5, -4],   // Bottom-Left lug  (-40.0 mm, -32.0 mm)
    [ 5, -4]    // Bottom-Right lug (+40.0 mm, -32.0 mm)
];

technic_bore_d  = 4.85;       // Technic pin bore diameter (PETG crisp snap fit)
technic_cbore_d = 6.25;       // Technic pin collar/flange recess diameter (mm)
technic_cbore_h = 0.85;       // Recess depth at split plane & outer faces (mm)
technic_lug_od  = 9.6;        // Outer boss diameter around each Technic pin hole (mm)
technic_lid_h   = 3.6;        // Sleek low-profile Technic lug height on top lid (mm)

// --- Four Tangential Air Outlets & Weighted Curved Pipe Angles ---
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)

// Configurable final pipe exit angles: [target_horizontal_yaw_deg, target_vertical_pitch_deg]
small_outlet_exit_angles = [
    [70, 0],    // 10:00 small outlet: [horizontal, vertical]
    [120, 0]    //  2:00 small outlet: [horizontal, vertical]
];
large_outlet_exit_angles = [
    [60, -25],  //  7:00 large outlet: [horizontal, vertical]
    [120, -25]  //  5:00 large outlet: [horizontal, vertical]
];

port_weight_M = 1.0;
port_weight_N = 2.2;

small_outlet_id     = 6.5;
large_outlet_id     = 9.5;
export_port_stub    = 4.5;    // Length of straight cylindrical outlet port on housing wall (mm)
pipe_bend_radius    = 11.0;   // Centerline bend radius of the curved pipe (mm)
nozzle_straight_len = 7.0;    // Straight cylindrical nozzle tip length after curve (mm)

$fn = 72;

// ==========================================
// Derived Coordinates (Strictly Synchronized)
// ==========================================
hub_id = motor_bell_od + 2 * motor_radial_gap;             // 22.4 mm inner cup over motor
hub_wall_t = 1.4;
r_hub_top = (hub_id / 2) + hub_wall_t + inducer_hub_r_add; // 13.8 mm seamless top cap radius
hub_height = impeller_height * 0.88;                       // 15.4 mm central hub height

motor_top_z = base_pedestal_h + motor_height;              // 19.5 mm
impeller_hub_top_z = motor_top_z + hub_cap_t;              // 22.1 mm
impeller_bot_z = impeller_hub_top_z - hub_height;          // 6.7 mm
impeller_top_z = impeller_bot_z + impeller_height;         // 24.2 mm
nose_cone_top_z = impeller_hub_top_z + (use_nose_cone ? nose_cone_height : 0);

r_imp_max = impeller_od / 2;                               // 33.0 mm
r_shroud_in  = shroud_eye_id / 2;                          // 18.5 mm
r_shroud_out = r_imp_max * shroud_outer_ratio;             // 29.7 mm
z_shroud_out = impeller_height * shroud_exit_z_ratio;      // 8.4 mm

eff_shroud_t = use_impeller_shroud ? shroud_thickness : 0.0;

chamber_bot_z = impeller_bot_z - backplate_z_gap;          // 5.7 mm
chamber_top_z = chamber_bot_z + conductor_height;          // 17.2 mm
intake_top_z  = max(impeller_top_z + intake_bell_h, nose_cone_top_z + 2.0);
port_center_z = (chamber_bot_z + chamber_top_z) / 2;       // 11.45 mm

min_volute_inner_r = r_imp_max + conductor_base_gap;
max_volute_inner_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15;
max_housing_outer_r = max_volute_inner_r + wall_thickness;

lip_step_r = wall_thickness * 0.45;
lid_outer_wall_add = lip_step_r - lip_radial_clearance;

technic_pin_coords = [
    for (g = technic_pin_grid_coords)
        [g[0] * technic_pitch, g[1] * technic_pitch]
];

function calc_port_yaw(target_yaw) =
    (port_weight_M * 0.0 + port_weight_N * target_yaw) / (port_weight_M + port_weight_N);

// ==========================================
// Console Readout of Major Calculated Dimensions
// ==========================================
echo("=======================================================");
echo(" CYCLONE BLOWER - CALCULATED DIMENSIONS SUMMARY (mm)");
echo("=======================================================");
echo(str("  Render Mode                 : ", part_to_render));
echo(str("  Impeller Configuration      : ", use_impeller_shroud ? "SHROUDED (2-Piece with Shroud Ring)" : "OPEN-FACE (1-Piece, No Shroud Ring)"));
echo(str("  Blade Hub Start U / Pitch   : u_start = ", blade_hub_start_u, " | Hub Pitch = ", inducer_hub_pitch_deg, " deg, Tip Pitch = ", inducer_tip_pitch_deg, " deg"));
echo(str("  Nose Cone                   : ", use_nose_cone ? str("ENABLED (D = ", r_hub_top * 2, " mm, H = ", nose_cone_height, " mm, Tip Z = ", nose_cone_top_z, " mm)") : "DISABLED"));
echo(str("  Blade/Shroud-to-Lid Gap     : ", shroud_running_gap, " mm (Compensated shroud t = ", eff_shroud_t, " mm)"));
echo(str("  Overall Housing Height      : ", intake_top_z, " mm (z = 0 to ", intake_top_z, ")"));
echo(str("  Max Housing Body Diameter   : ", max_housing_outer_r * 2, " mm (R_max = ", max_housing_outer_r, " mm)"));
echo(str("  Volute Inner Radius Range   : ", min_volute_inner_r, " mm to ", max_volute_inner_r, " mm"));
echo(str("  Volute Chamber Z Span       : ", chamber_bot_z, " mm to ", chamber_top_z, " mm (H = ", conductor_height, " mm)"));
echo(str("  Housing Split Plane Z       : ", chamber_top_z, " mm (Alignment rim top = ", chamber_top_z + housing_split_lip, " mm)"));
echo(str("  Top Lid Height (Printed)    : ", intake_top_z - chamber_top_z, " mm"));
echo(str("  Outlet Port Centerline Z    : ", port_center_z, " mm"));
echo("-------------------------------------------------------");
echo(str("  LEGO Technic Pin Positions  : ", len(technic_pin_coords), " pins (Pitch = ", technic_pitch, " mm)"));
for (i = [0 : len(technic_pin_coords) - 1]) {
    px = technic_pin_coords[i][0];
    py = technic_pin_coords[i][1];
    pr = round(sqrt(px * px + py * py) * 10) / 10;
    echo(str("    Pin ", i + 1, " : Grid ", technic_pin_grid_coords[i],
             " -> [", px, ", ", py, "] mm (R = ", pr, " mm)"));
}
echo(str("  Technic Bore / Collar ID    : ", technic_bore_d, " mm / ", technic_cbore_d, " mm"));
echo(str("  Total Lug Stack Height      : ", chamber_top_z + technic_lid_h, " mm (Base = ", chamber_top_z, " mm + Lid = ", technic_lid_h, " mm)"));
echo("-------------------------------------------------------");
echo(str("  Motor Cavity Bore ID        : ", motor_bell_od + 1.6, " mm (Motor OD = ", motor_bell_od, " mm)"));
echo(str("  Motor Top Z / Hub Cap Top Z : ", motor_top_z, " mm / ", impeller_hub_top_z, " mm"));
echo(str("  Impeller OD / Total Height  : ", impeller_od, " mm / ", impeller_height, " mm"));
echo(str("  Impeller Z Span in Housing  : ", impeller_bot_z, " mm to ", impeller_top_z, " mm"));
echo(str("  Impeller Cup ID / Hub Top R : ", hub_id, " mm / ", r_hub_top, " mm"));
echo(str("  Intake Eye ID / Bell Top ID : ", shroud_eye_id, " mm / ", shroud_eye_id + 2 * shroud_running_gap + 3.5, " mm"));
echo("-------------------------------------------------------");
echo(str("  Small Outlets (ID = ", small_outlet_id, " mm, OD = ", small_outlet_id + 2 * wall_thickness, " mm):"));
for (i = [0 : len(small_outlet_angles) - 1]) {
    echo(str("    Port ", i + 1, " @ ", small_outlet_angles[i], " deg -> Port Yaw = ",
             round(calc_port_yaw(small_outlet_exit_angles[i][0]) * 10) / 10,
             " deg | Final [Yaw, Pitch] = ", small_outlet_exit_angles[i]));
}
echo(str("  Large Outlets (ID = ", large_outlet_id, " mm, OD = ", large_outlet_id + 2 * wall_thickness, " mm):"));
for (i = [0 : len(large_outlet_angles) - 1]) {
    echo(str("    Port ", i + 1, " @ ", large_outlet_angles[i], " deg -> Port Yaw = ",
             round(calc_port_yaw(large_outlet_exit_angles[i][0]) * 10) / 10,
             " deg | Final [Yaw, Pitch] = ", large_outlet_exit_angles[i]));
}
echo("=======================================================");

// ==========================================
// Seamless Meridional Hub & Shroud Profiles
// ==========================================
function hub_r_profile(u) =
    r_hub_top + (r_imp_max - r_hub_top) * pow(u, 1.35);

function hub_z_profile(u) =
    impeller_disc_t + (hub_height - impeller_disc_t) * pow(1 - u, 2.35);

function shroud_r_profile(u) =
    r_shroud_in + (r_shroud_out - r_shroud_in) * pow(u, 1.15);

function shroud_z_profile(u) =
    impeller_height - (impeller_height - z_shroud_out) * pow(u, 0.85);

// ==========================================
// True 3D Turbo-Style Blade Loft Generator
// Supports configurable hub start position (`blade_hub_start_u`) and
// leading-edge vertical/azimuthal pitch angle (`inducer_hub_pitch_deg`)!
// ==========================================
function blade_point(v, w, side, shroud_inset = 0) =
    let(
        w_eff = (w == 0) ? -0.025 : w,
        // Remap meridional hub parameter so blade root starts at `blade_hub_start_u`
        v_hub = blade_hub_start_u + (1.0 - blade_hub_start_u) * v,
        r_h = hub_r_profile(v_hub),
        z_h = hub_z_profile(v_hub),

        r_s = (v <= 0.82)
              ? shroud_r_profile(v / 0.82)
              : r_shroud_out + (r_imp_max - r_shroud_out) * ((v - 0.82) / 0.18),
        z_s_raw = (v <= 0.82)
              ? shroud_z_profile(v / 0.82)
              : z_shroud_out * (1 - 0.35 * ((v - 0.82) / 0.18)),

        z_s = (v <= 0.82) ? (z_s_raw - shroud_inset) : z_s_raw,

        r_base = r_h + (r_s - r_h) * w_eff,
        z_base = z_h + (z_s - z_h) * w_eff,

        // Leading-edge pitch angle interpolates smoothly from `inducer_hub_pitch_deg` at the hub
        // to `inducer_tip_pitch_deg` at the outer intake tip, tilting the vertical start edge!
        lead_pitch = inducer_hub_pitch_deg + (inducer_tip_pitch_deg - inducer_hub_pitch_deg) * w,
        theta_inducer = lead_pitch * pow(1 - v, 1.45),
        theta_exducer = -exducer_sweep_deg * pow(v, 1.75),
        theta_camber  = -blade_camber_deg * sin(v * 180) * (0.4 + 0.6 * w),

        theta_total = theta_inducer + theta_exducer + theta_camber,

        edge_taper = 0.72 + 0.28 * sin(v * 180),
        thick = (blade_t_root + (blade_t_tip - blade_t_root) * w) * edge_taper,
        d_theta = (side * (thick / 2) / max(r_base, 1.0)) * (180 / PI),

        ang = theta_total + d_theta
    )
    [r_base * cos(ang), r_base * sin(ang), z_base];

module single_3d_blade(v_steps = 24, w_steps = 10, shroud_inset = 0) {
    nv = v_steps + 1;
    nw = w_steps + 1;
    stride = nv * nw;

    pts_neg = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                blade_point(iv / v_steps, iw / w_steps, -1, shroud_inset)
    ];
    pts_pos = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                blade_point(iv / v_steps, iw / w_steps, +1, shroud_inset)
    ];
    pts = concat(pts_neg, pts_pos);

    function idx(side_off, iv, iw) = side_off + iv * nw + iw;

    faces_neg = [
        for (iv = [0 : v_steps - 1])
            for (iw = [0 : w_steps - 1])
                [idx(0, iv, iw), idx(0, iv, iw+1), idx(0, iv+1, iw+1), idx(0, iv+1, iw)]
    ];
    faces_pos = [
        for (iv = [0 : v_steps - 1])
            for (iw = [0 : w_steps - 1])
                [idx(stride, iv, iw), idx(stride, iv+1, iw), idx(stride, iv+1, iw+1), idx(stride, iv, iw+1)]
    ];
    edge_v0 = [
        for (iw = [0 : w_steps - 1])
            [idx(0, 0, iw), idx(stride, 0, iw), idx(stride, 0, iw+1), idx(0, 0, iw+1)]
    ];
    edge_v1 = [
        for (iw = [0 : w_steps - 1])
            [idx(0, v_steps, iw), idx(0, v_steps, iw+1), idx(stride, v_steps, iw+1), idx(stride, v_steps, iw)]
    ];
    edge_w0 = [
        for (iv = [0 : v_steps - 1])
            [idx(0, iv, 0), idx(0, iv+1, 0), idx(stride, iv+1, 0), idx(stride, iv, 0)]
    ];
    edge_w1 = [
        for (iv = [0 : v_steps - 1])
            [idx(0, iv, w_steps), idx(stride, iv, w_steps), idx(stride, iv+1, w_steps), idx(0, iv+1, w_steps)]
    ];

    polyhedron(
        points = pts,
        faces = concat(faces_neg, faces_pos, edge_v0, edge_v1, edge_w0, edge_w1),
        convexity = 6
    );
}

// ==========================================
// Module 1: Impeller Nose Cone, Shroud Ring & Rotor Core
// ==========================================
// Aerodynamic tangent-ogive spinner nose cone that sits on top of the motor cap
// (prints flat-bottom-down in `"impeller_print"` and snaps/glues onto the hub
// after tightening the 4x M2 T-mount motor screws!).
module impeller_nose_cone(with_peg = true) {
    steps = 28;
    // Smooth tangent-ogive profile blending seamlessly from R = r_hub_top to rounded tip
    cone_pts = concat(
        [[0, 0], [r_hub_top, 0]],
        [for (i = [1 : steps - 1])
            let(
                t = i / steps,
                z = nose_cone_height * t,
                // Smooth tangent-ogive / parabolic curve with tangent vertical start at base
                r_raw = r_hub_top * pow(1 - pow(t, 1.55), 0.72),
                r = max(nose_cone_tip_r * cos(90 * t), r_raw)
            )
            [r, z]
        ],
        [[0, nose_cone_height]]
    );

    union() {
        rotate_extrude(convexity = 4)
            polygon(points = cone_pts);

        // Center alignment peg (fits into the top counterbore of the impeller hub)
        if (with_peg) {
            translate([0, 0, -nose_cone_peg_h])
                cylinder(h = nose_cone_peg_h + 0.2, d1 = nose_cone_peg_d - 0.25, d2 = nose_cone_peg_d, $fn = 36);
        }
    }
}

module impeller_shroud_ring() {
    steps = 24;
    inner_pts = [
        for (i = [0 : steps])
            let(u = i / steps)
            [shroud_r_profile(u), shroud_z_profile(u)]
    ];
    outer_pts = [
        for (i = [steps : -1 : 0])
            let(u = i / steps)
            [shroud_r_profile(u) + shroud_thickness, shroud_z_profile(u) + shroud_thickness * 0.5]
    ];
    rotate_extrude(convexity = 4)
        polygon(points = concat(inner_pts, outer_pts));
}

module impeller_rotor_core(shroud_inset = 0) {
    hub_steps = 24;
    hub_profile = concat(
        [[0, 0], [r_imp_max, 0], [r_imp_max, impeller_disc_t]],
        [for (i = [hub_steps : -1 : 0])
            let(u = i / hub_steps)
            [hub_r_profile(u), hub_z_profile(u)]
        ],
        [[0, hub_height]]
    );

    difference() {
        union() {
            rotate_extrude(convexity = 4)
                polygon(points = hub_profile);

            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, b * (360 / num_blades)])
                    single_3d_blade(v_steps = 24, w_steps = 10, shroud_inset = shroud_inset);
            }
        }

        translate([0, 0, -0.5])
            cylinder(h = hub_height - hub_cap_t + 0.5, d = hub_id);

        translate([0, 0, -0.5])
            cylinder(h = hub_height + 2, d = motor_shaft_d);

        // Top alignment socket for the snap-on nose cone peg (leaves M2 screws untouched!)
        if (use_nose_cone) {
            translate([0, 0, hub_height - nose_cone_peg_h - 0.15])
                cylinder(h = nose_cone_peg_h + 0.5, d = nose_cone_peg_d + 0.15, $fn = 36);
        }

        // 4x M2 T-mount motor screw holes (5.0mm pitch)
        for (ang = [45, 135, 225, 315]) {
            translate([(motor_tmount_pitch / 2) * cos(ang),
                       (motor_tmount_pitch / 2) * sin(ang),
                       hub_height - hub_cap_t - 0.5])
                cylinder(h = hub_cap_t + 1.5, d = motor_screw_d);
        }

        // 4x Motor cooling / balance vent holes
        for (ang = [0, 90, 180, 270]) {
            translate([7.2 * cos(ang), 7.2 * sin(ang), hub_height - hub_cap_t - 0.5])
                cylinder(h = hub_cap_t + 1.5, d = 2.4);
        }
    }
}

module cyclone_impeller() {
    union() {
        impeller_rotor_core(shroud_inset = 0);

        if (use_impeller_shroud) {
            impeller_shroud_ring();
        }

        if (use_nose_cone) {
            translate([0, 0, hub_height])
                impeller_nose_cone(with_peg = true);
        }
    }
}

// ==========================================
// Module 2: Smooth Dynamic Volute Conductor + Clean Vertical Step Lip
// ==========================================
function sector_scale(idx) =
    (idx == 0) ? 0.72 :
    (idx == 1) ? 0.72 :
    (idx == 2) ? 1.15 :
                 1.15;

function smooth_sector_val(u, s_prev, s_curr, blend_frac) =
    (u < blend_frac)
        ? let(t = 0.5 * (1 - cos(180 * (u / blend_frac))))
          s_prev * (1 - t)
        : let(u_exp = (u - blend_frac) / (1 - blend_frac))
          s_curr * pow(u_exp, 0.85);

function conductor_inner_r(ang_deg) =
    let(
        t0 = 31.0,
        t1 = 151.0,
        t2 = 241.0,
        t3 = 301.0,
        a  = (ang_deg % 360 + 360) % 360,

        sec = (a >= t3 || a < t0) ? 0 :
              (a >= t0 && a < t1) ? 1 :
              (a >= t1 && a < t2) ? 2 : 3,

        span = (sec == 0) ? (360 - t3 + t0) :
               (sec == 1) ? (t1 - t0) :
               (sec == 2) ? (t2 - t1) : (t3 - t2),

        prog = (sec == 0) ? (((a >= t3) ? a - t3 : a + (360 - t3)) / span) :
               (sec == 1) ? ((a - t0) / span) :
               (sec == 2) ? ((a - t1) / span) : ((a - t2) / span),

        prev_sec = (sec + 3) % 4,
        blend_f = min(0.35, tongue_blend_deg / span),
        exp_val = smooth_sector_val(prog, sector_scale(prev_sec), sector_scale(sec), blend_f)
    )
    r_imp_max + conductor_base_gap + conductor_expansion * exp_val;

module dynamic_conductor_ring(wall_add = 0, z_bot = chamber_bot_z, z_h = conductor_height) {
    seg = 180;
    pts = [
        for (i = [0 : seg - 1])
            let(
                ang = i * (360 / seg),
                r = conductor_inner_r(ang) + wall_add
            )
            [r * cos(ang), r * sin(ang)]
    ];
    translate([0, 0, z_bot])
        linear_extrude(height = z_h)
            polygon(points = pts);
}

module filleted_volute_cavity(include_outer_lip = true) {
    seg = 180;
    rf = volute_corner_r;
    top_z = include_outer_lip ? (chamber_top_z + housing_split_lip + 0.2) : (chamber_top_z + 0.2);

    f_steps = 5;

    prof_floor_fillet = [
        for (j = [0 : f_steps])
            let(a = 90 * (j / f_steps))
            [-rf * (1 - sin(a)), chamber_bot_z + rf * (1 - cos(a))]
    ];

    prof_top_step = include_outer_lip
        ? [
            [0, chamber_top_z],
            [lip_step_r, chamber_top_z],
            [lip_step_r, top_z]
          ]
        : [[0, top_z]];

    prof = concat(prof_floor_fillet, prof_top_step);
    num_prof = len(prof);

    pts = concat(
        [for (p = [0 : num_prof - 1])
            for (i = [0 : seg - 1])
                let(
                    ang = i * (360 / seg),
                    r = conductor_inner_r(ang) + prof[p][0],
                    z = prof[p][1]
                )
                [r * cos(ang), r * sin(ang), z]
        ],
        [[0, 0, chamber_bot_z], [0, 0, top_z]]
    );

    c_bot_idx = num_prof * seg;
    c_top_idx = num_prof * seg + 1;

    side_faces = [
        for (p = [0 : num_prof - 2])
            for (i = [0 : seg - 1])
                let(
                    inext = (i + 1) % seg,
                    i00 = p * seg + i,
                    i01 = p * seg + inext,
                    i10 = (p + 1) * seg + i,
                    i11 = (p + 1) * seg + inext
                )
                [i00, i10, i11, i01]
    ];

    bot_cap = [
        for (i = [0 : seg - 1])
            let(inext = (i + 1) % seg)
            [c_bot_idx, i, inext]
    ];

    top_cap = [
        for (i = [0 : seg - 1])
            let(
                inext = (i + 1) % seg,
                base = (num_prof - 1) * seg
            )
            [c_top_idx, base + inext, base + i]
    ];

    polyhedron(
        points = pts,
        faces = concat(side_faces, bot_cap, top_cap),
        convexity = 10
    );
}

// ==========================================
// Module 3: LEGO Technic Vertical Pin Lugs & Rim Cutouts
// ==========================================
module technic_lug_outer(z_bot, z_top, rad_grow = 0, inner_anchor_add = -1.2) {
    for (pt = technic_pin_coords) {
        ang = atan2(pt[1], pt[0]);
        r_pin = sqrt(pt[0] * pt[0] + pt[1] * pt[1]);
        r_local_wall = conductor_inner_r(ang) + inner_anchor_add;
        r_anchor = min(r_pin, r_local_wall);

        hull() {
            translate([pt[0], pt[1], z_bot])
                cylinder(h = z_top - z_bot, d = technic_lug_od + 2 * rad_grow, $fn = 48);

            translate([r_anchor * cos(ang), r_anchor * sin(ang), z_bot])
                cylinder(h = z_top - z_bot, d = technic_lug_od + 1.0 + 2 * rad_grow, $fn = 36);
        }
    }
}

module technic_lug_bores(z_bot, z_top) {
    for (pt = technic_pin_coords) {
        translate([pt[0], pt[1], z_bot - 0.5])
            cylinder(h = (z_top - z_bot) + 1.0, d = technic_bore_d, $fn = 36);

        translate([pt[0], pt[1], z_bot - 0.2])
            cylinder(h = technic_cbore_h + 0.2, d = technic_cbore_d, $fn = 36);

        translate([pt[0], pt[1], z_top - technic_cbore_h])
            cylinder(h = technic_cbore_h + 0.2, d = technic_cbore_d, $fn = 36);
    }
}

// ==========================================
// Module 4: 100% Flat-Bottom Top Lid
// ==========================================
module housing_top_lid_flat() {
    steps = 24;
    // Uses `eff_shroud_t` so when `use_impeller_shroud = false`, the lid steps down
    // to maintain the exact `shroud_running_gap` (1.0 mm) over the spinning blades!
    gap = shroud_running_gap + eff_shroud_t + wall_thickness;
    max_outer_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15 + wall_thickness + 15.0;
    r_eye = r_shroud_in + shroud_running_gap + wall_thickness;

    pts = concat(
        [[r_eye, intake_top_z]],
        [for (i = [0 : steps])
            let(
                u = i / steps,
                r = shroud_r_profile(u) + gap,
                z_raw = impeller_bot_z + shroud_z_profile(u) + shroud_running_gap + wall_thickness * 0.6,
                z = max(chamber_top_z + wall_thickness, z_raw)
            )
            [r, z]
        ],
        [[max_outer_r, chamber_top_z + wall_thickness]],
        [[max_outer_r, chamber_top_z]],
        [for (i = [steps : -1 : 0])
            let(
                u = i / steps,
                r = shroud_r_profile(u) + shroud_running_gap + eff_shroud_t,
                z_raw = impeller_bot_z + shroud_z_profile(u) + shroud_running_gap,
                z = max(chamber_top_z, z_raw)
            )
            [r, z]
        ],
        [[r_shroud_in + shroud_running_gap, intake_top_z]]
    );

    difference(convexity = 10) {
        union() {
            intersection() {
                rotate_extrude(convexity = 4)
                    polygon(points = pts);
                dynamic_conductor_ring(
                    wall_add = lid_outer_wall_add,
                    z_bot = chamber_top_z - 0.5,
                    z_h = intake_top_z - chamber_top_z + 5.0
                );
            }

            technic_lug_outer(
                z_bot = chamber_top_z,
                z_top = chamber_top_z + technic_lid_h,
                rad_grow = 0,
                inner_anchor_add = 0.0
            );
        }

        technic_lug_bores(z_bot = chamber_top_z, z_top = chamber_top_z + technic_lid_h);
    }
}

function pipe_arc_pos(s, yaw_deg, pitch_deg, R_arc) =
    let(
        yaw_rad   = yaw_deg * PI / 180,
        pitch_rad = pitch_deg * PI / 180,
        x_xy = (abs(yaw_deg) < 0.1)
               ? R_arc * s
               : (R_arc / abs(yaw_rad)) * sin(abs(yaw_deg) * s),
        y_xy = (abs(yaw_deg) < 0.1)
               ? 0
               : -sign(yaw_deg) * (R_arc / abs(yaw_rad)) * (1 - cos(abs(yaw_deg) * s)),
        z_arc = (abs(pitch_deg) < 0.1)
                ? 0
                : sign(pitch_deg) * (R_arc / max(abs(pitch_rad), 0.1)) * (1 - cos(abs(pitch_deg) * s))
    )
    [x_xy * cos(pitch_deg * s * 0.5), y_xy * cos(pitch_deg * s * 0.5), z_arc];

function rot_ring_pt(rad, ang_c, yaw, pitch, pos) =
    let(
        y0 = rad * cos(ang_c),
        z0 = rad * sin(ang_c),
        x1 = -z0 * sin(pitch),
        y1 = y0,
        z1 = z0 * cos(pitch),
        x2 = x1 * cos(yaw) + y1 * sin(yaw),
        y2 = -x1 * sin(yaw) + y1 * cos(yaw),
        z2 = z1
    )
    [pos[0] + x2, pos[1] + y2, pos[2] + z2];

module fast_swept_pipe(diam, yaw_end, pitch_end, arc_len, straight_len, steps = 20, segs = 36) {
    rad = diam / 2;
    p_end = pipe_arc_pos(1.0, yaw_end, pitch_end, arc_len);
    dir_end = [
        cos(pitch_end) * cos(yaw_end),
        -cos(pitch_end) * sin(yaw_end),
        sin(pitch_end)
    ];
    p_tip = [
        p_end[0] + dir_end[0] * straight_len,
        p_end[1] + dir_end[1] * straight_len,
        p_end[2] + dir_end[2] * straight_len
    ];

    num_rings = steps + 2;
    pts = concat(
        [for (i = [0 : steps])
            let(
                s = i / steps,
                pos = pipe_arc_pos(s, yaw_end, pitch_end, arc_len)
            )
            for (k = [0 : segs - 1])
                rot_ring_pt(rad, k * (360 / segs), yaw_end * s, pitch_end * s, pos)
        ],
        [for (k = [0 : segs - 1])
            rot_ring_pt(rad, k * (360 / segs), yaw_end, pitch_end, p_tip)
        ],
        [[0, 0, 0], p_tip]
    );

    c_start_idx = num_rings * segs;
    c_end_idx   = num_rings * segs + 1;

    side_faces = [
        for (r = [0 : num_rings - 2])
            for (k = [0 : segs - 1])
                let(
                    kn = (k + 1) % segs,
                    i00 = r * segs + k,
                    i01 = r * segs + kn,
                    i10 = (r + 1) * segs + k,
                    i11 = (r + 1) * segs + kn
                )
                [i00, i10, i11, i01]
    ];

    start_cap = [
        for (k = [0 : segs - 1])
            let(kn = (k + 1) % segs)
            [c_start_idx, k, kn]
    ];

    end_cap = [
        for (k = [0 : segs - 1])
            let(
                kn = (k + 1) % segs,
                base = (num_rings - 1) * segs
            )
            [c_end_idx, base + kn, base + k]
    ];

    polyhedron(
        points = pts,
        faces = concat(side_faces, start_cap, end_cap),
        convexity = 6
    );
}

module housing_export_port(start_angle_deg, exit_angles, bore_d, is_outer) {
    target_yaw = exit_angles[0];
    port_yaw   = calc_port_yaw(target_yaw);

    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_pivot = -(r_peak - bore_d * 0.28);

    rotate([0, 0, start_angle_deg + 90]) {
        translate([0, y_pivot, port_center_z]) {
            rotate([0, 0, -port_yaw]) {
                if (is_outer) {
                    translate([-bore_d * 0.5, 0, 0])
                        rotate([0, 90, 0])
                            cylinder(h = export_port_stub + bore_d * 0.5, d = d, $fn = 48);
                } else {
                    hull() {
                        translate([-bore_d * 0.55, 0, 0])
                            rotate([0, 90, 0])
                                cylinder(h = 0.2, d = bore_d * 1.24, $fn = 48);
                        translate([1.0, 0, 0])
                            rotate([0, 90, 0])
                                cylinder(h = 0.2, d = bore_d, $fn = 48);
                    }
                    translate([0.9, 0, 0])
                        rotate([0, 90, 0])
                            cylinder(h = export_port_stub - 0.8, d = bore_d, $fn = 48);
                }
            }
        }
    }
}

module curved_outlet_pipe(start_angle_deg, exit_angles, bore_d, is_outer) {
    target_yaw   = exit_angles[0];
    target_pitch = exit_angles[1];
    port_yaw     = calc_port_yaw(target_yaw);
    rem_yaw      = target_yaw - port_yaw;

    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_pivot = -(r_peak - bore_d * 0.28);

    turn_mag = max(abs(rem_yaw), abs(target_pitch));
    arc_len  = max(5.0, pipe_bend_radius * (turn_mag / 45.0));

    rotate([0, 0, start_angle_deg + 90]) {
        translate([0, y_pivot, port_center_z]) {
            rotate([0, 0, -port_yaw]) {
                translate([export_port_stub - 0.1, 0, 0]) {
                    fast_swept_pipe(
                        diam = d,
                        yaw_end = rem_yaw,
                        pitch_end = target_pitch,
                        arc_len = arc_len,
                        straight_len = nozzle_straight_len + (is_outer ? 0.1 : 1.6),
                        steps = 20,
                        segs = 36
                    );
                }
            }
        }
    }
}

// ==========================================
// Module 5: Flat-Bottom Housing Base, Top Lid & Assembly
// ==========================================
module blower_housing_base(include_outer_lip = true) {
    half_sq = motor_mount_sq / 2;
    max_volute_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15;
    top_z = include_outer_lip ? (chamber_top_z + housing_split_lip) : chamber_top_z;

    difference(convexity = 10) {
        union() {
            // 1. Solid flat-bottom outer volute shell (z = 0 to top_z)
            dynamic_conductor_ring(
                wall_add = wall_thickness,
                z_bot = 0,
                z_h = top_z
            );

            // 2. 4x LEGO Technic Pin Lugs (flat on z = 0 up to split plane chamber_top_z)
            technic_lug_outer(
                z_bot = 0,
                z_top = chamber_top_z,
                rad_grow = 0,
                inner_anchor_add = wall_thickness - 1.2
            );

            // 3. Cylindrical export ports + connected curved pipes (outer)
            for (idx = [0 : len(small_outlet_angles) - 1]) {
                housing_export_port(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = true);
                curved_outlet_pipe(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = true);
            }
            for (idx = [0 : len(large_outlet_angles) - 1]) {
                housing_export_port(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = true);
                curved_outlet_pipe(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = true);
            }
        }

        // --- Internal Cavities & Rim Cutouts ---
        // 1. Rounded-fillet volute inner air channel + clean vertical alignment step
        filleted_volute_cavity(include_outer_lip = include_outer_lip);

        // 2. Precision cutouts in the raised alignment rim (z = chamber_top_z .. top_z)
        //    so the Top Lid's 4 LEGO Technic arms pass outward and rest flush at z = chamber_top_z!
        if (include_outer_lip) {
            technic_lug_outer(
                z_bot = chamber_top_z - 0.05,
                z_top = top_z + 0.3,
                rad_grow = arm_cutout_clearance,
                inner_anchor_add = lid_outer_wall_add
            );
        }

        // 3. 4x LEGO Technic vertical pin bores + top/bottom collar recesses
        technic_lug_bores(z_bot = 0, z_top = chamber_top_z);

        // 4. Motor bell clearance bore
        translate([0, 0, base_pedestal_h])
            cylinder(h = impeller_bot_z - base_pedestal_h - 0.6, d = motor_bell_od + 1.6);

        // 5. Center C-clip relief & 4x M2 mount holes + cooling vents
        translate([0, 0, -0.5])
            cylinder(h = base_pedestal_h + 1.0, d = motor_center_hole_d);

        for (mx = [-half_sq, half_sq]) {
            for (my = [-half_sq, half_sq]) {
                translate([mx, my, -0.5])
                    cylinder(h = base_pedestal_h + 1.0, d = motor_screw_d);
                translate([mx, my, -0.5])
                    cylinder(h = 2.0, d = motor_cbore_d);
            }
        }
        for (ang = [0, 90, 180, 270]) {
            translate([7.5 * cos(ang), 7.5 * sin(ang), -0.5])
                cylinder(h = base_pedestal_h + 1.0, d = 2.6);
        }

        // 6. Wire routing slot
        translate([-wire_slot_w / 2, -(max_volute_r + 4), -0.5])
            cube([wire_slot_w, max_volute_r + 4, wire_slot_h + 0.5]);

        // 7. Outlet bores
        for (idx = [0 : len(small_outlet_angles) - 1]) {
            housing_export_port(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = false);
            curved_outlet_pipe(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = false);
        }
        for (idx = [0 : len(large_outlet_angles) - 1]) {
            housing_export_port(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = false);
            curved_outlet_pipe(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = false);
        }
    }
}

module blower_housing() {
    union() {
        blower_housing_base(include_outer_lip = true);
        housing_top_lid_flat();
    }
}

module housing_print_parts() {
    blower_housing_base(include_outer_lip = true);

    translate([r_imp_max * 2 + 46, 0, chamber_top_z])
        rotate([180, 0, 0])
            housing_top_lid_flat();
}

// ==========================================
// Assembly & Render Selection
// ==========================================
if (part_to_render == "impeller") {
    cyclone_impeller();
} else if (part_to_render == "impeller_cutaway") {
    difference() {
        cyclone_impeller();
        translate([-r_imp_max - 5, -r_imp_max - 5, -2])
            cube([(r_imp_max + 5) * 2, r_imp_max + 5, impeller_height + nose_cone_height + 5]);
    }
} else if (part_to_render == "impeller_print") {
    // 1. Main Rotor Core flat on its backplate
    impeller_rotor_core(shroud_inset = use_impeller_shroud ? 0.35 : 0.0);

    // 2. Optional Snap-On Nose Cone laid out flat on the print bed (peg facing up!)
    if (use_nose_cone) {
        translate([r_imp_max + r_hub_top + 10, 0, 0])
            impeller_nose_cone(with_peg = true);
    }

    // 3. Optional Shroud Ring flipped upside-down on the print bed
    if (use_impeller_shroud) {
        translate([impeller_od + (use_nose_cone ? 36 : 12), 0, impeller_height + shroud_thickness * 0.5])
            rotate([180, 0, 0])
                impeller_shroud_ring();
    }
} else if (part_to_render == "housing") {
    blower_housing();
} else if (part_to_render == "housing_cutaway") {
    difference(convexity = 10) {
        blower_housing();
        translate([-95, -95, -5])
            cube([190, 95, intake_top_z + 10]);
    }
} else if (part_to_render == "housing_print") {
    housing_print_parts();
} else if (part_to_render == "assembly") {
    blower_housing();
    color("Orange", 0.9)
        translate([0, 0, impeller_bot_z])
            cyclone_impeller();
} else if (part_to_render == "cutaway") {
    difference(convexity = 10) {
        union() {
            blower_housing();
            color("Orange", 0.9)
                translate([0, 0, impeller_bot_z])
                    cyclone_impeller();
        }
        translate([-95, -95, -5])
            cube([190, 95, intake_top_z + 10]);
    }
}