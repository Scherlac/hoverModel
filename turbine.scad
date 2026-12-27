// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Features:
//   1. Integrated Nose Cone merged directly into the 1-piece impeller (with
//      top-access M2 counterbores passing cleanly through the nose slope).
//   2. 45-degree Lead-In Chamfer (`motor_shaft_chamfer`) at the bottom of the
//      1.60mm center motor shaft bore for clean PETG bridging & easy shaft entry.
//   3. Angled Centrifugal Motor Ventilation Channels (`vent_angle_deg`) exiting
//      outward along the curved hub wall into the main blade airflow!
// ==========================================

// --- Render Mode ---
// Options: "cutaway", "assembly", "housing", "housing_cutaway", "housing_print",
//          "impeller", "impeller_cutaway", "impeller_print"
part_to_render = "assembly";

// --- T-Motor P1604 Official Dimensions (mm) ---
motor_bell_od = 20.8;         // P1604 outer bell diameter
motor_height = 12.6;          // P1604 body height (base to prop seat)
motor_mount_diag = 9.0;       // 9.0 mm diagonal mounting hole spacing (4x M2 bolt circle)
motor_center_hole_d = 5.4;    // Center C-clip / bearing relief hole
motor_shaft_d = 1.60;         // 1.5mm T-mount center shaft hole (PETG tolerance)
motor_shaft_chamfer = 3.0;   // Bottom lead-in chamfer on motor shaft hole for clean printing & alignment (mm)
motor_tmount_pitch = 5.0;     // 5.0mm M2 T-mount screw spacing on impeller hub
motor_radial_gap = 0.12;       // Radial air gap between motor bell and impeller cup

// --- M2 Screw Specifications ---
screw_d              = 2.2;   // M2 clearance hole diameter (mm)
screw_head_d         = 3.7;   // M2 screw head diameter (mm)
screw_head_h         = 2.0;   // M2 screw head height (mm)
screw_head_clearance = 0.5;   // Diametral PETG clearance for screw head counterbore (mm)
screw_cbore_d        = screw_head_d + screw_head_clearance; // Counterbore diameter (mm)
motor_screw_len      = 4.9;   // 4x M2 motor mount screw shaft length (mm)
impeller_screw_len   = 5.9;   // 4x M2 impeller T-mount screw shaft length (mm)
motor_thread_engage  = 1.8;   // Max thread length entering P1604 to avoid damaging motor (mm)

// --- Independent Motor Vertical Position & Impeller Height ---
motor_mount_z   = 4.6;        // Z height where motor base sits in housing base (mm)
impeller_bot_z  = 10.0;       // Z height of impeller backplate bottom in housing (mm)
impeller_height = 22.5;       // Total impeller blade/eye height above backplate (mm)
hub_height      = 18.0;       // Fixed central hub height above impeller backplate (independent of motor_mount_z)

// --- Angled Motor Cooling Ventilation Channels (Blue Arrow) ---
vent_hole_d     = 2;        // Diameter of each angled cooling channel (mm)
vent_start_r    = 10.0;        // Radial start position inside the motor bell cup ceiling (mm)
vent_angle_deg  = 50.0;       // Outward & upward tilt angle from vertical (exits on curved hub wall!)
vent_h_angle_deg  = -30.0;       // Outward & upward tilt angle from vertical (exits on curved hub wall!)
vent_angle_offset = 15.0;

// --- 3D Turbo-Style Impeller Parametrics ---
use_impeller_shroud = false;  // false = 1-piece open impeller (no ring); true = 2-piece shrouded
impeller_od         = 66.0;   // Outer tip diameter of impeller (mm)
impeller_disc_t     = 1.6;    // Bottom carrier backplate thickness (mm)

num_blades   = 7;             // Number of 3D blades

// --- Blade Geometry Controls ---
blade_hub_start_u = 0.0;  // Where blade root starts down the hub slope (0.0 = top rim)

// Angular displacement in degrees, indexed by [radial station][hub-to-shroud station].
// Seven rows span the blade from hub to outer rim; five columns span its thickness.
// Values are interpolated bilinearly between stations.
ID = [1, 1, 1, 1, 1];
RAMP = [1,2,3,4,5];

blade_angle_matrix_deg = [
    [42, 44, 46, 48, 50],
    [4.4, 6.934, 9.247, 12.337, 14.649],
    [-5.856, -3.134, -0.412, 2.31, 5.032],
    [-13.101, -12.039, -10.977, -9.915, -8.853],
    [-21.03, -20.757, -20.485, -20.213, -19.941],
    [-29.329, -29.411, -29.493, -29.575, -29.657],
    [-38, -38, -38, -38, -38]
];

// Full blade thickness in millimetres at the same [radial][hub-to-shroud] stations.
blade_thickness_matrix = [
    [0.9, 0.864, 0.828, 0.792, 0.756],
    [3.1, 2.52, 2.22, 1.61, 1.0],
    [3.11, 1.134, 1.087, 1.04, 0.993],
    [2.2, 1.2, 1.15, 1.1, 1.05],
    [2.2, 1.134, 1.087, 1.04, 0.993],
    [2.2, 1.022, 0.98, 0.937, 0.895],
    [2.1, 0.864, 0.828, 0.792, 0.756]
];

// Normalized meridional offsets applied to v and w before calculating (r,z).
// The matrices use the same [radial][hub-to-shroud] layout as the controls above.
// Positive v moves toward the outer rim; positive w moves toward the shroud.
blade_v_offset_matrix = [
    [0, 0, 0, 0, 0.1],
    [0, 0, 0, 0, 0.033],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
];

blade_w_offset_matrix = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
];
inducer_hub_r_add           = -5.5; // Top hub cap margin outside motor bell cup
compact_hub_boss_r          = 2.8;  // Compact top hub radius when motor bell stays below impeller backplate

// --- Integrated Aerodynamic Impeller Nose Cone ---
use_nose_cone    = true;      // true = merges aerodynamic spinner nose cone directly into the impeller
nose_cone_height = 3.2;       // Height of the integrated nose cone above `hub_height` (mm)

nose_cone_tip_r  = 1.6;       // Rounded aerodynamic tip radius (mm)
nose_cone_chamfer_start_t = 0.35; // Start of the blunt-top outer chamfer
nose_cone_flat_start_t    = 0.85; // End of the outer chamfer and start of the cylindrical rim
nose_cone_flat_radius     = 1.7;  // Outer radius of the cylindrical-style flat top (mm)
nose_cone_inner_d         = motor_tmount_pitch + screw_cbore_d + 0.2; // Central cutout enclosing all 4x M2 counterbores (mm)
nose_cone_inner_chamfer_h = 0.6;  // 45-deg inner chamfer height at the top of the nose cone cutout (mm)

shroud_eye_id       = 46.0;   // Intake eye inner diameter at top of impeller (mm)
shroud_outer_ratio  = 0.90;   // Upper blade/shroud contour reaches 90% of impeller OD
shroud_exit_z_ratio = 0.48;   // Height ratio where upper blade/shroud contour ends
shroud_thickness    = 1.2;    // Shroud ring wall thickness (used when use_impeller_shroud = true)

// --- Contour-Hugging Clearance & Smooth Volute Conductor ---
shroud_running_gap   = 1.0;   // Tight running clearance between spinning blades/shroud & housing lid (mm)
backplate_z_gap      = 1.0;   // Axial clearance under impeller backplate (mm)
conductor_base_gap   = 2.2;   // Radial gap right after cutwater tongue (mm)
conductor_expansion  = 6.2;   // Dynamic radial expansion into each tangential outlet (mm)
conductor_height     = 11.5;  // Height of outer volute collector channel (mm)
tongue_blend_deg     = 14.0;  // Smooth rounded cutwater tongue blend angle (deg)
volute_corner_r      = 2.2;   // Rounded fillet radius along inner bottom volute wall (mm)

wall_thickness       = 2.2;   // Housing outer wall thickness (mm)
intake_bell_h        = 5.0;   // Smooth bellmouth entry height above impeller eye (mm)
housing_split_lip    = 1.4;   // Raised outer alignment rim height on bottom housing part (mm)
lip_radial_clearance = 0.20;  // PETG slip-fit clearance between top lid disc and bottom rim (mm)
arm_cutout_clearance = 0.25;  // Side clearance in bottom rim cutouts for top Technic arms (mm)
wire_slot_distance   = 22.0;  // Distance from center to wire slot (mm)
wire_slot_slope_deg    = 70;   // Slope angle of the wire slot (deg)
wire_slot_angles     = [90];    // Angle from center to wire slot (deg)
wire_slot_w          = 5.7;
wire_slot_h          = 2.0;
wire_slot_l          = 16.0;

// --- Flexible LEGO Technic Vertical Pin Mounting & Lid Alignment Lugs ---
technic_pitch = 8.0;          // Standard LEGO Technic grid pitch (mm)

technic_pin_grid_coords = [
    [ -2,  5],   // Top-Right lug    (+40.0 mm, +32.0 mm)
    [ 2,  5],   // Top-Right lug    (+40.0 mm, +32.0 mm)
    [ 5,  6],   // Top-Right lug    (+40.0 mm, +32.0 mm)
    [-5,  6],   // Top-Left lug     (-40.0 mm, +32.0 mm)
    [-5, -3],   // Bottom-Left lug  (-40.0 mm, -32.0 mm)
    [ 5, -3],    // Bottom-Right lug (+40.0 mm, -32.0 mm)
    [ 0, -6]    // Bottom-Right lug (+40.0 mm, -32.0 mm)
];

technic_bore_d  = 4.85;       // Technic pin bore diameter (PETG crisp snap fit)
technic_cbore_d = 6.25;       // Technic pin collar/flange recess diameter (mm)
technic_cbore_h = 0.85;       // Recess depth at split plane & outer faces (mm)
technic_lug_od  = 9.6;        // Outer boss diameter around each Technic pin hole (mm)
technic_lid_h   = 3.6;        // Sleek low-profile Technic lug height on top lid (mm)

// --- Four Tangential Air Outlets & Weighted Curved Pipe Angles ---
// old configuration for outlet angles and exit angles
// small_outlet_angles = [150, 30];   // 10:00 and 2:00
// large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)

// small_outlet_exit_angles = [
//     [70, -90],    // 10:00 small outlet: [horizontal, vertical]
//     [120, -90]    //  2:00 small outlet: [horizontal, vertical]
// ];
// large_outlet_exit_angles = [
//     [60, -25],  //  7:00 large outlet: [horizontal, vertical]
//     [120, -25]  //  5:00 large outlet: [horizontal, vertical]
// ];

// Four Tangential Air Outlets Configuration: [angle_deg, flow_pct, horiz_yaw_deg, vert_pitch_deg, optional_stub_len, optional_nozzle_len]
outlet_ports = [
    [150, 15,  46.0, -90,  2.00],        // 10:00 small outlet -> left ski intake (-48, +12, 1-LEGO inward)
    [ 30, 20, 175.5, -90,  2.00],        //  2:00 small outlet -> right ski intake (+48, +12, 1-LEGO inward)
    [235, 35,  55.0,  -5,  4.50, 13.60], //  7:00 large rear outlet (symmetrical at X=-21.3, Y=-56.1)
    [293, 35, 113.0,  -5,  4.50,  7.00]  //  5:00 large rear outlet (symmetrical at X=+21.0, Y=-56.1)
];

port_weight_M = 1.0;
port_weight_N = 2.2;

small_outlet_id     = 6.5;
small_outlet_od     = 8.5;    // 8.5mm OD to fit silicone tubing (1.0mm pipe wall)
large_outlet_id     = 9.5;
export_port_stub    = 4.5;    // Length of straight cylindrical outlet port on housing wall (mm)
pipe_bend_radius    = 11.0;   // Centerline bend radius of the curved pipe (mm)
nozzle_straight_len = 7.0;    // Straight cylindrical nozzle tip length after curve (mm)
pipe_support_wall_t = 0.8;    // Thin vertical print-support wall along inner pipe edge to housing (mm)
pipe_support_base_frac = 0.5; // Ground-level (z=0) length fraction for horizontal outlet pipe supports (1.0 = full length)
pipe_support_horiz_angle_deg = 90; // Attachment angle on horizontal pipes (0 = pure side, 45 = down & inward, 90 = pure bottom)

$fn = 72;

// ==========================================
// Derived Coordinates (Strictly Synchronized)
// ==========================================
hub_id = motor_bell_od + 2 * motor_radial_gap;             // 22.4 mm inner cup over motor
hub_wall_t = 1.4;

motor_top_z        = motor_mount_z + motor_height;
impeller_hub_top_z = impeller_bot_z + hub_height;
cup_cavity_h       = max(0, motor_top_z - impeller_bot_z);
hub_cap_t          = hub_height - cup_cavity_h;

// Screw clamp thicknesses so only `motor_thread_engage` enters the P1604
motor_screw_clamp_t    = motor_screw_len - motor_thread_engage;
motor_cbore_depth      = max(0, motor_mount_z - motor_screw_clamp_t);
motor_actual_engage    = motor_screw_len - (motor_mount_z - motor_cbore_depth);

impeller_screw_clamp_t = impeller_screw_len - motor_thread_engage;
hub_screw_cbore_depth  = max(0, hub_cap_t - impeller_screw_clamp_t);
impeller_actual_engage = impeller_screw_len - (hub_cap_t - hub_screw_cbore_depth);
r_hub_full   = (hub_id / 2) + hub_wall_t + inducer_hub_r_add;
r_hub_top    = (cup_cavity_h > 0.5)
               ? r_hub_full
               : compact_hub_boss_r;

impeller_top_z  = impeller_bot_z + impeller_height;
nose_cone_top_z = impeller_hub_top_z + (use_nose_cone ? nose_cone_height : 0);

r_imp_max    = impeller_od / 2;                            // 33.0 mm
r_shroud_in  = shroud_eye_id / 2;                          // 23.0 mm
r_shroud_out = r_imp_max * shroud_outer_ratio;             // 29.7 mm
z_shroud_out = impeller_height * shroud_exit_z_ratio;

eff_shroud_t = use_impeller_shroud ? shroud_thickness : 0.0;

chamber_bot_z = impeller_bot_z - backplate_z_gap;
chamber_top_z = chamber_bot_z + conductor_height;
intake_top_z  = max(impeller_top_z + intake_bell_h, nose_cone_top_z + 2.0);
port_center_z = (chamber_bot_z + chamber_top_z) / 2;

function sort_ports_by_angle(ports) =
    (len(ports) <= 1) ? ports :
    let(
        pivot = ports[0],
        lesser = [for (i = [1 : len(ports) - 1]) if (ports[i][0] < pivot[0]) ports[i]],
        greater_eq = [for (i = [1 : len(ports) - 1]) if (ports[i][0] >= pivot[0]) ports[i]]
    )
    concat(sort_ports_by_angle(lesser), [pivot], sort_ports_by_angle(greater_eq));

sorted_outlet_ports = sort_ports_by_angle(outlet_ports);
total_port_flow     = sorted_outlet_ports[0][1] + sorted_outlet_ports[1][1] + sorted_outlet_ports[2][1] + sorted_outlet_ports[3][1];
mean_port_flow      = total_port_flow / len(sorted_outlet_ports);
max_port_flow       = max([for (p = sorted_outlet_ports) p[1]]);
max_sector_scale    = max_port_flow / mean_port_flow;

function port_bore_d(flow_pct) =
    (flow_pct <= 25) ? small_outlet_id : large_outlet_id;

function port_outer_d(flow_pct, bore_d) =
    (flow_pct <= 25) ? small_outlet_od : bore_d + 2 * wall_thickness;

min_volute_inner_r  = r_imp_max + conductor_base_gap;
max_volute_inner_r  = r_imp_max + conductor_base_gap + conductor_expansion * max_sector_scale;
max_housing_outer_r = max_volute_inner_r + wall_thickness;

lip_step_r         = wall_thickness * 0.45;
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
echo(str("  Motor Base Z / Top Z        : ", motor_mount_z, " mm / ", motor_top_z, " mm"));
echo(str("  Impeller Bot Z / Top Z      : ", impeller_bot_z, " mm / ", impeller_top_z, " mm (Blade H = ", impeller_height, " mm)"));
echo(str("  Hub Base Top Z / Local Hub H: ", impeller_hub_top_z, " mm / ", hub_height, " mm (Hub Top OD = ", r_hub_top * 2, " mm)"));
echo(str("  Motor Mount Screw (M2x", motor_screw_len, ") : clamp = ", motor_mount_z - motor_cbore_depth, " mm, cbore depth = ", motor_cbore_depth, " mm (head h = ", screw_head_h, " mm), P1604 engage = ", motor_actual_engage, " mm"));
echo(str("  Impeller Screw (M2x", impeller_screw_len, ")    : clamp = ", hub_cap_t - hub_screw_cbore_depth, " mm, cbore depth = ", hub_screw_cbore_depth, " mm (head h = ", screw_head_h, " mm), P1604 engage = ", impeller_actual_engage, " mm"));
if (motor_actual_engage > motor_thread_engage + 0.01)
    echo(str("  WARNING: motor_mount_z (", motor_mount_z, " mm) < required clamp (", motor_screw_clamp_t, " mm); screw enters P1604 by ", motor_actual_engage, " mm!"));
else if (motor_cbore_depth < screw_head_h - 0.01)
    echo(str("  WARNING: motor mount cbore depth (", motor_cbore_depth, " mm) < screw head height (", screw_head_h, " mm); head protrudes by ", screw_head_h - motor_cbore_depth, " mm."));
if (impeller_actual_engage > motor_thread_engage + 0.01)
    echo(str("  WARNING: hub_cap_t (", hub_cap_t, " mm) < required clamp (", impeller_screw_clamp_t, " mm); impeller screw enters P1604 by ", impeller_actual_engage, " mm!"));
else if (hub_screw_cbore_depth < screw_head_h - 0.01)
    echo(str("  WARNING: impeller cbore depth (", hub_screw_cbore_depth, " mm) < screw head height (", screw_head_h, " mm)."));
echo(str("  Integrated Nose Cone        : ", use_nose_cone ? str("ENABLED (H = ", nose_cone_height, " mm, Tip Z = ", nose_cone_top_z, " mm)") : "DISABLED"));
echo(str("  Shaft Bore / Bottom Chamfer : ", motor_shaft_d, " mm / ", motor_shaft_chamfer, " mm x 45 deg"));
echo(str("  Angled Cooling Vents        : ", num_blades, "x ", vent_hole_d, " mm @ ", vent_angle_deg, " deg outward tilt"));
echo(str("  Overall Housing Height      : ", intake_top_z, " mm (z = 0 to ", intake_top_z, ")"));
echo(str("  Volute Chamber Z Span       : ", chamber_bot_z, " mm to ", chamber_top_z, " mm (H = ", conductor_height, " mm)"));
echo(str("  Housing Split Plane Z       : ", chamber_top_z, " mm (Alignment rim top = ", chamber_top_z + housing_split_lip, " mm)"));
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
// ==========================================
function bilinear_matrix_value(matrix, row_u, col_u) =
    let(
        row_count = len(matrix),
        col_count = len(matrix[0]),
        row_pos = min(max(row_u, 0), 1) * (row_count - 1),
        col_pos = min(max(col_u, 0), 1) * (col_count - 1),
        row_0 = min(floor(row_pos), row_count - 2),
        col_0 = min(floor(col_pos), col_count - 2),
        row_frac = row_pos - row_0,
        col_frac = col_pos - col_0,
        v00 = matrix[row_0][col_0],
        v01 = matrix[row_0][col_0 + 1],
        v10 = matrix[row_0 + 1][col_0],
        v11 = matrix[row_0 + 1][col_0 + 1],
        top = v00 + (v01 - v00) * col_frac,
        bottom = v10 + (v11 - v10) * col_frac
    )
    top + (bottom - top) * row_frac;

function blade_point(v, w, side, shroud_inset = 0) =
    let(
        w_eff = (w == 0) ? -0.025 : w,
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

        theta_total = bilinear_matrix_value(blade_angle_matrix_deg, v, w),
        thick = bilinear_matrix_value(blade_thickness_matrix, v, w),
        d_theta = (side * (thick / 2) / max(r_base, 1.0)) * (180 / PI),

        ang = theta_total + d_theta
    )
    [r_base * cos(ang), r_base * sin(ang), z_base];

module single_3d_blade(v_steps = 64, w_steps = 24, shroud_inset = 0) {
    nv = v_steps + 1;
    nw = w_steps + 1;
    stride = nv * nw;

    pts_neg = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                let(
                    v = iv / v_steps,
                    w = iw / w_steps,
                    v_offset = bilinear_matrix_value(blade_v_offset_matrix, v, w),
                    w_offset = bilinear_matrix_value(blade_w_offset_matrix, v, w)
                )
                blade_point(v+v_offset, w+w_offset, -1, shroud_inset)
    ];
    pts_pos = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                let(
                    v = iv / v_steps,
                    w = iw / w_steps,
                    v_offset = bilinear_matrix_value(blade_v_offset_matrix, v, w),
                    w_offset = bilinear_matrix_value(blade_w_offset_matrix, v, w)
                )
                blade_point(v+v_offset, w+w_offset, +1, shroud_inset)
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
// Module 1: Integrated Nose Cone, Shroud Ring & Rotor Core
// ==========================================
module impeller_nose_cone_solid() {
    steps = 28;
    cone_pts = concat(
        [[0, -0.2], [r_hub_top, -0.2], [r_hub_top, 0]],
        [for (i = [1 : steps - 1])
            let(
                t = i / steps,
                z = nose_cone_height *t,
                r_body = r_hub_top * pow(1 - pow(t, 1.55), 0.72),
                chamfer_start_r = r_hub_top
                    * pow(1 - pow(nose_cone_chamfer_start_t, 1.55), 0.72),
                // chamfer_t = (t - nose_cone_chamfer_start_t)
                //     / (nose_cone_flat_start_t - nose_cone_chamfer_start_t),
                // r_chamfer = chamfer_start_r
                //     + (nose_cone_flat_radius - chamfer_start_r) * chamfer_t,
                r = r_body
                // (t < nose_cone_chamfer_start_t)
                //     ? r_body
                //     : (t < nose_cone_flat_start_t)
                //         ? r_chamfer
                //         : nose_cone_flat_radius
            )
            [r, z]
        ],
        [[nose_cone_flat_radius, nose_cone_height], [0, nose_cone_height]]
    );

    rotate_extrude(convexity = 4)
        polygon(points = cone_pts);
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

    total_rotor_h = hub_height + (use_nose_cone ? nose_cone_height : 0);
    // Keep cup wall reinforced around the motor bell even if `inducer_hub_r_add` is negative
    min_cup_wall_r = (hub_id / 2) + 1.25;

    difference() {
        union() {
            rotate_extrude(convexity = 4)
                polygon(points = hub_profile);

            // Reinforcing collar around the motor bell cup if `r_hub_top` is narrower than the cup
            if (cup_cavity_h > 0.5 && r_hub_top < min_cup_wall_r) {
                cylinder(h = cup_cavity_h + 1.2, r1 = min_cup_wall_r + 0.8, r2 = min_cup_wall_r, $fn = 72);
            }

            // Integrated single-piece aerodynamic nose cone on top of the hub
            if (use_nose_cone) {
                translate([0, 0, hub_height])
                    impeller_nose_cone_solid();
            }

            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, b * (360 / num_blades)])
                    single_3d_blade(v_steps = 64, w_steps = 24, shroud_inset = shroud_inset);
            }
        }

        // 1. Hollow inner motor bell cup
        if (cup_cavity_h > 0.1) {

                translate([0, 0, -0.5])
                union() {
                    cylinder(h = cup_cavity_h + 0.5-motor_shaft_chamfer/3, d = hub_id, $fn = 72);

                    translate([0, 0, cup_cavity_h + 0.495-motor_shaft_chamfer/3])
                        cylinder(h = motor_shaft_chamfer/3+0.05, d1 = hub_id, d2 =hub_id - motor_shaft_chamfer*3, $fn = 72);

            }
        }

        // 2. Center motor shaft bore (1.60mm) + 45-deg bottom lead-in chamfer for clean PETG printing
        translate([0, 0, -0.5])
            cylinder(h = total_rotor_h + 2.0, d = motor_shaft_d, $fn = 36);


        // 3. 4x M2 T-mount motor screw holes + central nose cone cutout with inner chamfer (or 4x counterbores if no nose cone)
        for (ang = [45, 135, 225, 315]) {
            sx = (motor_tmount_pitch / 2) * cos(ang);
            sy = (motor_tmount_pitch / 2) * sin(ang);

            translate([sx, sy, -0.5])
                cylinder(h = (hub_height - hub_screw_cbore_depth) + 1.0, d = screw_d, $fn = 36);

            if (hub_screw_cbore_depth > 0) {
                translate([sx, sy, hub_height - hub_screw_cbore_depth])
                    cylinder(h = hub_screw_cbore_depth + 0.5, d = screw_cbore_d, $fn = 36);
            }
        }

        if (use_nose_cone) {
            cutout_z = hub_height - hub_screw_cbore_depth + 3;
            cutout_h = max(0.1, (hub_height + nose_cone_height + 1.0) - cutout_z);
            translate([0, 0, cutout_z])
                cylinder(h = cutout_h,
                 d1 = nose_cone_inner_d-1,
                 d2 = nose_cone_inner_d-4,
                  $fn = 72);

            if (nose_cone_inner_chamfer_h > 0) {
                translate([0, 0, hub_height + nose_cone_height-1.2])
                    union() {
                        cylinder(h = 2,
                        d1 = nose_cone_inner_d-4,
                        d2 = nose_cone_inner_d+4,
                        $fn = 72);
                    }
            }
        }

        // 4. Angled centrifugal motor cooling vents aligned with blade count (exits between blades along curved hub wall!)
        if (cup_cavity_h > 0.5) {
            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, (b + 0.5) * (360 / num_blades)+vent_angle_offset])
                    translate([vent_start_r-1.6, 0, cup_cavity_h-1.6])
                        rotate([0, vent_angle_deg, vent_h_angle_deg])
                            cylinder(h = 10.0, d = vent_hole_d, $fn = 36);
            }
        }
    }
}

module cyclone_impeller() {
    if (use_impeller_shroud) {
        union() {
            impeller_rotor_core(shroud_inset = 0);
            impeller_shroud_ring();
        }
    } else {
        impeller_rotor_core(shroud_inset = 0);
    }
}

// ==========================================
// Module 2: Smooth Dynamic Volute Conductor + Clean Vertical Step Lip
// ==========================================
function sector_scale(idx) =
    sorted_outlet_ports[idx][1] / mean_port_flow;

function port_reduction_frac(idx) =
    min(1.0, (sorted_outlet_ports[idx][1] / max_port_flow) * 0.85);

function smooth_sector_val(u, s_prev, s_curr, red_prev, blend_frac) =
    let(s_after = s_prev * (1 - red_prev))
    (u < blend_frac)
        ? let(t = 0.5 * (1 - cos(180 * (u / blend_frac))))
          s_prev + (s_after - s_prev) * t
        : let(u_exp = (u - blend_frac) / (1 - blend_frac))
          s_after + (s_curr - s_after) * pow(u_exp, 0.85);

function conductor_inner_r(ang_deg) =
    let(
        t0 = sorted_outlet_ports[0][0],
        t1 = sorted_outlet_ports[1][0],
        t2 = sorted_outlet_ports[2][0],
        t3 = sorted_outlet_ports[3][0],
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
        exp_val = smooth_sector_val(prog, sector_scale(prev_sec), sector_scale(sec), port_reduction_frac(prev_sec), blend_f)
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
        r_anchor = min(r_pin, r_local_wall)+1;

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
    gap = shroud_running_gap + eff_shroud_t + wall_thickness;
    max_outer_r = r_imp_max + conductor_base_gap + conductor_expansion * max_sector_scale + wall_thickness + 15.0;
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
        [[max_outer_r-28, chamber_top_z]],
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

module housing_export_port(start_angle_deg, exit_angles, bore_d, is_outer, stub_len = export_port_stub, outer_d = -1) {
    target_yaw = exit_angles[0];
    port_yaw   = calc_port_yaw(target_yaw);

    d = is_outer ? ((outer_d > 0) ? outer_d : bore_d + 2 * wall_thickness) : bore_d;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_pivot = -(r_peak - bore_d * 0.28);

    rotate([0, 0, start_angle_deg + 90]) {
        translate([0, y_pivot, port_center_z]) {
            rotate([0, 0, -port_yaw]) {
                if (is_outer) {
                    translate([-bore_d * 0.5, 0, 0])
                        rotate([0, 90, 0])
                            cylinder(h = stub_len + bore_d * 0.5, d = d, $fn = 48);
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
                            cylinder(h = stub_len - 0.8, d = bore_d, $fn = 48);
                }
            }
        }
    }
}

module curved_outlet_pipe(start_angle_deg, exit_angles, bore_d, is_outer, stub_len = export_port_stub, outer_d = -1, nozzle_len = nozzle_straight_len) {
    target_yaw   = exit_angles[0];
    target_pitch = exit_angles[1];
    port_yaw     = calc_port_yaw(target_yaw);
    rem_yaw      = target_yaw - port_yaw;

    d = is_outer ? ((outer_d > 0) ? outer_d : bore_d + 2 * wall_thickness) : bore_d;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_pivot = -(r_peak - bore_d * 0.28);

    turn_mag = max(abs(rem_yaw), abs(target_pitch));
    arc_len  = max(5.0, pipe_bend_radius * (turn_mag / 45.0));

    rotate([0, 0, start_angle_deg + 90]) {
        translate([0, y_pivot, port_center_z]) {
            rotate([0, 0, -port_yaw]) {
                translate([stub_len - 0.1, 0, 0]) {
                    fast_swept_pipe(
                        diam = d,
                        yaw_end = rem_yaw,
                        pitch_end = target_pitch,
                        arc_len = arc_len,
                        straight_len = nozzle_len + (is_outer ? 0.1 : 1.6),
                        steps = 20,
                        segs = 36
                    );
                }
            }
        }
    }
}

function pipe_local_to_world(lp, start_angle_deg, y_pivot, port_yaw) =
    let(
        x1 = lp[0] * cos(-port_yaw) - lp[1] * sin(-port_yaw),
        y1 = lp[0] * sin(-port_yaw) + lp[1] * cos(-port_yaw),
        x2 = x1,
        y2 = y1 + y_pivot,
        z2 = lp[2] + port_center_z,
        a2 = start_angle_deg + 90
    )
    [
        x2 * cos(a2) - y2 * sin(a2),
        x2 * sin(a2) + y2 * cos(a2),
        z2
    ];

module outlet_pipe_support_wall(start_angle_deg, exit_angles, bore_d, stub_len = export_port_stub, outer_d = -1, nozzle_len = nozzle_straight_len, steps = 20) {
    target_yaw   = exit_angles[0];
    target_pitch = exit_angles[1];
    port_yaw     = calc_port_yaw(target_yaw);
    rem_yaw      = target_yaw - port_yaw;

    d = (outer_d > 0) ? outer_d : bore_d + 2 * wall_thickness;
    outer_r = d / 2;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_pivot = -(r_peak - bore_d * 0.28);

    turn_mag = max(abs(rem_yaw), abs(target_pitch));
    arc_len  = max(5.0, pipe_bend_radius * (turn_mag / 45.0));

    p_end = pipe_arc_pos(1.0, rem_yaw, target_pitch, arc_len);
    dir_end = [
        cos(target_pitch) * cos(rem_yaw),
        -cos(target_pitch) * sin(rem_yaw),
        sin(target_pitch)
    ];
    p_tip = [
        p_end[0] + dir_end[0] * nozzle_len,
        p_end[1] + dir_end[1] * nozzle_len,
        p_end[2] + dir_end[2] * nozzle_len
    ];

    // Sample centerline points from straight stub end through the curved sweep to the nozzle tip
    center_pts = concat(
        [for (i = [0 : steps])
            let(
                s = i / steps,
                ap = pipe_arc_pos(s, rem_yaw, target_pitch, arc_len)
            )
            pipe_local_to_world([stub_len - 0.1 + ap[0], ap[1], ap[2]], start_angle_deg, y_pivot, port_yaw)
        ],
        [pipe_local_to_world([stub_len - 0.1 + p_tip[0], p_tip[1], p_tip[2]], start_angle_deg, y_pivot, port_yaw)]
    );

    is_horizontal = abs(target_pitch) < 45;
    n_pts = len(center_pts);
    off = max(0, outer_r - pipe_support_wall_t * 0.35);

    if (is_horizontal) {
        // Compute a single consistent perpendicular inward direction from the exit tangent
        // so the support wall runs razor-straight along the pipe's lower-inner curve.
        p_t0 = center_pts[max(0, n_pts - 2)];
        p_t1 = center_pts[n_pts - 1];
        tx = p_t1[0] - p_t0[0];
        ty = p_t1[1] - p_t0[1];
        t_len = max(0.01, sqrt(tx * tx + ty * ty));
        t_dir = [tx / t_len, ty / t_len];

        r_tip = max(0.01, sqrt(p_t1[0] * p_t1[0] + p_t1[1] * p_t1[1]));
        rad_in = [-p_t1[0] / r_tip, -p_t1[1] / r_tip];
        n_a = [-t_dir[1], t_dir[0]];
        in_dir = (n_a[0] * rad_in[0] + n_a[1] * rad_in[1] >= 0) ? n_a : [-n_a[0], -n_a[1]];

        off_xy = off * cos(pipe_support_horiz_angle_deg);
        off_z  = -off * sin(pipe_support_horiz_angle_deg);

        // Start anchored inside the housing at the pipe curve origin, end at the exact pipe tip
        p_start = center_pts[0];
        t_start = [p_start[0] + in_dir[0] * off_xy, p_start[1] + in_dir[1] * off_xy, max(0.2, p_start[2] + off_z)];
        t_end   = [p_t1[0]    + in_dir[0] * off_xy, p_t1[1]    + in_dir[1] * off_xy, max(0.2, p_t1[2]    + off_z)];

        // Ground-level end shrinks straight back along the pipe axis (no sideways tilt)
        b_start = [t_start[0], t_start[1], 0];
        b_end   = [
            t_start[0] + (t_end[0] - t_start[0]) * pipe_support_base_frac,
            t_start[1] + (t_end[1] - t_start[1]) * pipe_support_base_frac,
            0
        ];

        hull() {
            translate([b_start[0], b_start[1], 0])
                cylinder(h = 0.2, d = pipe_support_wall_t, $fn = 16);
            translate([b_end[0], b_end[1], 0])
                cylinder(h = 0.2, d = pipe_support_wall_t, $fn = 16);
            translate([t_start[0], t_start[1], t_start[2] - 0.2])
                cylinder(h = 0.2, d = pipe_support_wall_t, $fn = 16);
            translate([t_end[0], t_end[1], t_end[2] - 0.2])
                cylinder(h = 0.2, d = pipe_support_wall_t, $fn = 16);
        }
    } else {
        // Steep downward-curving pipes: offset radially toward the housing center
        edge_pts = [
            for (p = center_pts)
                let(
                    r = max(0.01, sqrt(p[0] * p[0] + p[1] * p[1])),
                    r_attach = max(0, r - off),
                    scale_r = r_attach / r
                )
                [p[0] * scale_r, p[1] * scale_r, p[2]]
        ];

        for (i = [0 : n_pts - 2]) {
            p0 = edge_pts[i];
            p1 = edge_pts[i + 1];
            z_top0 = max(0.2, p0[2]);
            z_top1 = max(0.2, p1[2]);
            if (p0[2] > -outer_r || p1[2] > -outer_r) {
                hull() {
                    translate([p0[0], p0[1], 0])
                        cylinder(h = z_top0, d = pipe_support_wall_t, $fn = 16);
                    translate([p1[0], p1[1], 0])
                        cylinder(h = z_top1, d = pipe_support_wall_t, $fn = 16);
                }
            }
        }
    }
}

// ==========================================
// Module 5: Flat-Bottom Housing Base, Top Lid & Assembly
// ==========================================
module blower_housing_base(include_outer_lip = true) {
    half_sq = motor_mount_diag / (2 * sqrt(2));
    max_volute_r = r_imp_max + conductor_base_gap + conductor_expansion * max_sector_scale;
    top_z = include_outer_lip ? (chamber_top_z + housing_split_lip) : chamber_top_z;

    difference(convexity = 10) {
        intersection() {
            union() {
                dynamic_conductor_ring(
                    wall_add = wall_thickness,
                    z_bot = 0,
                    z_h = top_z
                );

                technic_lug_outer(
                    z_bot = 0,
                    z_top = chamber_top_z,
                    rad_grow = 0,
                    inner_anchor_add = wall_thickness - 1.2
                );

                for (p = outlet_ports) {
                    stub_l = (len(p) > 4) ? p[4] : export_port_stub;
                    noz_l  = (len(p) > 5) ? p[5] : nozzle_straight_len;
                    b_d = port_bore_d(p[1]);
                    o_d = port_outer_d(p[1], b_d);
                    housing_export_port(p[0], [p[2], p[3]], b_d, is_outer = true, stub_len = stub_l, outer_d = o_d);
                    curved_outlet_pipe(p[0], [p[2], p[3]], b_d, is_outer = true, stub_len = stub_l, outer_d = o_d, nozzle_len = noz_l);
                    if (pipe_support_wall_t > 0) {
                        outlet_pipe_support_wall(p[0], [p[2], p[3]], b_d, stub_len = stub_l, outer_d = o_d, nozzle_len = noz_l);
                    }
                }
            }
            // Cut connecting pipes flush at housing bottom (z = 0) for flat-bed 3D printing
            translate([-250, -250, 0])
                cube([500, 500, top_z + 50]);
        }

        filleted_volute_cavity(include_outer_lip = include_outer_lip);

        if (include_outer_lip) {
            technic_lug_outer(
                z_bot = chamber_top_z - 0.05,
                z_top = top_z + 0.3,
                rad_grow = arm_cutout_clearance,
                inner_anchor_add = lid_outer_wall_add
            );
        }

        technic_lug_bores(z_bot = 0, z_top = chamber_top_z);

        // Motor bell clearance bore starting right at `motor_mount_z`
        translate([0, 0, motor_mount_z])
            cylinder(h = max(0.5, impeller_bot_z - motor_mount_z - 0.4), d = motor_bell_od + 1.6);

        // Center C-clip relief & 4x M2 mount holes + bottom counterbores + cooling vents
        translate([0, 0, -0.5])
            cylinder(h = motor_mount_z + 1.0, d = motor_center_hole_d);

        for (mx = [-half_sq, half_sq]) {
            for (my = [-half_sq, half_sq]) {
                translate([mx, my, -0.5])
                    cylinder(h = motor_mount_z + 1.0, d = screw_d);
                if (motor_cbore_depth > 0) {
                    translate([mx, my, -0.5])
                        cylinder(h = motor_cbore_depth + 0.5, d = screw_cbore_d);
                }
            }
        }
        for (ang = wire_slot_angles) {
            rotate([0, 0, ang])
                translate([-wire_slot_w/2, wire_slot_distance, -0.5])
                    union() {
                        rotate([wire_slot_slope_deg, 0, 0])
                        hull() {
                            cube([wire_slot_w+1.0, wire_slot_h+1.0, wire_slot_h+1.0]);
                            translate([0,0,tan(wire_slot_slope_deg) * motor_mount_z + 3.0]) 
                                cube([wire_slot_w+1.4, wire_slot_h+1.4, wire_slot_h+1.4]);

                        }
                        // Wire routing slot at bottom of housing base
                        cube([wire_slot_w, wire_slot_l, wire_slot_h ]);
                    }
        }


        // Outlet bores
        for (p = outlet_ports) {
            stub_l = (len(p) > 4) ? p[4] : export_port_stub;
            noz_l  = (len(p) > 5) ? p[5] : nozzle_straight_len;
            b_d = port_bore_d(p[1]);
            o_d = port_outer_d(p[1], b_d);
            housing_export_port(p[0], [p[2], p[3]], b_d, is_outer = false, stub_len = stub_l, outer_d = o_d);
            curved_outlet_pipe(p[0], [p[2], p[3]], b_d, is_outer = false, stub_len = stub_l, outer_d = o_d, nozzle_len = noz_l);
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
            cube([(r_imp_max + 5) * 2, r_imp_max + 5, max(impeller_height, hub_height + nose_cone_height) + 5]);
    }
} else if (part_to_render == "impeller_print") {
    impeller_rotor_core(shroud_inset = use_impeller_shroud ? 0.35 : 0.0);

    if (use_impeller_shroud) {
        translate([impeller_od + 12, 0, impeller_height + shroud_thickness * 0.5])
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