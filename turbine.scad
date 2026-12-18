// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready, Fast CSG / Zero Tree Overflow)
// Render Modes:
//   "cutaway"          - Full assembly cross-section
//   "assembly"         - Full assembled blower + impeller
//   "housing"          - Complete housing (1-piece view)
//   "housing_cutaway"  - Housing-only cross-section
//   "housing_print"    - 2-piece PETG print layout (Base Volute + Top Shroud Lid)
//   "impeller"         - Complete impeller (1-piece view)
//   "impeller_cutaway" - Impeller-only cross-section
//   "impeller_print"   - 2-piece PETG print layout (Rotor Core + Flipped Shroud Ring)
// ==========================================

// --- Render Mode ---
part_to_render = "housing_print";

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
impeller_od = 66.0;           // Outer tip diameter of impeller (mm)
impeller_height = 17.5;       // Total impeller height from backplate to inducer eye (mm)
impeller_disc_t = 1.6;        // Bottom carrier backplate thickness (mm)
hub_cap_t = 2.6;              // Reinforced T-mount top cap thickness (mm)

num_blades = 10;              // Number of 3D blades
blade_t_root = 1.25;          // Blade thickness at hub (mm)
blade_t_tip  = 0.95;          // Blade thickness at shroud/tip (mm)

inducer_lean_deg     = 26.0;  // Forward pitch lean at top intake eye (scoops axial air)
exducer_sweep_deg    = 38.0;  // Backward sweep at outer discharge rim (CCW rotation)
blade_camber_deg     = 10.0;  // Smooth mid-span curvature
inducer_hub_r_add    = 1.2;   // Top hub cap radius margin outside motor cup wall (mm)

shroud_eye_id = 37.0;         // Intake eye inner diameter at top of impeller (mm)
shroud_outer_ratio = 0.90;    // Upper shroud covers 90% of impeller OD
shroud_exit_z_ratio = 0.48;   // Height ratio where upper impeller shroud ends
shroud_thickness = 1.2;       // Upper impeller shroud wall thickness (mm)

// --- Contour-Hugging Clearance & Smooth Volute Conductor ---
shroud_running_gap = 1.0;     // Tight running clearance between spinning shroud & housing (mm)
backplate_z_gap    = 1.0;     // Axial clearance under impeller backplate (mm)
conductor_base_gap = 2.2;     // Radial gap right after cutwater tongue (mm)
conductor_expansion = 6.2;    // Dynamic radial expansion into each tangential outlet (mm)
conductor_height   = 11.5;    // Height of outer volute collector channel (mm)
tongue_blend_deg   = 14.0;    // Smooth rounded cutwater tongue blend angle (deg)

wall_thickness = 1.8;         // Housing outer wall thickness (mm)
base_pedestal_h = 4.0;        // Thickness of bottom motor mounting plate (mm)
intake_bell_h = 5.0;          // Smooth bellmouth entry height above impeller eye (mm)
housing_split_lip = 1.2;      // Interlocking alignment lip height for 2-piece housing print (mm)
wire_slot_w = 5.5;
wire_slot_h = 2.5;

// --- Four Tangential Air Outlets & Curved Pipe Angles ---
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)

// Configurable final pipe exit angles: [horizontal_yaw_deg, vertical_pitch_deg]
small_outlet_exit_angles = [
    [60, 0],    // 10:00 small outlet: [horizontal, vertical]
    [110, 0]    //  2:00 small outlet: [horizontal, vertical]
];
large_outlet_exit_angles = [
    [20, -25],  //  7:00 large outlet: [horizontal, vertical]
    [110, -25]  //  5:00 large outlet: [horizontal, vertical]
];

small_outlet_id     = 6.5;
large_outlet_id     = 9.5;
export_port_stub    = 3.5;    // Length of straight cylindrical export port on housing wall (mm)
pipe_bend_radius    = 11.0;   // Centerline bend radius of the curved outlet pipe (mm)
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

r_imp_max = impeller_od / 2;                               // 33.0 mm
r_shroud_in  = shroud_eye_id / 2;                          // 18.5 mm
r_shroud_out = r_imp_max * shroud_outer_ratio;             // 29.7 mm
z_shroud_out = impeller_height * shroud_exit_z_ratio;      // 8.4 mm

chamber_bot_z = impeller_bot_z - backplate_z_gap;          // 5.7 mm
chamber_top_z = chamber_bot_z + conductor_height;          // 17.2 mm
intake_top_z  = impeller_top_z + intake_bell_h;            // 29.2 mm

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
function blade_point(v, w, side, shroud_inset = 0) =
    let(
        w_eff = (w == 0) ? -0.025 : w,
        r_h = hub_r_profile(v),
        z_h = hub_z_profile(v),

        r_s = (v <= 0.82)
              ? shroud_r_profile(v / 0.82)
              : r_shroud_out + (r_imp_max - r_shroud_out) * ((v - 0.82) / 0.18),
        z_s_raw = (v <= 0.82)
              ? shroud_z_profile(v / 0.82)
              : z_shroud_out * (1 - 0.35 * ((v - 0.82) / 0.18)),

        z_s = (v <= 0.82) ? (z_s_raw - shroud_inset) : z_s_raw,

        r_base = r_h + (r_s - r_h) * w_eff,
        z_base = z_h + (z_s - z_h) * w_eff,

        theta_inducer = inducer_lean_deg * w * pow(1 - v, 1.6),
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
// Module 1: Impeller Assembly & 2-Piece Print Parts
// ==========================================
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

        for (ang = [45, 135, 225, 315]) {
            translate([(motor_tmount_pitch / 2) * cos(ang),
                       (motor_tmount_pitch / 2) * sin(ang),
                       hub_height - hub_cap_t - 0.5])
                cylinder(h = hub_cap_t + 1.5, d = motor_screw_d);
        }

        for (ang = [0, 90, 180, 270]) {
            translate([6.8 * cos(ang), 6.8 * sin(ang), hub_height - hub_cap_t - 0.5])
                cylinder(h = hub_cap_t + 1.5, d = 2.4);
        }
    }
}

module cyclone_impeller() {
    union() {
        impeller_rotor_core(shroud_inset = 0);
        impeller_shroud_ring();
    }
}

// ==========================================
// Module 2: Smooth Dynamic Volute Conductor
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

// ==========================================
// Module 3: Fast Polyhedron Pipe Sweep + Export Ports
// ==========================================
module housing_upper_cap(wall_add = 0) {
    steps = 24;
    gap = shroud_running_gap + shroud_thickness + wall_add;
    max_outer_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15 + wall_add + 3.0;
    r_eye = r_shroud_in + shroud_running_gap + wall_add;

    pts = concat(
        [[r_eye, intake_top_z]],
        [for (i = [0 : steps])
            let(
                u = i / steps,
                r = shroud_r_profile(u) + gap,
                z = impeller_bot_z + shroud_z_profile(u) + shroud_running_gap + wall_add * 0.6
            )
            [r, z]
        ],
        [[max_outer_r, chamber_top_z + wall_add]],
        [[max_outer_r, chamber_top_z - 0.1]],
        [for (i = [steps : -1 : 0])
            let(
                u = i / steps,
                r = shroud_r_profile(u) + shroud_running_gap + shroud_thickness,
                z = impeller_bot_z + shroud_z_profile(u) + shroud_running_gap
            )
            [r, z]
        ],
        [[r_shroud_in + shroud_running_gap, intake_top_z]]
    );
    rotate_extrude(convexity = 4)
        polygon(points = pts);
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

// 3D rotation helper for local ring points [0, rad*cos(a), rad*sin(a)] rotated by [0, -pitch, -yaw]
function rot_ring_pt(rad, ang_c, yaw, pitch, pos) =
    let(
        y0 = rad * cos(ang_c),
        z0 = rad * sin(ang_c),
        // Rotate around Y by -pitch (pitch > 0 tilts +X toward +Z)
        x1 = -z0 * sin(pitch),
        y1 = y0,
        z1 = z0 * cos(pitch),
        // Rotate around Z by -yaw (yaw > 0 tilts +X toward -Y)
        x2 = x1 * cos(yaw) + y1 * sin(yaw),
        y2 = -x1 * sin(yaw) + y1 * cos(yaw),
        z2 = z1
    )
    [pos[0] + x2, pos[1] + y2, pos[2] + z2];

// Single-Polyhedron Curved Pipe Sweep (1 CSG node instead of 22 hull() nodes!)
module fast_swept_pipe(diam, yaw_end, pitch_end, arc_len, straight_len, steps = 20, segs = 36) {
    rad = diam / 2;
    p_end = pipe_arc_pos(1.0, yaw_end, pitch_end, arc_len);
    // Direction unit vector at end of arc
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

    // Total rings: 0..steps along arc, plus 1 final ring at p_tip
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
        // Center points for start and end caps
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

// 1) Seamless Cylindrical Export Port on the Housing Wall + Internal Funnel Cutout
module housing_export_port(start_angle_deg, bore_d, is_outer) {
    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    port_z = (chamber_bot_z + chamber_top_z) / 2;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_port = -(r_peak + wall_thickness - d / 2);

    rotate([0, 0, start_angle_deg + 90]) {
        if (is_outer) {
            hull() {
                translate([-bore_d * 0.55, -(r_peak - bore_d * 0.25), port_z])
                    sphere(d = d * 0.92, $fn = 28);

                translate([export_port_stub, y_port, port_z])
                    rotate([0, 90, 0])
                        cylinder(h = 0.2, d = d, $fn = 36);
            }
        } else {
            hull() {
                translate([-bore_d * 0.45, -(r_peak - (r_peak - r_imp_max) * 0.48), port_z])
                    rotate([0, 90, 0])
                        cylinder(h = 0.2, d = bore_d * 1.28, $fn = 36);

                translate([1.2, y_port, port_z])
                    rotate([0, 90, 0])
                        cylinder(h = 0.2, d = bore_d, $fn = 36);
            }
            translate([1.1, y_port, port_z])
                rotate([0, 90, 0])
                    cylinder(h = export_port_stub - 0.9, d = bore_d, $fn = 36);
        }
    }
}

// 2) Smooth Curved Cylindrical Pipe connected directly to the Housing Export Port
module curved_outlet_pipe(start_angle_deg, exit_angles, bore_d, is_outer) {
    yaw_end   = exit_angles[0];
    pitch_end = exit_angles[1];
    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    port_z = (chamber_bot_z + chamber_top_z) / 2;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_port = -(r_peak + wall_thickness - (bore_d + 2 * wall_thickness) / 2);

    turn_mag = max(abs(yaw_end), abs(pitch_end));
    arc_len  = max(6.0, pipe_bend_radius * (turn_mag / 45.0));

    rotate([0, 0, start_angle_deg + 90]) {
        translate([export_port_stub - 0.1, y_port, port_z]) {
            fast_swept_pipe(
                diam = d,
                yaw_end = yaw_end,
                pitch_end = pitch_end,
                arc_len = arc_len,
                straight_len = nozzle_straight_len + (is_outer ? 0.1 : 1.6),
                steps = 20,
                segs = 36
            );
        }
    }
}

module blower_housing() {
    half_sq = motor_mount_sq / 2;
    max_volute_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15;

    difference() {
        union() {
            // 1. Motor pedestal column
            cylinder(h = chamber_bot_z + wall_thickness, d = motor_bell_od + 2 * wall_thickness + 3.0);

            // 2. Dynamic expanding volute collector outer shell
            dynamic_conductor_ring(
                wall_add = wall_thickness,
                z_bot = chamber_bot_z - wall_thickness,
                z_h = conductor_height + 2 * wall_thickness
            );

            // 3. Open contour-hugging upper shroud + bellmouth
            intersection() {
                housing_upper_cap(wall_add = wall_thickness);
                dynamic_conductor_ring(
                    wall_add = wall_thickness,
                    z_bot = chamber_top_z - 1.0,
                    z_h = intake_top_z - chamber_top_z + 5.0
                );
            }

            // 4. Cylindrical export ports on housing wall + connected curved pipes (outer)
            for (idx = [0 : len(small_outlet_angles) - 1]) {
                housing_export_port(small_outlet_angles[idx], small_outlet_id, is_outer = true);
                curved_outlet_pipe(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = true);
            }
            for (idx = [0 : len(large_outlet_angles) - 1]) {
                housing_export_port(large_outlet_angles[idx], large_outlet_id, is_outer = true);
                curved_outlet_pipe(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = true);
            }
        }

        // --- Internal Cavities ---
        dynamic_conductor_ring(
            wall_add = 0,
            z_bot = chamber_bot_z,
            z_h = conductor_height
        );

        translate([0, 0, chamber_top_z - 0.5])
            cylinder(h = (impeller_top_z - chamber_top_z) + 0.5,
                     r1 = r_shroud_out + shroud_running_gap + shroud_thickness,
                     r2 = r_shroud_in + shroud_running_gap);

        translate([0, 0, impeller_top_z - 0.5])
            cylinder(h = intake_bell_h + 1.5,
                     d1 = shroud_eye_id + 2 * shroud_running_gap,
                     d2 = shroud_eye_id + 2 * shroud_running_gap + 3.5);

        translate([0, 0, base_pedestal_h])
            cylinder(h = impeller_bot_z - base_pedestal_h - 0.6, d = motor_bell_od + 1.6);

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

        translate([-wire_slot_w / 2, -(max_volute_r + 4), -0.5])
            cube([wire_slot_w, max_volute_r + 4, wire_slot_h + 0.5]);

        for (idx = [0 : len(small_outlet_angles) - 1]) {
            housing_export_port(small_outlet_angles[idx], small_outlet_id, is_outer = false);
            curved_outlet_pipe(small_outlet_angles[idx], small_outlet_exit_angles[idx], small_outlet_id, is_outer = false);
        }
        for (idx = [0 : len(large_outlet_angles) - 1]) {
            housing_export_port(large_outlet_angles[idx], large_outlet_id, is_outer = false);
            curved_outlet_pipe(large_outlet_angles[idx], large_outlet_exit_angles[idx], large_outlet_id, is_outer = false);
        }
    }
}

// ==========================================
// 2-Piece PETG Print Layout for Housing
// Uses render() caching so F5 preview never overflows the CSG tree!
// ==========================================
module housing_print_parts() {
    max_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15 + wall_thickness + 40;

    // 1. Bottom Volute Base
    difference() {
        render(convexity = 6) blower_housing();
        translate([-max_r, -max_r, chamber_top_z])
            cube([max_r * 2, max_r * 2, intake_top_z + 10]);
        difference() {
            translate([-max_r, -max_r, chamber_top_z - housing_split_lip])
                cube([max_r * 2, max_r * 2, housing_split_lip + 0.2]);
            dynamic_conductor_ring(
                wall_add = wall_thickness * 0.5,
                z_bot = chamber_top_z - housing_split_lip - 0.5,
                z_h = housing_split_lip + 1.0
            );
        }
    }

    // 2. Top Shroud & Bellmouth Lid (flipped upside-down flat on build plate)
    translate([r_imp_max * 2 + 35, 0, intake_top_z])
        rotate([180, 0, 0])
            difference() {
                render(convexity = 6) blower_housing();
                translate([-max_r, -max_r, -10])
                    cube([max_r * 2, max_r * 2, chamber_top_z - housing_split_lip + 10]);
                intersection() {
                    translate([-max_r, -max_r, chamber_top_z - housing_split_lip - 0.2])
                        cube([max_r * 2, max_r * 2, housing_split_lip + 0.2]);
                    dynamic_conductor_ring(
                        wall_add = wall_thickness * 0.5 + 0.15,
                        z_bot = chamber_top_z - housing_split_lip - 0.5,
                        z_h = housing_split_lip + 1.0
                    );
                }
            }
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
            cube([(r_imp_max + 5) * 2, r_imp_max + 5, impeller_height + 5]);
    }
} else if (part_to_render == "impeller_print") {
    impeller_rotor_core(shroud_inset = 0.35);
    translate([impeller_od + 12, 0, impeller_height + shroud_thickness * 0.5])
        rotate([180, 0, 0])
            impeller_shroud_ring();
} else if (part_to_render == "housing") {
    blower_housing();
} else if (part_to_render == "housing_cutaway") {
    difference() {
        blower_housing();
        translate([-85, -85, -5])
            cube([170, 85, intake_top_z + 10]);
    }
} else if (part_to_render == "housing_print") {
    housing_print_parts();
} else if (part_to_render == "assembly") {
    blower_housing();
    color("Orange", 0.9)
        translate([0, 0, impeller_bot_z])
            cyclone_impeller();
} else if (part_to_render == "cutaway") {
    difference() {
        union() {
            blower_housing();
            color("Orange", 0.9)
                translate([0, 0, impeller_bot_z])
                    cyclone_impeller();
        }
        translate([-85, -85, -5])
            cube([170, 85, intake_top_z + 10]);
    }
}