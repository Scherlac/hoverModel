// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Architecture:
//   1. Housing Wall Export Ports: Clean tangential cylindrical ports with
//      internal funnel cutouts into the volute scroll.
//   2. Curved Outlet Pipes: Constant-diameter circular-arc pipes sweeping
//      smoothly from each cylindrical export port to [horizontal_yaw, vertical_pitch].
// ==========================================

// --- Render Mode ---
// Options: "cutaway", "assembly", "housing", "impeller", "impeller_print"
part_to_render = "housing";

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
wire_slot_w = 5.5;
wire_slot_h = 2.5;

// --- Four Tangential Air Outlets & Curved Pipe Angles ---
// Start azimuths on volute (12:00 = +Y = 90 deg, CCW swirl)
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)

// Configurable final pipe exit angles: [horizontal_yaw_deg, vertical_pitch_deg]
//   horizontal_yaw_deg: 0 = pure tangential, + = bends radially outward, - = bends inward
//   vertical_pitch_deg: 0 = level horizontal, - = bends downward (into skirt), + = upward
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
export_port_stub    = 3.0;    // Length of straight cylindrical export port on housing wall (mm)
pipe_bend_radius    = 11.0;   // Centerline bend radius of the curved outlet pipe (mm)
nozzle_straight_len = 7.0;    // Straight cylindrical nozzle tip length after curve (mm)

$fn = 96;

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

module single_3d_blade(v_steps = 26, w_steps = 12, shroud_inset = 0) {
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
    steps = 28;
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
    hub_steps = 28;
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
                    single_3d_blade(v_steps = 26, w_steps = 12, shroud_inset = shroud_inset);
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
    (idx == 0) ? 0.72 : // 300 -> 30 (feeds small 2:00 port)
    (idx == 1) ? 0.72 : // 30 -> 150 (feeds small 10:00 port)
    (idx == 2) ? 1.15 : // 150 -> 240 (feeds large 7:00 port)
                 1.15;  // 240 -> 300 (feeds large 5:00 port)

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
    seg = 240;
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
// Module 3: Housing Export Port + Curved Cylindrical Pipe
// ==========================================
module housing_upper_cap(wall_add = 0) {
    steps = 28;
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

// Helper: compute curved pipe centerline point & tangent angles at parameter s in [0..1]
// Sweeps a smooth circular arc from (0,0,0) heading +X to final [yaw_deg, pitch_deg]
function pipe_arc_pos(s, yaw_deg, pitch_deg, R_arc) =
    let(
        yaw_rad   = yaw_deg * PI / 180,
        pitch_rad = pitch_deg * PI / 180,
        // Horizontal circular arc in XY (bending outward toward -Y for positive yaw_deg)
        x_xy = (abs(yaw_deg) < 0.1)
               ? R_arc * s
               : (R_arc / abs(yaw_rad)) * sin(abs(yaw_deg) * s),
        y_xy = (abs(yaw_deg) < 0.1)
               ? 0
               : -sign(yaw_deg) * (R_arc / abs(yaw_rad)) * (1 - cos(abs(yaw_deg) * s)),
        // Scale XY projection by cos(pitch) and apply smooth vertical arc in Z
        z_arc = (abs(pitch_deg) < 0.1)
                ? 0
                : sign(pitch_deg) * (R_arc / max(abs(pitch_rad), 0.1)) * (1 - cos(abs(pitch_deg) * s))
    )
    [x_xy * cos(pitch_deg * s * 0.5), y_xy * cos(pitch_deg * s * 0.5), z_arc];

// 1) Cylindrical Export Port on the Housing Wall + Internal Funnel Cutout
module housing_export_port(start_angle_deg, bore_d, is_outer) {
    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    port_z = (chamber_bot_z + chamber_top_z) / 2;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);

    // Center of the cylindrical port sits cleanly outside the volute scroll wall
    y_port = -(r_peak + wall_thickness * 0.5 + bore_d * 0.35);

    rotate([0, 0, start_angle_deg + 90]) {
        if (is_outer) {
            // Cylindrical export port collar extending out of the housing wall
            translate([-2.0, y_port, port_z])
                rotate([0, 90, 0])
                    cylinder(h = export_port_stub + 2.0, d = d);
        } else {
            // Smooth conical funnel cutout inside the volute wall connecting into the cylinder bore
            hull() {
                // Inside volute mouth (slightly flared cone opening into scroll)
                translate([-1.5, -(r_peak - (r_peak - r_imp_max) * 0.45), port_z])
                    rotate([0, 90, 0])
                        cylinder(h = 0.2, d = bore_d * 1.25);

                // Cylindrical port bore entry at housing wall
                translate([1.5, y_port, port_z])
                    rotate([0, 90, 0])
                        cylinder(h = 0.2, d = bore_d);
            }
            // Cylindrical bore through the export port stub
            translate([1.4, y_port, port_z])
                rotate([0, 90, 0])
                    cylinder(h = export_port_stub - 1.0, d = bore_d);
        }
    }
}

// 2) Smooth Curved Cylindrical Pipe connected to the Housing Export Port
module curved_outlet_pipe(start_angle_deg, exit_angles, bore_d, is_outer) {
    yaw_end   = exit_angles[0];
    pitch_end = exit_angles[1];
    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    port_z = (chamber_bot_z + chamber_top_z) / 2;
    r_peak = conductor_inner_r(start_angle_deg - 1.5);
    y_port = -(r_peak + wall_thickness * 0.5 + bore_d * 0.35);

    // Scale bend radius proportionally to total turn angle so sharp turns stay smooth
    turn_mag = max(abs(yaw_end), abs(pitch_end));
    arc_len  = max(6.0, pipe_bend_radius * (turn_mag / 45.0));
    steps    = 20;

    rotate([0, 0, start_angle_deg + 90]) {
        translate([export_port_stub, y_port, port_z]) {
            // Smooth constant-diameter circular-arc pipe sweep
            for (i = [0 : steps - 1]) {
                s0 = i / steps;
                s1 = (i + 1) / steps;

                p0 = pipe_arc_pos(s0, yaw_end, pitch_end, arc_len);
                p1 = pipe_arc_pos(s1, yaw_end, pitch_end, arc_len);

                hull() {
                    translate(p0)
                        rotate([0, -pitch_end * s0, -yaw_end * s0])
                            rotate([0, 90, 0])
                                cylinder(h = 0.15, d = d, center = true);

                    translate(p1)
                        rotate([0, -pitch_end * s1, -yaw_end * s1])
                            rotate([0, 90, 0])
                                cylinder(h = 0.15, d = d, center = true);
                }
            }

            // Straight cylindrical nozzle tip at the end of the curved pipe
            p_end = pipe_arc_pos(1.0, yaw_end, pitch_end, arc_len);
            translate(p_end) {
                rotate([0, -pitch_end, -yaw_end]) {
                    rotate([0, 90, 0]) {
                        cylinder(h = nozzle_straight_len + (is_outer ? 0 : 1.5), d = d);
                    }
                }
            }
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
        // 1. Dynamic expanding volute inner air channel
        dynamic_conductor_ring(
            wall_add = 0,
            z_bot = chamber_bot_z,
            z_h = conductor_height
        );

        // 2. Open upper impeller & shroud clearance space
        translate([0, 0, chamber_top_z - 0.5])
            cylinder(h = (impeller_top_z - chamber_top_z) + 0.5,
                     r1 = r_shroud_out + shroud_running_gap + shroud_thickness,
                     r2 = r_shroud_in + shroud_running_gap);

        // 3. Top bellmouth intake bore with smooth entry flare
        translate([0, 0, impeller_top_z - 0.5])
            cylinder(h = intake_bell_h + 1.5,
                     d1 = shroud_eye_id + 2 * shroud_running_gap,
                     d2 = shroud_eye_id + 2 * shroud_running_gap + 3.5);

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

        // 7. Cylindrical export port funnel cutouts + curved pipe bores (inner)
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
// Assembly & Render Selection
// ==========================================
if (part_to_render == "impeller") {
    cyclone_impeller();
} else if (part_to_render == "impeller_print") {
    impeller_rotor_core(shroud_inset = 0.35);
    translate([impeller_od + 12, 0, impeller_height + shroud_thickness * 0.5])
        rotate([180, 0, 0])
            impeller_shroud_ring();
} else if (part_to_render == "housing") {
    blower_housing();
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
        translate([-60, -60, -5])
            cube([120, 60, intake_top_z + 10]);
    }
}