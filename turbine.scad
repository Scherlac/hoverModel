// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Upgrade:
//   - Smooth lofted transitions from the rectangular volute channel into each
//     circular tangential outlet (eliminates hard 90-degree wall-to-pipe step)
//   - Rounded cutwater tongues & filleted volute corners for smooth airflow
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

// Horizontal & Vertical Blade Bending (Inducer -> Exducer S-Curve):
inducer_lean_deg     = 26.0;  // Forward pitch lean at top intake eye (scoops axial air)
exducer_sweep_deg    = 38.0;  // Backward sweep at outer discharge rim (CCW rotation)
blade_camber_deg     = 10.0;  // Smooth mid-span curvature
inducer_hub_r_add    = 1.2;   // Top hub cap radius margin outside motor cup wall (mm)

// Shroud & Intake Eye Geometry:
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
transition_len     = 9.0;     // Length of smooth lofted volute-to-pipe funnel (mm)

wall_thickness = 1.8;         // Housing outer wall thickness (mm)
base_pedestal_h = 4.0;        // Thickness of bottom motor mounting plate (mm)
intake_bell_h = 5.0;          // Smooth bellmouth entry height above impeller eye (mm)
wire_slot_w = 5.5;
wire_slot_h = 2.5;

// --- Four Tangential Air Outlets (Exact Azimuth of Tangent Contact on Volute) ---
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)
small_outlet_id = 6.5;
large_outlet_id = 9.5;
outlet_length = 14.0;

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
// Module 2: Smooth Dynamic Volute Conductor (Rounded Cutwaters)
// ==========================================
function sector_scale(idx) =
    (idx == 0) ? 0.72 : // 300 -> 30 (feeds small 2:00 port)
    (idx == 1) ? 0.72 : // 30 -> 150 (feeds small 10:00 port)
    (idx == 2) ? 1.15 : // 150 -> 240 (feeds large 7:00 port)
                 1.15;  // 240 -> 300 (feeds large 5:00 port)

// Smooth cosine-rounded cutwater tongue over tongue_blend_deg
// Eliminates the sharp 90-degree vertical corner inside the scroll!
function smooth_sector_val(u, s_prev, s_curr, blend_frac) =
    (u < blend_frac)
        ? let(t = 0.5 * (1 - cos(180 * (u / blend_frac))))
          s_prev * (1 - t)
        : let(u_exp = (u - blend_frac) / (1 - blend_frac))
          s_curr * pow(u_exp, 0.85);

function conductor_inner_r(ang_deg) =
    let(
        t0 = 32.0,
        t1 = 152.0,
        t2 = 242.0,
        t3 = 302.0,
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
// Module 3: Open Contour-Hugging Shroud & Lofted Diffuser Ports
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

// Helper: rounded-rectangle / stadium cross-section matching the volute channel height & width
module volute_mouth_profile(w, h, corner_r) {
    cr = min(corner_r, min(w, h) * 0.48);
    hull() {
        for (dy = [-(w/2 - cr), (w/2 - cr)]) {
            for (dz = [-(h/2 - cr), (h/2 - cr)]) {
                translate([0, dy, dz])
                    sphere(r = cr, $fn = 24);
            }
        }
    }
}

// Smooth Lofted Volute-to-Pipe Outlet:
// Transitions seamlessly from the full volute cross-section (rectangular with filleted corners)
// into the circular tangential outlet pipe using a multi-stage hull() loft!
module outlet_port(angle_deg, bore_d, is_outer) {
    w_add = is_outer ? 2 * wall_thickness : 0;
    d = bore_d + w_add;
    port_z = (chamber_bot_z + chamber_top_z) / 2;

    // Peak volute outer radius & channel radial width at this port
    r_peak = conductor_inner_r(angle_deg);
    chan_w = (r_peak - r_imp_max) + w_add;
    chan_h = conductor_height + w_add;

    // Center of the volute channel mouth vs. center of the circular outlet pipe
    y_mouth = -(r_peak + (is_outer ? wall_thickness : 0) - chan_w / 2);
    y_pipe  = -(r_peak - (bore_d / 2) - 0.1);

    // Loft stations along +X (tangential exit direction)
    x_start = -bore_d * 0.35;
    x_mid   = transition_len * 0.45;
    x_end   = transition_len;
    pipe_len = outlet_length - transition_len + (is_outer ? 0 : 1.5);

    rotate([0, 0, angle_deg + 90]) {
        // Stage 1: Full volute channel mouth -> intermediate oval/stadium diffuser
        hull() {
            translate([x_start, y_mouth, port_z])
                volute_mouth_profile(w = chan_w * 0.96, h = chan_h * 0.96, corner_r = 2.2);

            translate([x_mid, (y_mouth + y_pipe) / 2, port_z])
                volute_mouth_profile(w = (chan_w + d) / 2, h = (chan_h + d) / 2, corner_r = d * 0.35);
        }

        // Stage 2: Intermediate diffuser -> pure circular tangential nozzle
        hull() {
            translate([x_mid, (y_mouth + y_pipe) / 2, port_z])
                volute_mouth_profile(w = (chan_w + d) / 2, h = (chan_h + d) / 2, corner_r = d * 0.35);

            translate([x_end, y_pipe, port_z])
                rotate([0, 90, 0])
                    cylinder(h = 0.2, d = d);
        }

        // Stage 3: Straight circular outlet nozzle extension
        translate([x_end, y_pipe, port_z]) {
            rotate([0, 90, 0]) {
                cylinder(h = max(0.5, pipe_len), d = d);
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

            // 3. Open contour-hugging upper shroud + bellmouth (trimmed cleanly to volute wall)
            intersection() {
                housing_upper_cap(wall_add = wall_thickness);
                dynamic_conductor_ring(
                    wall_add = wall_thickness,
                    z_bot = chamber_top_z - 1.0,
                    z_h = intake_top_z - chamber_top_z + 5.0
                );
            }

            // 4. Four smooth-lofted tangential outlet ports
            for (a = small_outlet_angles) outlet_port(a, small_outlet_id, is_outer = true);
            for (a = large_outlet_angles) outlet_port(a, large_outlet_id, is_outer = true);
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

        // 7. Smooth-lofted outlet bores
        for (a = small_outlet_angles) outlet_port(a, small_outlet_id, is_outer = false);
        for (a = large_outlet_angles) outlet_port(a, large_outlet_id, is_outer = false);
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