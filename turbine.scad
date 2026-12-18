// ==========================================
// High-Efficiency 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Fixes:
//   1. Seamless Parabolic Hub (zero horizontal shelf/ledge)
//   2. True Inducer-to-Exducer 3D Blades (matches turbocharger reference wheels:
//      axial-pitched inducer at intake -> smooth S-curve backward-swept exducer)
//   3. Zero-stairstep smooth blade top edges
//   4. 100% Unobstructed Tangential Volute Outlets (pipes exit directly from volute peaks)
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

num_blades = 10;              // 10 main 3D blades (or 12 for higher static pressure)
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

// --- Contour-Hugging Clearance & Dynamic Outer Volute Conductor ---
shroud_running_gap = 1.0;     // Tight running clearance between spinning shroud & housing (mm)
backplate_z_gap    = 1.0;     // Axial clearance under impeller backplate (mm)
conductor_base_gap = 2.2;     // Radial gap right after cutwater tongue (mm)
conductor_expansion = 6.0;    // Dynamic radial expansion into each tangential outlet (mm)
conductor_height   = 11.5;    // Height of outer volute collector channel (mm)

wall_thickness = 1.8;         // Housing outer wall thickness (mm)
base_pedestal_h = 4.0;        // Thickness of bottom motor mounting plate (mm)
intake_bell_h = 5.0;          // Smooth bellmouth entry height above impeller eye (mm)
wire_slot_w = 5.5;
wire_slot_h = 2.5;

// --- Four Tangential Air Outlets (12:00 = +Y = 90 deg, CCW swirl) ---
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)
small_outlet_id = 6.5;
large_outlet_id = 9.5;
outlet_length = 12.0;

$fn = 96;

// ==========================================
// Derived Coordinates (Strictly Synchronized)
// ==========================================
hub_id = motor_bell_od + 2 * motor_radial_gap;          // 22.4 mm inner cup over motor
hub_wall_t = 1.4;
r_hub_top = (hub_id / 2) + hub_wall_t + inducer_hub_r_add; // 13.8 mm seamless top cap radius
hub_height = impeller_height * 0.88;                    // 15.4 mm central hub height

motor_top_z = base_pedestal_h + motor_height;           // 19.5 mm
impeller_hub_top_z = motor_top_z + hub_cap_t;           // 22.1 mm
impeller_bot_z = impeller_hub_top_z - hub_height;       // 6.7 mm
impeller_top_z = impeller_bot_z + impeller_height;      // 24.2 mm

r_imp_max = impeller_od / 2;                            // 33.0 mm
r_shroud_in  = shroud_eye_id / 2;                       // 18.5 mm
r_shroud_out = r_imp_max * shroud_outer_ratio;          // 29.7 mm
z_shroud_out = impeller_height * shroud_exit_z_ratio;   // 8.4 mm

chamber_bot_z = impeller_bot_z - backplate_z_gap;       // 5.7 mm
chamber_top_z = chamber_bot_z + conductor_height;       // 17.2 mm
intake_top_z  = impeller_top_z + intake_bell_h;         // 29.2 mm

// ==========================================
// Seamless Meridional Hub & Shroud Profiles
// ==========================================
// Continuous smooth curve from top hub cap (r_hub_top, hub_height)
// all the way to the outer backplate rim (r_imp_max, impeller_disc_t) -> ZERO horizontal shelf!
function hub_r_profile(u) =
    r_hub_top + (r_imp_max - r_hub_top) * pow(u, 1.35);

function hub_z_profile(u) =
    impeller_disc_t + (hub_height - impeller_disc_t) * pow(1 - u, 2.35);

// Shroud inner surface curve (sweeps smoothly from intake eye down to discharge)
function shroud_r_profile(u) =
    r_shroud_in + (r_shroud_out - r_shroud_in) * pow(u, 1.15);

function shroud_z_profile(u) =
    impeller_height - (impeller_height - z_shroud_out) * pow(u, 0.85);

// ==========================================
// True 3D Turbo-Style Blade Loft Generator
// ==========================================
// v in [0..1]: meridional flow path (0 = top intake inducer, 1 = outer rim exducer)
// w in [0..1]: spanwise direction (0 = hub surface, 1 = shroud inner surface)
function blade_point(v, w, side, shroud_inset = 0) =
    let(
        // Hub contour point (embed slightly into hub at w=0 for solid manifold union)
        w_eff = (w == 0) ? -0.025 : w,
        r_h = hub_r_profile(v),
        z_h = hub_z_profile(v),

        // Shroud contour point (extends smoothly to outer rim past shroud exit)
        r_s = (v <= 0.82)
              ? shroud_r_profile(v / 0.82)
              : r_shroud_out + (r_imp_max - r_shroud_out) * ((v - 0.82) / 0.18),
        z_s_raw = (v <= 0.82)
              ? shroud_z_profile(v / 0.82)
              : z_shroud_out * (1 - 0.35 * ((v - 0.82) / 0.18)),

        // Apply subtle shroud seat inset only on the upper edge when rendering 2-piece print
        z_s = (v <= 0.82) ? (z_s_raw - shroud_inset) : z_s_raw,

        r_base = r_h + (r_s - r_h) * w_eff,
        z_base = z_h + (z_s - z_h) * w_eff,

        // 1. Inducer Axial-to-Radial Twist (Vertical Bending):
        // At intake (v=0), blade meets hub cap radially (w=0 -> 0 deg) and leans forward
        // at the shroud edge (w=1 -> +inducer_lean_deg) to slice into incoming axial airflow.
        theta_inducer = inducer_lean_deg * w * pow(1 - v, 1.6),

        // 2. Exducer Backward Sweep (Horizontal Bending):
        // Starts tangentially at v=0 (smooth S-curve inflection) and sweeps backward
        // toward the outer rim for high-efficiency static pressure conversion.
        theta_exducer = -exducer_sweep_deg * pow(v, 1.75),

        // 3. Smooth Airfoil Camber:
        theta_camber = -blade_camber_deg * sin(v * 180) * (0.4 + 0.6 * w),

        theta_total = theta_inducer + theta_exducer + theta_camber,

        // Smooth thickness taper from hub root to tip and leading/trailing edges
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
    // Completely continuous parabolic hub from top cap to backplate rim (zero horizontal ledge)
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
            // 1. Continuous parabolic hub + backplate
            rotate_extrude(convexity = 4)
                polygon(points = hub_profile);

            // 2. 10 True 3D Inducer-to-Exducer Blades (smooth top edges, zero stair-stepping)
            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, b * (360 / num_blades)])
                    single_3d_blade(v_steps = 26, w_steps = 12, shroud_inset = shroud_inset);
            }
        }

        // Inner hollow cavity clearing the 20.8mm rotating motor bell
        translate([0, 0, -0.5])
            cylinder(h = hub_height - hub_cap_t + 0.5, d = hub_id);

        // Center 1.60mm P1604 T-mount shaft bore
        translate([0, 0, -0.5])
            cylinder(h = hub_height + 2, d = motor_shaft_d);

        // Four M2 T-mount screw holes (5.0mm pitch) on reinforced top cap
        for (ang = [45, 135, 225, 315]) {
            translate([(motor_tmount_pitch / 2) * cos(ang),
                       (motor_tmount_pitch / 2) * sin(ang),
                       hub_height - hub_cap_t - 0.5])
                cylinder(h = hub_cap_t + 1.5, d = motor_screw_d);
        }

        // Four motor cooling extraction holes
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
// Module 2: Dynamic Outer Airflow Conductor (Aligned Volute)
// ==========================================
// Note on Tangential Geometry:
// When a pipe is placed at rotate([0,0,angle_deg]) and offset by -Y (tan_offset),
// it points in the +X (CCW tangent) direction, and its center/exit plane sits at
// roughly (angle_deg - 28 deg). Therefore, the volute spiral must reach its
// MAXIMUM radius at (angle_deg - 28 deg), and step back in at the cutwater tongue
// right AFTER the pipe exits (at angle_deg - 22 deg)!
function sector_scale(idx) =
    (idx == 0) ? 0.72 : // feeds small 2:00 port
    (idx == 1) ? 0.72 : // feeds small 10:00 port
    (idx == 2) ? 1.15 : // feeds large 7:00 port
                 1.15;  // feeds large 5:00 port

function conductor_inner_r(ang_deg) =
    let(
        // Cutwater tongue angles placed immediately downstream (CCW) of each port exit
        t0 = 30  - 20, // 10 deg
        t1 = 150 - 20, // 130 deg
        t2 = 240 - 20, // 220 deg
        t3 = 300 - 20, // 280 deg
        a  = (ang_deg % 360 + 360) % 360,

        sec = (a >= t3 || a < t0) ? 0 :
              (a >= t0 && a < t1) ? 1 :
              (a >= t1 && a < t2) ? 2 : 3,

        prog = (sec == 0) ? (((a >= t3) ? a - t3 : a + (360 - t3)) / (360 - t3 + t0)) :
               (sec == 1) ? ((a - t0) / (t1 - t0)) :
               (sec == 2) ? ((a - t1) / (t2 - t1)) :
                            ((a - t2) / (t3 - t2))
    )
    r_imp_max + conductor_base_gap + conductor_expansion * sector_scale(sec) * pow(prog, 0.85);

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
// Module 3: Contour-Hugging Shroud & Housing
// ==========================================
module housing_shroud_shell(wall_add = 0) {
    steps = 28;
    gap = shroud_running_gap + shroud_thickness + wall_add;
    max_outer_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15 + wall_add + 2.0;

    pts = concat(
        [[r_shroud_in + shroud_running_gap + wall_add, intake_top_z]],
        [for (i = [0 : steps])
            let(
                u = i / steps,
                r = shroud_r_profile(u) + gap,
                z = impeller_bot_z + shroud_z_profile(u) + shroud_running_gap + wall_add * 0.6
            )
            [r, z]
        ],
        [[max_outer_r, chamber_top_z + wall_add]],
        [[0, chamber_top_z + wall_add]],
        [[0, intake_top_z]]
    );
    rotate_extrude(convexity = 4)
        polygon(points = pts);
}

module outlet_port(angle_deg, bore_d, is_outer) {
    d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
    port_z = (chamber_bot_z + chamber_top_z) / 2;

    // Sample the maximum volute radius right at the port's exit azimuth (angle_deg - 24 deg)
    r_peak = conductor_inner_r(angle_deg - 24);

    // Align the outer wall of the bore flush inside the peak volute wall
    tan_offset = r_peak - (bore_d / 2) - 0.1;

    // Start the bore deep inside the volute pocket (-r_peak * 0.75) so it cuts
    // completely through the volute wall with zero blockage!
    start_x = -r_peak * 0.75;
    total_len = r_peak * 0.75 + (r_peak * 0.45) + outlet_length + (is_outer ? 0 : 1.5);

    rotate([0, 0, angle_deg]) {
        translate([start_x, -tan_offset, port_z]) {
            rotate([0, 90, 0]) {
                cylinder(h = total_len, d = d);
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

            // 3. Contour-hugging upper shroud + bellmouth intake (trimmed cleanly to volute contour)
            intersection() {
                difference() {
                    housing_shroud_shell(wall_add = wall_thickness);
                    translate([0, 0, -1])
                        cylinder(h = intake_top_z + 5, d = shroud_eye_id + 2 * shroud_running_gap);
                }
                dynamic_conductor_ring(
                    wall_add = wall_thickness,
                    z_bot = chamber_top_z - 1.0,
                    z_h = intake_top_z - chamber_top_z + 5.0
                );
            }

            // 4. Four tangential outlet ports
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

        // 2. Contour-hugging upper shroud inner cavity
        difference() {
            housing_shroud_shell(wall_add = 0);
            translate([0, 0, -1])
                cylinder(h = intake_top_z + 5, d = shroud_eye_id + 2 * shroud_running_gap);
        }

        // 3. Top bellmouth intake bore with smooth entry flare
        translate([0, 0, impeller_top_z - 1.0])
            cylinder(h = intake_bell_h + 2.0,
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

        // 7. Outlet bores (cut cleanly all the way from inside the volute pocket through the nozzle)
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