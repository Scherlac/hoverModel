// ==========================================
// Advanced 3D Mixed-Flow / Centrifugal Cyclone Blower
// For T-Motor P1604 (PETG Print-Ready)
// Fixes:
//   - Eliminated horizontal hub shelf (seamless vertical-to-parabolic transition)
//   - Corrected CCW volute expansion direction & cutwater tongue alignment
//   - Flush tangential outlet alignment inside expanded volute pockets
// ==========================================

// --- Render Mode ---
// Options: "cutaway", "assembly", "housing", "impeller", "impeller_print"
part_to_render = "impeller_print";

// --- T-Motor P1604 Official Dimensions (mm) ---
motor_bell_od = 20.8;         // P1604 outer bell diameter
motor_height = 15.5;          // P1604 body height (base to prop seat)
motor_mount_sq = 9.0;         // 9x9 mm square mounting hole spacing (4x M2)
motor_screw_d = 2.2;          // M2 clearance hole diameter
motor_cbore_d = 4.2;          // M2 screw head counterbore diameter
motor_center_hole_d = 5.4;    // Center C-clip / bearing relief hole
motor_shaft_d = 1.60;         // 1.5mm T-mount center shaft hole (PETG tolerance)
motor_tmount_pitch = 5.0;     // 5.0mm M2 T-mount screw spacing on impeller hub
motor_radial_gap = 0.8;       // Air gap between motor bell and impeller cup

// --- 3D Blade & Impeller Parametrics ---
impeller_od = 66.0;           // Outer tip diameter of impeller (mm)
impeller_height = 16.5;       // Total impeller height from backplate to eye (mm)
impeller_disc_t = 1.6;        // Bottom carrier backplate thickness (mm)
hub_cap_t = 2.6;              // Reinforced T-mount top cap thickness (mm)

num_blades = 8;               // Number of 3D blades
blade_t_root = 1.3;           // Blade thickness near hub (mm)
blade_t_tip  = 1.0;           // Blade thickness near shroud/outer tip (mm)

// Horizontal & Vertical Blade Bending Parameters:
blade_horiz_sweep_deg = 42.0; // Horizontal backward sweep from hub to outer tip (deg, CCW)
blade_vert_twist_deg  = 28.0; // Vertical axial-to-radial twist (top leans into intake air)
blade_camber_deg      = 12.0; // Mid-span airfoil camber curvature (deg)
hub_flare_radius_frac = 0.58; // How far outward the parabolic hub fillet sweeps (0.4 - 0.75)

// Shroud & Intake Eye Geometry:
shroud_eye_id = 35.0;         // Intake eye inner diameter at top of impeller (mm)
shroud_outer_ratio = 0.88;    // Shroud covers 88% of impeller OD (leaves outer discharge tips clean)
shroud_exit_z_ratio = 0.52;   // Height ratio where upper impeller shroud terminates
shroud_thickness = 1.2;       // Impeller upper shroud thickness (mm)
shroud_step_depth = 0.55;     // Alignment step for 2-piece PETG shroud bonding

// --- Contour-Hugging Clearance & Dynamic Outer Conductor ---
shroud_running_gap = 1.0;     // Tight running clearance between spinning shroud & housing (mm)
backplate_z_gap    = 1.0;     // Axial clearance under impeller backplate (mm)
conductor_base_gap = 2.5;     // Minimum radial gap right after cutwater tongue (mm)
conductor_expansion = 6.5;    // Dynamic radial expansion into each tangential outlet (mm)
conductor_height   = 11.5;    // Height of outer annular diffuser/collector channel (mm)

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
hub_od = hub_id + 2 * hub_wall_t;                       // 25.2 mm hub outer diameter
hub_height = impeller_height * 0.86;                    // 14.2 mm central hub height

motor_top_z = base_pedestal_h + motor_height;           // 19.5 mm
impeller_hub_top_z = motor_top_z + hub_cap_t;           // 22.1 mm
impeller_bot_z = impeller_hub_top_z - hub_height;       // 7.9 mm
impeller_top_z = impeller_bot_z + impeller_height;      // 24.4 mm

// Key Impeller Radii & Heights
r_hub_cyl = hub_od / 2;                                 // 12.6 mm (exact flush hub radius)
r_imp_max = impeller_od / 2;                            // 33.0 mm
r_flare_end = r_hub_cyl + (r_imp_max - r_hub_cyl) * hub_flare_radius_frac;

r_shroud_in  = shroud_eye_id / 2;                       // 17.5 mm
r_shroud_top = r_shroud_in + shroud_thickness;          // 18.7 mm
r_shroud_out = r_imp_max * shroud_outer_ratio;          // 29.04 mm
z_shroud_out = impeller_height * shroud_exit_z_ratio;   // 8.58 mm

// Housing Collector Z-bounds
chamber_bot_z = impeller_bot_z - backplate_z_gap;       // 6.9 mm
chamber_top_z = chamber_bot_z + conductor_height;       // 18.4 mm
intake_top_z  = impeller_top_z + intake_bell_h;         // 29.4 mm

// ==========================================
// Meridional Profile Functions (Seamless Hub Transition)
// ==========================================
// Starts tangentially from the vertical hub wall (r_hub_cyl) at z = hub_height - 1.2mm
// so there is zero protruding horizontal ledge.
hub_fillet_top_z = hub_height - 1.0;

function hub_z_profile(u) =
    impeller_disc_t + (hub_fillet_top_z - impeller_disc_t) * pow(1 - u, 2.2);

function hub_r_profile(u) =
    r_hub_cyl + (r_flare_end - r_hub_cyl) * pow(u, 1.45);

// Shroud curve (concavely sweeps from intake eye down to outer discharge)
function shroud_r_profile(u) =
    r_shroud_in + (r_shroud_out - r_shroud_in) * pow(u, 1.15);

function shroud_z_profile(u) =
    impeller_height - (impeller_height - z_shroud_out) * pow(u, 0.85);

// ==========================================
// True 3D Blade Loft Generator (Polyhedron Mesh)
// ==========================================
function blade_point(v, w, side) =
    let(
        r_h = (v <= 0.72)
              ? hub_r_profile(v / 0.72)
              : r_flare_end + (r_imp_max - r_flare_end) * ((v - 0.72) / 0.28),
        z_h = (v <= 0.72)
              ? hub_z_profile(v / 0.72)
              : impeller_disc_t,

        r_s = (v <= 0.78)
              ? shroud_r_profile(v / 0.78)
              : r_shroud_out + (r_imp_max - r_shroud_out) * ((v - 0.78) / 0.22),
        z_s = (v <= 0.78)
              ? shroud_z_profile(v / 0.78)
              : z_shroud_out * (1 - 0.35 * ((v - 0.78) / 0.22)),

        // Slight root overlap (-0.15) ensures blades embed solidly into hub & backplate
        w_eff = (w == 0) ? -0.02 : w,
        r_base = r_h + (r_s - r_h) * w_eff,
        z_base = z_h + (z_s - z_h) * w_eff,

        // Horizontal backward sweep
        theta_horiz = -blade_horiz_sweep_deg * pow(v, 1.25),

        // Vertical twist: leading edge scoops axial intake air, twists into radial vane
        theta_vert = blade_vert_twist_deg * (1 - pow(v, 0.9)) * (w - 0.35),

        // Mid-chord camber arch
        theta_camber = -blade_camber_deg * sin(v * 180),

        theta_total = theta_horiz + theta_vert + theta_camber,

        edge_taper = 0.75 + 0.25 * sin(v * 180),
        thick = (blade_t_root + (blade_t_tip - blade_t_root) * w) * edge_taper,
        d_theta = (side * (thick / 2) / max(r_base, 1.0)) * (180 / PI),

        ang = theta_total + d_theta
    )
    [r_base * cos(ang), r_base * sin(ang), z_base];

module single_3d_blade(v_steps = 22, w_steps = 10) {
    nv = v_steps + 1;
    nw = w_steps + 1;
    stride = nv * nw;

    pts_neg = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                blade_point(iv / v_steps, iw / w_steps, -1)
    ];
    pts_pos = [
        for (iv = [0 : v_steps])
            for (iw = [0 : w_steps])
                blade_point(iv / v_steps, iw / w_steps, +1)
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
            [idx(0, iv, w_steps), idx(stride, iv, w_steps), idx(stride, iv+1, w_steps), idx(stride, iv+1, w_steps)]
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
module impeller_shroud_ring(step_offset = 0) {
    steps = 24;
    inner_pts = [
        for (i = [0 : steps])
            let(u = i / steps)
            [shroud_r_profile(u) - step_offset, shroud_z_profile(u)]
    ];
    outer_pts = [
        for (i = [steps : -1 : 0])
            let(u = i / steps)
            [shroud_r_profile(u) + shroud_thickness, shroud_z_profile(u) + shroud_thickness * 0.45]
    ];
    rotate_extrude(convexity = 4)
        polygon(points = concat(inner_pts, outer_pts));
}

module impeller_rotor_core(with_step = true) {
    hub_steps = 24;
    // Flush vertical hub wall -> rounded top edge -> smooth parabolic sweep to backplate
    hub_profile = concat(
        [[0, 0], [r_imp_max, 0], [r_imp_max, impeller_disc_t]],
        [for (i = [hub_steps : -1 : 0])
            let(u = i / hub_steps)
            [hub_r_profile(u), hub_z_profile(u)]
        ],
        [[r_hub_cyl, hub_height - 0.4], [r_hub_cyl - 0.4, hub_height], [0, hub_height]]
    );

    difference() {
        union() {
            // 1. Parabolic meridional hub + full backplate (zero horizontal shelf)
            rotate_extrude(convexity = 4)
                polygon(points = hub_profile);

            // 2. 8 True 3D Twisted & Swept Blades
            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, b * (360 / num_blades)])
                    single_3d_blade(v_steps = 22, w_steps = 10);
            }
        }

        if (with_step) {
            translate([0, 0, -shroud_step_depth])
                impeller_shroud_ring(step_offset = 0.25);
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
        impeller_rotor_core(with_step = false);
        impeller_shroud_ring(step_offset = 0.25);
    }
}

// ==========================================
// Module 2: Dynamic Outer Airflow Conductor (Aligned Volute)
// ==========================================
// CCW swirl progresses from smaller angle -> larger angle:
//   30° (2:00 small) -> 150° (10:00 small) -> 240° (7:00 large) -> 300° (5:00 large)
// Each sector expands smoothly in CCW direction up to the port angle (+6 deg tongue offset),
// then steps back in at the cutwater tongue right after the port.
tongue_lead_deg = 6.0; // Angular offset past port center where cutwater tongue sits

function sector_scale(idx) =
    (idx == 0) ? 0.72 : // 300 -> 30 (feeds small 2:00 port)
    (idx == 1) ? 0.72 : // 30 -> 150 (feeds small 10:00 port)
    (idx == 2) ? 1.15 : // 150 -> 240 (feeds large 7:00 port)
                 1.15;  // 240 -> 300 (feeds large 5:00 port)

function conductor_inner_r(ang_deg) =
    let(
        // Shift angle so cutwater tongues sit at [36, 156, 246, 306]
        t0 = 30  + tongue_lead_deg, // 36
        t1 = 150 + tongue_lead_deg, // 156
        t2 = 240 + tongue_lead_deg, // 246
        t3 = 300 + tongue_lead_deg, // 306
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
    seg = 180; // High resolution for crisp cutwater tongues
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
    steps = 24;
    gap = shroud_running_gap + shroud_thickness + wall_add;
    max_outer_r = r_imp_max + conductor_base_gap + conductor_expansion * 1.15 + wall_add;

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

    // Sample the expanded volute radius right at the port's exit plane
    r_volute_here = conductor_inner_r(angle_deg);

    // Position the outlet bore's outer wall flush inside the expanded volute pocket
    // (radial position along -Y in rotated frame)
    tan_offset = r_volute_here - (bore_d / 2) - 0.15;

    // Start the tangential duct slightly upstream so it blends smoothly out of the volute
    start_x = -bore_d * 0.35;
    total_len = (r_volute_here * 0.55) + outlet_length + (is_outer ? 0 : 1.0);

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

            // 3. Contour-hugging upper shroud + bellmouth intake (trimmed cleanly to volute outer wall)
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

        // 7. Outlet bores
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
    impeller_rotor_core(with_step = true);
    translate([impeller_od + 12, 0, impeller_height + shroud_thickness * 0.45])
        rotate([180, 0, 0])
            impeller_shroud_ring(step_offset = 0.25);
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