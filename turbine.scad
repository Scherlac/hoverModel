// ==========================================
// Parametric Cyclone Blower for T-Motor P1604
// Tapered Bellmouth Shroud + Over-Bell Cyclone Turbine
// + 4 Tangential Air Outlets (10:00, 2:00 Small | 19:00, 17:00 Large)
// ==========================================

// --- Render Mode ---
// Options: "cutaway", "assembly", "housing", "impeller"
part_to_render = "cutaway";

// --- T-Motor P1604 Official Dimensions (mm) ---
motor_bell_od = 20.8;         // P1604 outer bell diameter
motor_height = 15.5;          // P1604 body height (base to prop seat)
motor_mount_sq = 9.0;         // 9x9 mm square mounting hole spacing (4x M2)
motor_screw_d = 2.2;          // M2 clearance hole diameter
motor_cbore_d = 4.2;          // M2 screw head counterbore diameter
motor_center_hole_d = 5.4;    // Center C-clip / bearing relief hole
motor_shaft_d = 1.55;         // 1.5mm T-mount center shaft hole (with PLA tolerance)
motor_tmount_pitch = 5.0;     // 5.0mm M2 T-mount screw spacing on impeller hub
motor_radial_gap = 0.6;       // Air gap between motor bell and impeller inner cup

// --- Cyclone Impeller (Turbine) Parameters ---
impeller_od = 66.0;           // Outer tip diameter of cyclone blades & backplate (mm)
impeller_height = 14.5;       // Total impeller height from backplate to upper shroud lip (mm)
impeller_disc_t = 1.4;        // Bottom backplate thickness (mm)
shroud_top_id = 36.5;         // Upper intake eye inner diameter of conical shroud (mm)
shroud_lip_w = 0.8;           // Flat top rim width around the shroud intake eye (mm)
shroud_outer_ratio = 0.82;    // Shroud ends at 72% of impeller_od, leaving outer blade tips open
shroud_bot_z_ratio = 0.72;    // Vertical height ratio where the conical shroud rim ends
shroud_thickness = 1.2;       // Conical shroud wall thickness (mm)

num_blades = 8;               // 8 wide-spaced spiral blades matching reference image
blade_thickness = 1.20;       // Blade wall thickness for crisp PLA printing (mm)
blade_curve_deg = 32.0;       // Strong backward sweep angle from hub to outer tip (deg)
outer_fin_height = 7.0;       // Height of the exposed outer blade fins at the rim (mm)
impeller_tip_gap = 2.8;       // Radial clearance between impeller OD and housing inner wall
impeller_z_gap = 0.7;         // Axial running clearance above/below impeller

// --- Housing & Tapered Intake Shroud Parameters ---
wall_thickness = 1.6;         // Housing outer wall thickness (mm)
base_pedestal_h = 4.0;        // Thickness of bottom motor mounting plate (mm)
intake_top_id = 26.0;         // Top circular intake opening inner diameter (mm)
intake_neck_h = 2.0;          // Straight vertical collar height at top intake (mm)
shroud_taper_h = 11.0;        // Height of conical bellmouth taper over impeller (mm)
chamber_height = 8.5;        // Internal height of the outer collector ring (mm)
wire_slot_w = 5.5;            // Bottom channel width for motor 24AWG leads
wire_slot_h = 2.5;            // Bottom channel height for motor leads

// --- Four Air Outlets (Clock Positions: 12:00 = +Y = 90 deg) ---
// 10:00 = 150 deg, 2:00 = 30 deg, 19:00 (7:00) = 240 deg, 17:00 (5:00) = 300 deg
small_outlet_angles = [150, 30];   // 10:00 and 2:00
large_outlet_angles = [240, 300];  // 19:00 (7:00) and 17:00 (5:00)

small_outlet_id = 6.5;        // Inner diameter of 10:00 and 2:00 outlets (mm)
large_outlet_id = 9.5;        // Inner diameter of 19:00 and 17:00 outlets (mm)
outlet_length = 12.0;         // Extension length of outlet nozzles beyond chamber (mm)
tangential_offset_ratio = 0.65; // 0 = radial, 0.65 = tangential swirl alignment (CCW rotation)

$fn = 72;

// ==========================================
// Derived Geometry Coordinates
// ==========================================
hub_id = motor_bell_od + 2 * motor_radial_gap;          // 22.0 mm inner cup over motor
hub_od = hub_id + 2 * 1.4;                              // 24.8 mm blade root diameter
hub_height = impeller_height * 0.84;                    // Recessed central hub height

chamber_id = impeller_od + 2 * impeller_tip_gap;        // 47.6 mm collector inner bore
chamber_od = chamber_id + 2 * wall_thickness;           // 50.8 mm collector outer diameter

motor_top_z = base_pedestal_h + motor_height;           // 19.5 mm
impeller_hub_top_z = motor_top_z + impeller_disc_t;     // 20.9 mm
impeller_bot_z = impeller_hub_top_z - hub_height;       // 11.24 mm
impeller_top_z = impeller_bot_z + impeller_height;      // 22.74 mm

chamber_bot_z = impeller_bot_z - impeller_z_gap;        // 10.54 mm
chamber_top_z = chamber_bot_z + chamber_height;         // 23.04 mm
intake_top_z  = chamber_top_z + shroud_taper_h + intake_neck_h;

echo(str("Chamber OD: ", chamber_od, " mm | Total Height: ", intake_top_z, " mm"));
echo(str("Impeller Z-Span: ", impeller_bot_z, " to ", impeller_top_z, " mm"));

// ==========================================
// Helper Function for Shrouded Inner Blade Height
// ==========================================
function inner_blade_z(r, r_top_out, r_bot_out, z_bot) =
    (r <= r_top_out)
        ? impeller_height + 0.03
        : (impeller_height + 0.03) - ((r - r_top_out) / (r_bot_out - r_top_out)) * ((impeller_height + 0.03) - z_bot);

// ==========================================
// Module 1: P1604 Cyclone Impeller (Refined Reference Profile)
// ==========================================
module cyclone_impeller() {
    r_in = hub_od / 2 - 0.3;
    r_out = impeller_od / 2 - (blade_thickness / 2);

    r_shroud_in      = shroud_top_id / 2;
    r_shroud_top_out = r_shroud_in + shroud_lip_w;
    r_shroud_bot_out = (impeller_od * shroud_outer_ratio) / 2;
    z_shroud_bot     = impeller_height * shroud_bot_z_ratio;

    inner_steps = 20;
    outer_steps = 12;

    difference() {
        union() {
            // 1. Full-diameter bottom carrier backplate
            cylinder(h = impeller_disc_t, d = impeller_od);

            // 2. Inverted cup hub that wraps cleanly over the P1604 motor bell
            cylinder(h = hub_height, d = hub_od);

            // 3. Mid-span conical upper shroud ring (leaves outer blade tips exposed)
            translate([0, 0, z_shroud_bot]) {
                difference() {
                    cylinder(h = impeller_height - z_shroud_bot,
                             r1 = r_shroud_bot_out,
                             r2 = r_shroud_top_out);

                    translate([0, 0, -0.05])
                        cylinder(h = (impeller_height - z_shroud_bot) + 0.1,
                                 r1 = max(r_in + 0.5, r_shroud_bot_out - shroud_thickness),
                                 r2 = r_shroud_in);
                }
            }

            // 4. 8 Curved Backward-Swept Cyclone Blades
            for (b = [0 : num_blades - 1]) {
                rotate([0, 0, b * (360 / num_blades)]) {
                    // Zone A: Inner blade through intake eye & conical shroud (flush seam)
                    for (i = [0 : inner_steps - 1]) {
                        t0 = i / inner_steps;
                        t1 = (i + 1) / inner_steps;

                        rad0 = r_in + (r_shroud_bot_out - r_in) * t0;
                        rad1 = r_in + (r_shroud_bot_out - r_in) * t1;

                        u0 = (rad0 - r_in) / (r_out - r_in);
                        u1 = (rad1 - r_in) / (r_out - r_in);
                        ang0 = -blade_curve_deg * pow(u0, 1.35);
                        ang1 = -blade_curve_deg * pow(u1, 1.35);

                        h0 = inner_blade_z(rad0, r_shroud_top_out, r_shroud_bot_out, z_shroud_bot);
                        h1 = inner_blade_z(rad1, r_shroud_top_out, r_shroud_bot_out, z_shroud_bot);

                        hull() {
                            translate([rad0 * cos(ang0), rad0 * sin(ang0), 0])
                                cylinder(h = h0, d = blade_thickness);
                            translate([rad1 * cos(ang1), rad1 * sin(ang1), 0])
                                cylinder(h = h1, d = blade_thickness);
                        }
                    }

                    // Zone B: Exposed outer blade fin with vertical step at shroud rim
                    for (j = [0 : outer_steps - 1]) {
                        s0 = j / outer_steps;
                        s1 = (j + 1) / outer_steps;

                        rad0 = r_shroud_bot_out + (r_out - r_shroud_bot_out) * s0;
                        rad1 = r_shroud_bot_out + (r_out - r_shroud_bot_out) * s1;

                        u0 = (rad0 - r_in) / (r_out - r_in);
                        u1 = (rad1 - r_in) / (r_out - r_in);
                        ang0 = -blade_curve_deg * pow(u0, 1.35);
                        ang1 = -blade_curve_deg * pow(u1, 1.35);

                        h_step = z_shroud_bot - 0.8;
                        h0 = h_step - s0 * (h_step - outer_fin_height);
                        h1 = h_step - s1 * (h_step - outer_fin_height);

                        hull() {
                            translate([rad0 * cos(ang0), rad0 * sin(ang0), 0])
                                cylinder(h = h0, d = blade_thickness);
                            translate([rad1 * cos(ang1), rad1 * sin(ang1), 0])
                                cylinder(h = h1, d = blade_thickness);
                        }
                    }
                }
            }
        }

        // --- Hub Cavity & T-Mount Holes ---
        // Inner hollow cavity clearing the 20.8mm rotating motor bell
        translate([0, 0, -0.5])
            cylinder(h = hub_height - impeller_disc_t + 0.5, d = hub_id);

        // Center 1.55mm P1604 T-mount shaft bore
        translate([0, 0, -0.5])
            cylinder(h = hub_height + 2, d = motor_shaft_d);

        // Four M2 T-mount screw holes (5.0mm pitch) on top cap
        for (ang = [45, 135, 225, 315]) {
            translate([(motor_tmount_pitch / 2) * cos(ang),
                       (motor_tmount_pitch / 2) * sin(ang),
                       hub_height - impeller_disc_t - 0.5])
cylinder(h = impeller_disc_t + 1.5, d = motor_screw_d);
}
}
}
// ==========================================
// Module 2: Tangential Outlet Port Helper
// ==========================================
module outlet_port(angle_deg, bore_d, is_outer) {
d = is_outer ? bore_d + 2 * wall_thickness : bore_d;
port_z = (chamber_bot_z + chamber_top_z) / 2;
tan_offset = (chamber_id / 2 - bore_d / 2) * tangential_offset_ratio;
start_r = chamber_id * 0.25;
total_len = (chamber_od / 2 - start_r) + outlet_length + (is_outer ? 0 : 1.0);
rotate([0, 0, angle_deg]) {
translate([start_r, -tan_offset, port_z]) {
rotate([0, 90, 0]) {
cylinder(h = total_len, d = d);
}
}
}
}
// ==========================================
// Module 3: Blower Housing & Tapered Intake Shroud
// ==========================================
module blower_housing_outer() {
union() {
cylinder(h = chamber_bot_z + wall_thickness, d = motor_bell_od + 2 * wall_thickness + 2.0);
translate([0, 0, chamber_bot_z - wall_thickness])
cylinder(h = chamber_height + 2 * wall_thickness, d = chamber_od);
translate([0, 0, chamber_top_z + wall_thickness - 0.1])
cylinder(h = shroud_taper_h + 0.1,
d1 = chamber_od,
d2 = intake_top_id + 2* wall_thickness);
translate([0, 0, chamber_top_z + wall_thickness + shroud_taper_h - 0.1])
cylinder(h = intake_neck_h + 0.1, d = intake_top_id + 2 * wall_thickness);
for (a = small_outlet_angles) {
outlet_port(a, small_outlet_id, is_outer = true);
}
for (a = large_outlet_angles) {
outlet_port(a, large_outlet_id, is_outer = true);
}
}
}
module blower_housing_inner() {
half_sq = motor_mount_sq / 2;
union() {
translate([0, 0, chamber_bot_z])
cylinder(h = chamber_height, d = chamber_id);
translate([0, 0, chamber_top_z - 0.1])
cylinder(h = shroud_taper_h + wall_thickness + 0.2,
d1 = chamber_id, //* 0.92,
d2 = intake_top_id);
translate([0, 0, chamber_top_z + shroud_taper_h + wall_thickness - 0.1])
cylinder(h = intake_neck_h + 1.5, d = intake_top_id);
translate([0, 0, base_pedestal_h])
cylinder(h = chamber_bot_z + wall_thickness + 1.0, d = motor_bell_od + 1.2);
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
translate([-wire_slot_w / 2, -(chamber_od / 2) - 2, -0.5])
cube([wire_slot_w, (chamber_od / 2) + 2, wire_slot_h + 0.5]);
for (a = small_outlet_angles) {
outlet_port(a, small_outlet_id, is_outer = false);
}
for (a = large_outlet_angles) {
outlet_port(a, large_outlet_id, is_outer = false);
}
}
}
module blower_housing() {
difference() {
blower_housing_outer();
blower_housing_inner();
}
}
// ==========================================
// Assembly & Render Selection
// ==========================================
if (part_to_render == "impeller") {
cyclone_impeller();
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
translate([-chamber_od, -chamber_od, -5])
cube([chamber_od * 2, chamber_od, intake_top_z + 10]);
}
}