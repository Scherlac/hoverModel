// ==========================================
// Under-Turbine Open-Frame Electronics Carrier & Fixture
// Houses: Centered Battery, Side 20A ESC, Front ESP32-C3 OLED + GY-BMI160,
//         and Forward-Facing (+Y) TOF200C-VL53L0X Laser Sensor
// (Servo and Motor are in separate compartments)
// Mounts below `turbine.scad` using the same LEGO Technic pin grid.
// ==========================================

// --- Render Mode ---
// Options: "carrier", "rudder", "assembly", "print"
part_to_render = "print";
show_ghost_components = false; // Set true to preview component placement in OpenSCAD

// --- LEGO Technic Mounting Grid (Synchronized with turbine.scad) ---
technic_pitch = 8.0;
technic_bore_d = 4.95;        // 4.8mm Technic pin snap-fit bore
technic_cbore_d = 6.35;       // Collar recess diameter
technic_cbore_h = 0.85;       // Collar recess depth
technic_lug_od = 9.6;
technic_beam_h = 7.8;         // 1.0 LEGO Technic beam height
technic_half_h = technic_beam_h / 2; // 0.5 LEGO Technic half-height bar (3.9 mm)

// Primary under-turbine & stability/compatibility lugs
inner_technic_grid = [
    [-2,  5],   // (-16, +40) turbine lug
    [ 2,  5],   // (+16, +40) turbine lug
    [-2,  6],   // (-16, +48) front 5-hole bar
    [-1,  6],   // ( -8, +48)
    [ 0,  6],   // (  0, +48)
    [ 1,  6],   // ( +8, +48)
    [ 2,  6],   // (+16, +48)
    [-2, -6],   // (-16, -48) rear 5-hole bar
    //[-1, -6],   // ( -8, -48)
    [ 0, -6],   // (  0, -48)
    //[ 1, -6],   // ( +8, -48)
    [ 2, -6]    // (+16, -48)
];

// Side-arm lugs sharing the ski-plate pin locations (2-hole arms for 1-LEGO inward ski shift)
use_side_technic_arms = true;
side_technic_grid = [
    [ 4,  6],   // (+32, +48)
    [ 5,  6],   // (+40, +48)
    [-4,  6],   // (-32, +48)
    [-5,  6],   // (-40, +48)
    [-4, -3],   // (-32, -24)
    [-5, -3],   // (-40, -24)
    [ 4, -3],   // (+32, -24)
    [ 5, -3]    // (+40, -24)
];

// --- Component Dimensions (mm, from docs/components.md & battery_command_report.md) ---
fit_tol = 0.4;

// 1. LiPo Battery (75 x 34 x 16 mm) - Centered for mass balance
bat_l = 75.0 + 2 * fit_tol;
bat_w = 34.0 + 2 * fit_tol;
bat_h = 16.0;

// 2. 20A Brushless ESC (23.5 x 12 x 5 mm) - Side rail
esc_l = 23.5 + 2 * fit_tol;
esc_w = 5.0 + 2 * fit_tol;
esc_h = 12.0;

// 3. SX ESP32-C3 0.42" OLED SuperMini (~22.5 x 18 x 6 mm) - Front shelf
esp_l = 22.5 + 2 * fit_tol;
esp_w = 18.0 + 2 * fit_tol;
esp_h = 6.0;

// 4. GY-BMI160 6DOF IMU (~18 x 13 x 3 mm) - Front shelf beside ESP32
gyro_l = 18.0 + 2 * fit_tol;
gyro_w = 13.0 + 2 * fit_tol;
gyro_h = 3.0;

// 5. TOF200C-VL53L0X Laser Distance Sensor (~20 x 13 x 3.5 mm) - Vertical at front (+Y)
tof_w = 20.0 + 2 * fit_tol;
tof_h = 13.0 + 2 * fit_tol;
tof_t = 2.0 + fit_tol;

// 6. NEEBRC NB-S003 Micro Servo (20 x 11.5 x 21.3 mm) - Rear steering mount (-Y)
servo_l = 21.0 + 2 * fit_tol;
servo_w = 11.5 + 2 * fit_tol;
servo_h = 21.3;
servo_ear_pitch = 24.0;       // 2x M2 mounting holes center-to-center
servo_screw_d = 1.8;          // Self-tapping M2 pilot hole
servo_shaft_offset = 5.0;     // Output shaft offset from rear end of servo body
servo_cy = -66.0;             // Servo center Y (shaft at Y = -71.0, behind Y = -48 lug)
servo_shaft_y = servo_cy - (20.0 / 2 - servo_shaft_offset); // -71.0 mm

// Steering Blade / Dual-Vane Rudder aligned to symmetrical rear nozzles (X = ±21.1 mm)
rudder_vane_x = 21.1;         // Matches rear blower port centers
rudder_chord = 18.0;          // Vane chord length along -Y
rudder_thick = 2.0;           // Max airfoil vane thickness
rudder_vane_h = 18.0;         // Vertical vane height spanning rear exhaust stream
rudder_arm_t = 2.4;           // Horizontal yoke arm thickness
rudder_hub_od = 8.4;          // Servo horn / spline hub OD
rudder_hub_h = 5.4;           // Total hub height
rudder_spline_h = 3.4;        // 28T spline engagement depth from bottom (z = 0)
rudder_spline_teeth = 28;     // NEEBRC NB-S003 28T horn gear spline
rudder_spline_od = 3.90 + 0.12; // Φ3.90 mm outer diameter + 0.12 mm print clearance
rudder_spline_id = rudder_spline_od - 0.45; // Root diameter of 28T spline

// --- Open-Frame Carrier Envelope (Fits between 1-step inward ski plates: X in [-25.5, +25.5] mm) ---
floor_t = 0.8;
wall_t = 1.2;
rail_h = 2.0;                 // Low internal retaining lip height (minimal restriction)
rail_t = 0.8;
mount_top_z = 19.6;           // Top of Technic bars (11.8mm below + 7.8mm Technic = 19.6mm)
side_wall_h = mount_top_z;    // Left & right side walls reach Technic bar top

// Centered Battery (X = 0, Y = -4 -> spans Y in [-41.9, +33.9], clearing Y=+40 & Y=-48 lugs)
bat_cx = 2.0;
bat_cy = -4.0;

// Front electronics shelf (+Y in front of [±2, 5] lugs at Y = +40)
shelf_y0 = 44.5;
shelf_y1 = 74;
shelf_w = 49.0;

// ESP32-C3 OLED (front-left, USB-C facing -X), 20A ESC (front-right), GY-BMI160 (front-center)
esp_cx = -6.5;
esp_cy = 56.5;

esc_cx = -20;
esc_cy = -5.0;

gyro_cx = 13.0;
gyro_cy = 52;

// Vertical front-facing (+Y) TOF200C-VL53L0X bracket at front nose
tof_cx = 0.0;
tof_front_y = shelf_y1;

$fn = 48;

// ==========================================
// Helper Modules
// ==========================================
module rounded_plate(w, l, h, r = 2.5) {
    hull() {
        for (sx = [-1, 1]) {
            for (sy = [-1, 1]) {
                translate([sx * (w / 2 - r), sy * (l / 2 - r), 0])
                    cylinder(h = h, r = r);
            }
        }
    }
}

module technic_lug_solid(gx, gy, z_bot, h, anchor_x, anchor_y) {
    px = gx * technic_pitch;
    py = gy * technic_pitch;
    hull() {
        translate([px, py, z_bot])
            cylinder(h = h, d = technic_lug_od);
        translate([anchor_x, anchor_y, z_bot])
            cylinder(h = h, d = technic_lug_od);
    }
}

module technic_lug_bore(gx, gy, z_bot, h) {
    px = gx * technic_pitch;
    py = gy * technic_pitch;
    translate([px, py, z_bot - 0.5])
        cylinder(h = h + 1.0, d = technic_bore_d);
    translate([px, py, z_bot - 0.2])
        cylinder(h = technic_cbore_h + 0.2, d = technic_cbore_d);
    translate([px, py, z_bot + h - technic_cbore_h])
        cylinder(h = technic_cbore_h + 0.2, d = technic_cbore_d);
}

// Low corner/edge stop (arms extend inward along the component edges, never outside the wall)
module corner_stop(x, y, sx, sy, arm = 5.0, h = rail_h, t = rail_t) {
    translate([x - (sx < 0 ? t : 0), y - (sy > 0 ? arm : 0), floor_t - 0.1])
        cube([t, arm, h + 0.1]);
    translate([x - (sx > 0 ? arm : 0), y - (sy < 0 ? t : 0), floor_t - 0.1])
        cube([arm, t, h + 0.1]);
}

module open_carrier() {
    lug_z_top = mount_top_z;
    lug_z_bot = lug_z_top - technic_beam_h;
    servo_plate_z = 16.2;
    servo_plate_t = lug_z_top - servo_plate_z; // 3.4 mm thick, flush with top (19.6 mm)
    main_w = 49.0; // Clears 1-step inward ski plates at X = ±25.5 mm
    main_l = 96.0; // Y in [-48, +48]

    difference() {
        union() {
            // 1. Main open floor plate + continuous front shelf floor (flush 49.0 mm width)
            translate([0, 0, 0])
                rounded_plate(main_w, main_l, floor_t, r = 2.5);
            translate([0, (shelf_y0 + shelf_y1) / 2, 0])
                rounded_plate(shelf_w, shelf_y1 - shelf_y0 + 6.0, floor_t, r = 2.5);

            // 1b. Left and Right Outer Side Walls (flush from rear Y=-46.5 to front Y=+48.0)
            for (sx = [-1, 1]) {
                translate([
                    sx > 0 ? (main_w / 2 - wall_t) : (-main_w / 2),
                    -main_l / 2 + 1.5-3.3,
                    0
                ])
                    cube([wall_t, main_l + 6.6, side_wall_h]);
            }

            // 2. Front electronics shelf side walls (flush continuation from Y=+48.0 to Y=+84.0)
            for (sx = [-1, 1]) {
                translate([
                    sx > 0 ? (shelf_w / 2 - wall_t) : (-shelf_w / 2),
                    main_l / 2 - 0.5,
                    0
                ])
                    cube([wall_t, shelf_y1 - main_l / 2 - 1.0, 8.0]);
            }

            // 3. Minimal battery corner stops (centered at X = 0, Y = -4)
            for (sx = [-1, 1]) {
                for (sy = [-1, 1]) {
                    corner_stop(
                        bat_cx + sx * (bat_w / 2 + rail_t * 0.5),
                        bat_cy + sy * (bat_l / 2 + rail_t * 0.5),
                        sx, sy, arm = 8.0, h = 5.0, t = rail_t
                    );
                }
            }

            // 4. Minimal front shelf stops for ESC, ESP32-C3 OLED & GY-BMI160
            // Rear/side stops only so USB-C (-X) and wiring stay completely open
            translate([esc_cx - esc_w / 2 - rail_t, esc_cy - esc_l / 2, floor_t - 0.1])
                cube([rail_t, esc_l, rail_h + 0.1]);
            translate([esc_cx - esc_w / 2, esc_cy - esc_l / 2 - rail_t, floor_t - 0.1])
                cube([esc_w, rail_t, rail_h + 0.1]);

            translate([esp_cx + esp_w / 2, esp_cy - esp_l / 2, floor_t - 0.1])
                cube([rail_t, esp_l, 3.0]);
            translate([esp_cx - esp_w / 2, esp_cy - esp_l / 2 - rail_t, floor_t - 0.1])
                cube([esp_w, rail_t, 3.0]);

            translate([gyro_cx + gyro_l / 2, gyro_cy - gyro_w / 2, floor_t - 0.1])
                cube([rail_t, gyro_w, 2.5]);
            translate([gyro_cx - gyro_l / 2, gyro_cy - gyro_w / 2 - rail_t, floor_t - 0.1])
                cube([gyro_l, rail_t, 2.5]);

            // 6. Vertical forward-looking (+Y) TOF200C-VL53L0X bracket at front nose
            // Two low vertical side posts holding the PCB upright facing +Y
            // // TOF200C PCB vertical retention slot (open at top & front +Y optical face)
            // translate([tof_cx - tof_w / 2, tof_front_y - tof_t, floor_t])
            // cube([tof_w, tof_t, tof_h + 2.0]);
            for (sx = [-1, 1]) {
                translate([
                    tof_cx + sx * (tof_w / 2 - 2.0) - (sx < 0 ? 3.2 : 0),
                    tof_front_y - tof_t - rail_t,
                    floor_t - 0.1
                ])
                    cube([3.2, tof_t + 2*rail_t, tof_h + rail_t]);
            }
            // Rear backing lip behind TOF PCB
            translate([tof_cx - tof_w / 2, tof_front_y - tof_t - rail_t, floor_t - 0.1])
                cube([tof_w, rail_t, 5.0]);

            // 6b. Lightweight Rear NEEBRC NB-S003 Servo Truss (-Y, centered at X = 0, Y = -66.0)
            // Unobstructed bottom insertion: servo slides up from below until its mounting ears
            // rest flush against the underside (z = 16.2) of the front & rear cross-bridges.
            // Horizontal bottom anchor bridge reinforcing the rear floor at the diagonal rod roots
            // wrinte main_w to console
            echo(str("main_w = ", main_w));
            translate([0, -51.0+3.5, 0])
                rounded_plate(main_w, 7.0, floor_t + 0.8, r=2.5);
            for (sx = [-1, 1]) {
                rail_x = sx > 0 ? (servo_w / 2 + 0.2) : (-servo_w / 2 - 2.8);
                // Slim top side rail tied into the top rear Technic bar (Y = -48)
                translate([rail_x, servo_cy - servo_ear_pitch / 2 - 3.5, servo_plate_z])
                    cube([2.6, (-48.0) - (servo_cy - servo_ear_pitch / 2 - 3.5), servo_plate_t]);
                // Diagonal support rod outside servo width (X = ±6.35..8.95 mm) from reinforced bottom floor
                // (Y = -45..-51, z = 0) to rear of servo frame (Y = -81.5, z = 16.2)
                hull() {
                    translate([rail_x, -51.0, 0])
                        // cube([2.6, 6.0, floor_t + 1.0]);
                        cube([2.6, 6.0, servo_plate_z]);
                    translate([rail_x, servo_cy - servo_ear_pitch / 2 - 3.5, servo_plate_z])
                        cube([2.6, 4.0, servo_plate_t]);
                }
            }
            // Flush top cross-bridges at front/rear servo mounting ears (Y = -54 and Y = -78)
            for (sy = [-1, 1]) {
                translate([-servo_w / 2 - 2.8, servo_cy + sy * (servo_ear_pitch / 2) - 2.8, servo_plate_z])
                    cube([servo_w + 5.6, 5.6, servo_plate_t]);
            }

            // 7. LEGO Technic Bars: half-height (3.9mm) for front/rear inner bars, full (7.8mm) for side lugs
            half_lug_z_bot = lug_z_top - technic_half_h;

            // Front 5-hole half-height bar at Y = +48 flush between the left/right side walls
            translate([-main_w / 2 + wall_t / 2, 6 * technic_pitch - technic_lug_od / 2, half_lug_z_bot])
                cube([main_w - wall_t, technic_lug_od, technic_half_h]);

            // Individual [±2, 5] turbine-mount lugs at Y = +40 tied forward into the Y = +48 bar (center open)
            for (gx = [-2, 2]) {
                hull() {
                    translate([gx * technic_pitch, 5 * technic_pitch, half_lug_z_bot])
                        cylinder(h = technic_half_h, d = technic_lug_od);
                    translate([gx * technic_pitch, 6 * technic_pitch, half_lug_z_bot])
                        cylinder(h = technic_half_h, d = technic_lug_od);
                }
            }

            // Rear 5-hole half-height bar at Y = -48 flush between the left/right side walls
            translate([-main_w / 2 + wall_t / 2, -6 * technic_pitch - technic_lug_od / 2, half_lug_z_bot])
                cube([main_w - wall_t, technic_lug_od, technic_half_h]);

            // Side Technic bars at [±4, 6], [±5, 6] and [±4, -3], [±5, -3] anchored flush to outer side walls
            // (no inward cylindrical bulge inside the carrier; open on both top and bottom)
            if (use_side_technic_arms) {
                for (g = side_technic_grid) {
                    px = g[0] * technic_pitch;
                    py = g[1] * technic_pitch;
                    wx = (g[0] > 0) ? (main_w / 2 - wall_t) : (-main_w / 2);
                    hull() {
                        translate([wx, py - technic_lug_od / 2, lug_z_bot])
                            cube([wall_t, technic_lug_od, technic_beam_h]);
                        translate([px, py, lug_z_bot])
                            cylinder(h = technic_beam_h, d = technic_lug_od);
                    }
                }
            }
        }

        // TOF200C PCB vertical retention slot (open at top & front +Y optical face)
        translate([tof_cx - tof_w / 2, tof_front_y - tof_t, floor_t])
            cube([tof_w, tof_t, tof_h + 2.0]);
        // Clear optical window in front of TOF sensor
        translate([tof_cx - 7.5, tof_front_y - 0.5, floor_t + 2.0])
            cube([15.0, 4.0, tof_h + 2.0]);

        // Battery zip-tie / Velcro strap slots through floor
        for (sy = [-22, 18]) {
            for (sx = [-1, 1]) {
                translate([bat_cx + sx * (bat_w / 2 + 2.5) - 1.5, bat_cy + sy - 4.0, -0.5])
                    cube([3.0, 8.0, floor_t + 1.0]);
            }
        }

        // Weight-reduction / ventilation cutouts in floor
        for (sy = [-16, 0, 12]) {
            translate([bat_cx - 10.0, bat_cy + sy - 3.5, -0.5])
                cube([20.0, 7.0, floor_t + 1.0]);
        }

        // ESC natural ventilation window in left outer side wall (X = -main_w / 2)
        translate([-main_w / 2 - 0.5, esc_cy - (esc_l - 4.0) / 2, floor_t + 2.5])
            cube([wall_t + 1.0, esc_l - 4.0, side_wall_h - floor_t - 6.5]);

        // USB-C access cutout in left front-shelf side wall for ESP32-C3
        translate([-shelf_w / 2 - 0.5, esp_cy - 5.5, floor_t + 0.5])
            cube([wall_t + 1.0, 11.0, 8.0]);

        // Servo body pocket (open top & bottom) & 2x M2 ear pilot holes
        translate([-servo_w / 2 - 0.2, servo_cy - servo_l / 2, -0.5])
            cube([servo_w + 0.4, servo_l, mount_top_z + 1.0]);
        for (sy = [-1, 1]) {
            translate([0, servo_cy + sy * (servo_ear_pitch / 2), servo_plate_z + 0.5])
                cylinder(h = servo_plate_t + 1.0, d = servo_screw_d);
        }

        // LEGO Technic Pin Bores & Counterbores
        for (g = inner_technic_grid) {
            technic_lug_bore(g[0], g[1], lug_z_top - technic_half_h, technic_half_h);
        }
        if (use_side_technic_arms) {
            for (g = side_technic_grid) {
                technic_lug_bore(g[0], g[1], lug_z_bot, technic_beam_h);
            }
        }
    }
}

module ghost_components() {
    // Centered Battery (75 x 34 x 16 mm)
    color("DodgerBlue", 0.35)
        translate([bat_cx - 17.0, bat_cy - 37.5, floor_t])
            cube([34.0, 75.0, 16.0]);
    // 20A ESC (12 x 23.5 x 5 mm) on front-right shelf
    color("Orange", 0.6)
        translate([esc_cx - 6.0, esc_cy - 11.75, floor_t])
            cube([12.0, 23.5, 5.0]);
    // ESP32-C3 OLED (18 x 22.5 x 6 mm) on front-left shelf
    color("Crimson", 0.6)
        translate([esp_cx - 9.0, esp_cy - 11.25, floor_t])
            cube([18.0, 22.5, 6.0]);
    // GY-BMI160 (18 x 13 x 3 mm) on front-center shelf
    color("LimeGreen", 0.6)
        translate([gyro_cx - 9.0, gyro_cy - 6.5, floor_t])
            cube([18.0, 13.0, 3.0]);
    // TOF200C-VL53L0X (20 x 3.5 x 13 mm) upright facing +Y
    color("Gold", 0.7)
        translate([tof_cx - 10.0, tof_front_y - 3.5, floor_t])
            cube([20.0, 3.5, 13.0]);
    // NEEBRC NB-S003 Servo (11.5 x 20 x 21.3 mm) inserted from bottom, ears at z = 16.2 mm
    color("SlateGray", 0.7) {
        translate([-5.75, servo_cy - 10.0, 0.2])
            cube([11.5, 20.0, 16.0]);
        translate([-5.75, servo_cy - 14.0, 14.2])
            cube([11.5, 28.0, 2.0]); // Mounting ears flush under cross-bridges
        translate([-5.75, servo_cy - 10.0, 16.2])
            cube([11.5, 20.0, 3.8]); // Upper gear case protruding through top opening
        translate([0, servo_shaft_y, 20.0])
            cylinder(h = 3.2, d = 3.90); // 28T Φ3.90 mm output spline
    }
}

module spline_28t_cutout(h, teeth = rudder_spline_teeth, od = rudder_spline_od, id = rudder_spline_id) {
    // 28T horn gear spline profile (Φ3.90 mm nominal + print clearance)
    pts = [
        for (i = [0 : teeth * 2 - 1])
            let(
                ang = i * (360 / (teeth * 2)),
                r = (i % 2 == 0) ? (od / 2) : (id / 2)
            )
            [r * cos(ang), r * sin(ang)]
    ];
    linear_extrude(height = h)
        polygon(points = pts);
}

module steering_blade() {
    // Dual-vane steering rudder mounted to the NB-S003 28T (Φ3.90 mm) servo shaft.
    // Vanes sit at X = ±21.1 mm in the symmetrical rear blower exhaust jets.
    union() {
        // Central servo horn hub with bottom-open 28T spline + lead-in chamfer + M2 center screw hole
        difference() {
            cylinder(h = rudder_hub_h, d = rudder_hub_od);
            translate([0, 0, -0.05])
                spline_28t_cutout(h = rudder_spline_h + 0.05);
            translate([0, 0, -0.05])
                cylinder(h = 0.45, d1 = rudder_spline_od + 0.5, d2 = rudder_spline_od);
            translate([0, 0, -0.5])
                cylinder(h = rudder_hub_h + 1.0, d = 2.2);
        }

        // Horizontal yoke arm bridging to both exhaust vanes
        hull() {
            translate([-rudder_vane_x, 0, 0])
                cylinder(h = rudder_arm_t, d = 5.0);
            cylinder(h = rudder_arm_t, d = rudder_hub_od);
        }
        hull() {
            translate([rudder_vane_x, 0, 0])
                cylinder(h = rudder_arm_t, d = 5.0);
            cylinder(h = rudder_arm_t, d = rudder_hub_od);
        }

        // Twin vertical airfoil vanes
        for (sx = [-1, 1]) {
            translate([sx * rudder_vane_x, 0, 0]) {
                hull() {
                    translate([0, 3.0, 0])
                        cylinder(h = rudder_vane_h, d = rudder_thick);
                    translate([0, -(rudder_chord - 3.0), 0])
                        cylinder(h = rudder_vane_h, d = 0.9);
                }
            }
        }
    }
}

// ==========================================
// Render Selection
// ==========================================
if (part_to_render == "carrier") {
    open_carrier();
    if (show_ghost_components) ghost_components();
} else if (part_to_render == "rudder") {
    steering_blade();
} else if (part_to_render == "print") {
    open_carrier();
    translate([75.0, 0.0, 0])
        steering_blade();
} else {
    open_carrier();
    translate([0, servo_shaft_y, 20.0])
        steering_blade();
    if (show_ghost_components) ghost_components();
}
