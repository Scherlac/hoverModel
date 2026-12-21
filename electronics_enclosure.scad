// ==========================================
// Under-Turbine Electronics Enclosure & Component Fixture
// Houses: Battery, 20A ESC, ESP32-C3 OLED, GY-BMI160, TOF200C-VL53L0X
// (Servo and Motor are in separate compartments)
// Mounts below `turbine.scad` using the same LEGO Technic pin grid.
// ==========================================

// --- Render Mode ---
// Options: "tray", "lid", "assembly", "print"
part_to_render = "tray";
show_ghost_components = true; // Set false before exporting STL for print

// --- LEGO Technic Mounting Grid (Synchronized with turbine.scad) ---
technic_pitch = 8.0;
technic_bore_d = 4.95;        // 4.8mm Technic pin snap-fit bore
technic_cbore_d = 6.35;       // Collar recess diameter
technic_cbore_h = 0.85;       // Collar recess depth
technic_lug_od = 9.6;
technic_beam_h = 7.8;         // 1.0 LEGO Technic beam height

// Primary under-turbine lugs (matching turbine.scad inner/center lugs)
inner_technic_grid = [
    [-2,  5],   // (-16, +40)
    [ 2,  5],   // (+16, +40)
    [ 0, -6]    // (  0, -48)
];

// Optional side-arm lugs sharing the ski-plate pin locations
use_side_technic_arms = true;
side_technic_grid = [
    [ 5,  6],   // (+40, +48)
    [-5,  6],   // (-40, +48)
    [-5, -3],   // (-40, -24)
    [ 5, -3]    // (+40, -24)
];

// --- Component Dimensions (mm, from docs/components.md & battery_command_report.md) ---
fit_tol = 0.4; // 3D-print clearance per side

// 1. LiPo Battery (75 x 34 x 16 mm)
bat_l = 75.0 + 2 * fit_tol;
bat_w = 34.0 + 2 * fit_tol;
bat_h = 16.0 + fit_tol;

// 2. 20A Brushless ESC (23.5 x 12 x 5 mm)
esc_l = 23.5 + 2 * fit_tol;
esc_w = 12.0 + 2 * fit_tol;
esc_h = 5.5 + fit_tol;

// 3. SX ESP32-C3 0.42" OLED SuperMini (~22.5 x 18 x 6 mm)
esp_l = 23.0 + 2 * fit_tol;
esp_w = 18.2 + 2 * fit_tol;
esp_h = 6.5 + fit_tol;

// 4. GY-BMI160 6DOF IMU (~18 x 13 x 3 mm)
gyro_l = 18.2 + 2 * fit_tol;
gyro_w = 13.2 + 2 * fit_tol;
gyro_h = 3.5 + fit_tol;

// 5. TOF200C-VL53L0X Laser Distance Sensor (~20 x 13 x 3.5 mm)
tof_l = 20.2 + 2 * fit_tol;
tof_w = 13.2 + 2 * fit_tol;
tof_h = 4.0 + fit_tol;

// --- Enclosure Envelope (Fits between ski plates: X in [-33.5, +33.5] mm) ---
wall_t = 1.6;
floor_t = 1.6;
divider_t = 1.2;

// Outer box dimensions (66 mm wide clears ski plates at X = ±33.5 mm)
box_w = 66.0;
box_l = 106.0;
box_y_center = 0.0;
box_h = floor_t + bat_h + 2.0; // 19.6 mm total tray height (fits under 21 mm turbine clearance)
lid_t = 1.6;

// Main battery bay shifted right to X = +6.5 to open a 19.3 mm left electronics bay
bat_cx = 6.5;
bat_cy = 5.0;

$fn = 48;

// ==========================================
// Helper Modules
// ==========================================
module rounded_box(w, l, h, r = 2.0) {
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

// ==========================================
// Component Coordinates (Relative to Enclosure Origin)
// ==========================================
// Battery: X in [-10.9, +23.9], Y in [-32.9, +42.9]
// Left bay (X in [-31.4, -12.1], 19.3 mm wide): ESP32-C3 OLED (rear) & 20A ESC (front)
// Front-right bay (Y in [-51.4, -34.1]): TOF200C-VL53L0X (-Y facing) & GY-BMI160

esp_cx = -21.7;
esp_cy = 24.0;

esc_cx = -21.7;
esc_cy = -6.0;

gyro_cx = -21.7;
gyro_cy = -32.0;

tof_cx = 16.0;
tof_cy = -42.5;

module enclosure_tray() {
    lug_z_top = box_h;
    lug_z_bot = lug_z_top - technic_beam_h;

    difference() {
        union() {
            // Main outer shell
            translate([0, box_y_center, 0])
                rounded_box(box_w, box_l, box_h, r = 3.0);

            // Inner Technic lugs (aligned to turbine.scad [-2,5], [2,5], [0,-6])
            for (g = inner_technic_grid) {
                ax = min(max(g[0] * technic_pitch, -box_w / 2 + 5), box_w / 2 - 5);
                ay = min(max(g[1] * technic_pitch, -box_l / 2 + 5), box_l / 2 - 5);
                technic_lug_solid(g[0], g[1], lug_z_bot, technic_beam_h, ax, ay);
            }

            // Optional side Technic arms (aligned to ski-plate pins at [±5, 6], [±5, -3])
            if (use_side_technic_arms) {
                for (g = side_technic_grid) {
                    ax = (g[0] > 0) ? (box_w / 2 - 4) : (-box_w / 2 + 4);
                    ay = g[1] * technic_pitch;
                    technic_lug_solid(g[0], g[1], lug_z_bot, technic_beam_h, ax, ay);
                }
            }
        }

        // 1. Main Battery Compartment
        translate([bat_cx - bat_w / 2, bat_cy - bat_l / 2, floor_t])
            cube([bat_w, bat_l, box_h + 1]);

        // Battery XT60 & balance lead exit notch at rear (+Y)
        translate([bat_cx - 10.0, bat_cy + bat_l / 2 - 1.0, floor_t + 4.0])
            cube([20.0, 12.0, box_h]);

        // 2. 20A Brushless ESC Pocket (Left Bay, ventilated)
        translate([esc_cx - esc_w / 2, esc_cy - esc_l / 2, floor_t + 3.0])
            cube([esc_w, esc_l, box_h + 1]);
        // ESC cooling slots through floor & side wall
        for (dy = [-6, 0, 6]) {
            translate([esc_cx - 3.5, esc_cy + dy - 1.2, -0.5])
                cube([7.0, 2.4, floor_t + 4.0]);
        }
        // Wire channel from ESC to turbine motor wire slot (-Y)
        translate([esc_cx - 3.0, -box_l / 2 - 1.0, floor_t + 6.0])
            cube([6.0, 35.0, box_h]);

        // 3. GY-BMI160 6DOF IMU Pad (Left-Front Bay, flat & axis-aligned)
        translate([gyro_cx - gyro_w / 2, gyro_cy - gyro_l / 2, floor_t + 4.0])
            cube([gyro_w, gyro_l, box_h + 1]);

        // 4. ESP32-C3 OLED SuperMini Cradle (Left-Rear Bay)
        translate([esp_cx - esp_w / 2, esp_cy - esp_l / 2, floor_t + 4.0])
            cube([esp_w, esp_l, box_h + 1]);
        // USB-C access port on left outer wall
        translate([-box_w / 2 - 1.0, esp_cy - 5.5, floor_t + 5.0])
            cube([wall_t + 5.0, 11.0, 6.0]);

        // 5. TOF200C-VL53L0X Laser Sensor Bay (Front-Right Nose, -Y facing)
        translate([tof_cx - tof_l / 2, tof_cy - tof_w / 2, floor_t + 4.0])
            cube([tof_l, tof_w, box_h + 1]);
        // Unobstructed optical window facing forward (-Y)
        translate([tof_cx - 7.0, -box_l / 2 - 1.0, floor_t + 5.0])
            cube([14.0, wall_t + 6.0, 8.0]);

        // Internal wire routing channels between bays
        translate([-25.0, 0.0, floor_t + 7.0])
            cube([50.0, 5.0, box_h]);
        translate([-25.0, -28.0, floor_t + 7.0])
            cube([50.0, 5.0, box_h]);

        // 6. LEGO Technic Pin Bores & Counterbores
        for (g = inner_technic_grid) {
            technic_lug_bore(g[0], g[1], lug_z_bot, technic_beam_h);
        }
        if (use_side_technic_arms) {
            for (g = side_technic_grid) {
                technic_lug_bore(g[0], g[1], lug_z_bot, technic_beam_h);
            }
        }
    }
}

module enclosure_lid() {
    difference() {
        translate([0, box_y_center, 0])
            rounded_box(box_w, box_l, lid_t, r = 3.0);

        // OLED viewing window over ESP32-C3
        translate([esp_cx - 6.0, esp_cy - 7.0, -0.5])
            cube([12.0, 14.0, lid_t + 1.0]);

        // ESC ventilation slots
        for (dy = [-6, 0, 6]) {
            translate([esc_cx - 4.0, esc_cy + dy - 1.0, -0.5])
                cube([8.0, 2.0, lid_t + 1.0]);
        }

        // Clearances for inner Technic pin heads
        for (g = inner_technic_grid) {
            px = g[0] * technic_pitch;
            py = g[1] * technic_pitch;
            translate([px, py, -0.5])
                cylinder(h = lid_t + 1.0, d = technic_lug_od + 0.6);
        }
    }
}

module ghost_components() {
    // Battery
    color("DodgerBlue", 0.35)
        translate([bat_cx - 17.0, bat_cy - 37.5, floor_t])
            cube([34.0, 75.0, 16.0]);
    // 20A ESC
    color("Orange", 0.5)
        translate([esc_cx - 6.0, esc_cy - 11.75, floor_t + 3.0])
            cube([12.0, 23.5, 5.0]);
    // GY-BMI160
    color("LimeGreen", 0.5)
        translate([gyro_cx - 6.5, gyro_cy - 9.0, floor_t + 4.0])
            cube([13.0, 18.0, 3.0]);
    // ESP32-C3 OLED
    color("Crimson", 0.5)
        translate([esp_cx - 9.0, esp_cy - 11.25, floor_t + 4.0])
            cube([18.0, 22.5, 6.0]);
    // TOF200C-VL53L0X
    color("Gold", 0.5)
        translate([tof_cx - 10.0, tof_cy - 6.5, floor_t + 4.0])
            cube([20.0, 13.0, 3.5]);
}

// ==========================================
// Render Selection
// ==========================================
if (part_to_render == "tray") {
    enclosure_tray();
    if (show_ghost_components) ghost_components();
} else if (part_to_render == "lid") {
    enclosure_lid();
} else if (part_to_render == "print") {
    enclosure_tray();
    translate([box_w + 10, 0, 0])
        enclosure_lid();
} else {
    enclosure_tray();
    translate([0, 0, box_h + 0.2])
        enclosure_lid();
    if (show_ghost_components) ghost_components();
}
