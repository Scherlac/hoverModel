// ==========================================
// Parametric Multi-Row Manifold + Two 5-Length LEGO Technic Mounts
// + Upturned Front & Smaller Rear Ski Noses
// + 80° Rearward-Aimed Air Exit Nozzles (10° Backward Tilt)
// ==========================================

// --- 2D Hole Array Parameters (Bottom Side) ---
hole_rows = 10; // Number of rows along the Y-axis
hole_cols = 4; // Number of holes per row along the X-axis
hole_diameter = 1.6; // Diameter of each bottom hole (mm)
row_pitch_y = 12.0; // Center-to-center spacing between rows along Y (mm)
margin_x = 4.0; // Distance from X edges to outer holes (mm)
margin_y = 6.0; // Distance from Y ends to outer rows (mm)
jet_backward_tilt_deg = -20.0; // Tilt angle toward the rear (+Y): 10° = 80° exit angle from plate

// --- Plate Dimensions (mm) ---
plate_width_x = 45.0; // Plate dimension along X-axis (mm)
plate_length_y =
  (hole_rows > 1) ? (hole_rows - 1) * row_pitch_y + 2 * margin_y
  : 2 * margin_y; // Auto-calculated flat Y-length: 120.0 mm
plate_thickness = 1.80; // Solid base thickness (mm)

// --- Front & Rear Ski Nose Parameters ---
enable_ski_noses = true; // Toggle upturned front and rear ski tips
front_ski_length = 14.0; // Forward reach of the front ski nose beyond Y=0 (mm)
front_ski_lift = 5.5; // Upward tip height of the front ski nose (mm)
rear_ski_length = 8.0; // Rearward reach of the smaller rear ski nose (mm)
rear_ski_lift = 3.0; // Upward tip height of the smaller rear ski nose (mm)
ski_tip_roundness = 6.0; // Corner rounding radius on the ski tips in X-Y (mm)

// --- Narrow & Tall Channel Shape + Taper ---
channel_aspect_ratio = 1.8; // Height-to-width ratio (>1.0 = narrower & taller)
taper_main_spine = true; // Tapers the longitudinal Y-spine toward both ends
taper_row_runners = true; // Tapers the transverse X-ribs toward the left/right edges
end_taper_ratio = 0.45; // End size multiplier relative to center (0.45 = 45%)

// --- Manifold & Centered Orthogonal Intake ---
wall_thickness = 0.92; // Minimum wall thickness around internal channels (mm)
intake_height = 8.5; // Total height of vertical intake above main spine top (mm)
intake_transition_h = 3.5; // Height of smooth circular-to-narrow funnel transition (mm)
match_turbine_pipe = true; // Match turbine small outlet ID/OD for silicone tubing sleeve
intake_pipe_id = 6.5; // Matched inner diameter (mm)
intake_pipe_od = 8.5; // Matched outer diameter for 8.5mm silicone pipe (mm)
enable_intake_socket = false; // Disabled when connecting via external silicone tubing
intake_socket_id = 11.20; // Slip-fit female socket ID (used only if enable_intake_socket = true)
intake_socket_depth = 5.5; // Depth of slip-fit nozzle socket at top of intake (mm)
intake_socket_chamfer = 1.0; // Top lead-in chamfer height for nozzle insertion (mm)
intake_socket_wall = 1.4; // Outer wall thickness around the slip-fit socket (mm)
use_optimal_pipe = true; // Auto-calculate optimal flow areas by hole count
manual_pipe_id = 6.0; // Used only if use_optimal_pipe = false
diameter_scale_factor = 1.5; // Multiplier applied to calculated bore diameters
diameter_scale_factor2 = 1.5; // Multiplier applied to calculated bore diameters

// --- LEGO Technic Mount Parameters (Two 5-Length Beams) ---
enable_lego_mounts = true; // Toggle the two 5-hole LEGO Technic mounts
lego_orient_along_x = true; // true = across X-width (perpendicular to spine), false = along Y
lego_holes = 5; // 5-length LEGO Technic beam (4 * 8mm = 32mm hole span)
lego_height = 9.6; // 9.6mm (1 LEGO brick height) ensures full pin depth above ribs
lego_z_offset = 3.9; // +0.5 LEGO Technic Z-offset (7.8mm / 2 = 3.9mm) for 1.0 LEGO (7.8mm) spacer fit
lego_bay_index = 1; // Places mounts in the clear bay between rows 3 & 4 from each end
lego_offset_x = 0.0; // X offset from plate center (used when lego_orient_along_x = true)
lego_hole_tolerance = 0.15; // PLA fit tolerance for 4.8mm Technic pins (mm)

// --- Visualization ---
cutaway_view = false; // Set true to slice lengthwise and inspect internal bores
$fn = 64;

/// 3D Printing Parameters
print_layer_h = 0.2; // Layer height for 3D printing (mm)
print_1_layer_z = print_layer_h; // Z-height after one layer (mm)
print_2_layer_z = 2 * print_layer_h; // Z-height after two layers (mm)


// ==========================================
// Optimal Flow Area & Narrow/Tall Sizing Math
// ==========================================
total_holes = hole_rows * hole_cols;
single_hole_area = PI * pow(hole_diameter / 2, 2);
total_hole_area = total_holes * single_hole_area;

// 1. Centered Circular Vertical Intake ID/OD
raw_intake_id = 2 * sqrt(total_hole_area / PI);
max_allowed_id = min(plate_width_x, plate_length_y) - (2 * wall_thickness);
auto_intake_id = diameter_scale_factor * (use_optimal_pipe ? min(raw_intake_id, max_allowed_id) : manual_pipe_id);
intake_id = match_turbine_pipe ? intake_pipe_id : auto_intake_id;
intake_od = match_turbine_pipe ? intake_pipe_od : (intake_id + 2 * wall_thickness);

// 2. Main Longitudinal Spine (runs along Y-axis, feeds half_rows on each side of center)
spine_eq_center = diameter_scale_factor * (
  use_optimal_pipe ? 2 * sqrt(( (total_holes / 2) * single_hole_area) / PI)
  : intake_id * 0.85
);
spine_eq_end = diameter_scale_factor2 *
  (taper_main_spine ? max(hole_diameter * 1.6, spine_eq_center * end_taper_ratio)
  : spine_eq_center);

spine_w_center = spine_eq_center / sqrt(channel_aspect_ratio);
spine_h_center = spine_eq_center * sqrt(channel_aspect_ratio);
spine_w_end = spine_eq_end / sqrt(channel_aspect_ratio);
spine_h_end = spine_eq_end * sqrt(channel_aspect_ratio);

// 3. Transverse Row Ribs (run along X-axis, each half-rib feeds hole_cols / 2)
half_row_holes = ceil(hole_cols / 2);
row_eq_center = diameter_scale_factor * (
  use_optimal_pipe ? max(hole_diameter * 1.5, 2 * sqrt((half_row_holes * single_hole_area) / PI))
  : (manual_pipe_id / sqrt(hole_rows))
);
row_eq_end =
  diameter_scale_factor2 * (taper_row_runners ? max(hole_diameter * 1.2, row_eq_center * end_taper_ratio)
  : row_eq_center);

row_w_center = row_eq_center / sqrt(channel_aspect_ratio);
row_h_center = row_eq_center * sqrt(channel_aspect_ratio);
row_w_end = row_eq_end / sqrt(channel_aspect_ratio);
row_h_end = row_eq_end * sqrt(channel_aspect_ratio);

// 4. Safe Z-Heights
row_base_z = plate_thickness + 0.15;
spine_base_z = plate_thickness + 0.15;
spine_top_outer_z = spine_base_z + spine_h_center + wall_thickness;

// Grid spacing
first_x = margin_x;
last_x = plate_width_x - margin_x;
col_pitch_x = (hole_cols > 1) ? (last_x - first_x) / (hole_cols - 1) : 0;

first_y = margin_y;
last_y = plate_length_y - margin_y;

// Auto-centered Y coordinates inside the clear bay between transverse ribs
bay_idx = min(max(0, lego_bay_index), max(0, hole_rows - 2));
lego_y_front = first_y + (bay_idx + 0.5) * row_pitch_y;
lego_y_back = last_y - (bay_idx + 0.5) * row_pitch_y;

echo(str("Flat Plate (X x Y): ", plate_width_x, " x ", plate_length_y, " mm"));
echo(str("Nozzle Exit Angle: ", 90 - jet_backward_tilt_deg, " deg (", jet_backward_tilt_deg, " deg backward tilt)"));

// ==========================================
// Ski Nose Module (Smooth Upturned Tangent Curve)
// ==========================================
module ski_nose(width_x, ski_len, ski_lift, thickness, corner_r) {
  L = max(1.0, ski_len);
  H = min(max(0.2, ski_lift), L * 0.9);
  R = (L * L + H * H) / (2 * H);
  r_tip = min(corner_r, min(width_x / 2 - 0.1, L * 0.8));

  intersection() {
    translate([0, 0, R])
      rotate([0, 90, 0])
        difference() {
          cylinder(h=width_x, r=R);
          translate([0, 0, -1])
            cylinder(h=width_x + 2, r=R - thickness);
          translate([-R - 2, -R - 2, -1])
            cube([R + 2, 2 * R + 4, width_x + 2]);
          translate([-R - 2, L, -1])
            cube([2 * R + 4, R + 2, width_x + 2]);
          translate([-R - 2, -R - 2, -1])
            cube([2 * R + 4, R + 2, width_x + 2]);
        }

    hull() {
      translate([0, -1.0, -5])
        cube([width_x, 1.5, H + thickness + 15]);

      if (r_tip > 0.2) {
        translate([r_tip, L - r_tip, -5])
          cylinder(h=H + thickness + 15, r=r_tip);
        translate([width_x - r_tip, L - r_tip, -5])
          cylinder(h=H + thickness + 15, r=r_tip);
      } else {
        translate([0, L - 0.5, -5])
          cube([width_x, 0.5, H + thickness + 15]);
      }
    }
  }
}

// ==========================================
// LEGO Technic Vertical Mount Modules
// ==========================================
module lego_technic_outer(cx, cy, holes, h, along_x) {
  pitch = 8.0;
  beam_w = 7.8;
  span = (holes - 1) * pitch;
  total_h = h + lego_z_offset;

  translate([cx, cy, plate_thickness - 0.1]) {
    rotate([0, 0, along_x ? 0 : 90]) {
      translate([-span / 2, 0, 0]) {
        hull() {
          cylinder(h=total_h + 0.1, d=beam_w);
          translate([span, 0, 0])
            cylinder(h=total_h + 0.1, d=beam_w);
        }
      }
    }
  }
}

module lego_technic_holes(cx, cy, holes, h, tol, along_x) {
  pitch = 8.0;
  pin_d = 4.8 + tol;
  cbore_d = 6.2 + tol;
  cbore_depth = 0.85;
  span = (holes - 1) * pitch;
  total_h = h + lego_z_offset;

  difference() {
    translate([cx, cy, plate_thickness]) {
      rotate([0, 0, along_x ? 0 : 90]) {
        translate([-span / 2, 0, 0]) {
          for (i = [0:holes - 1]) {
            translate([i * pitch, 0, 0]) {
              translate([0, 0, lego_z_offset + 0.3])
                cylinder(h=h, d=pin_d);
              translate([0, 0, total_h - cbore_depth])
                cylinder(h=cbore_depth + 0.5, d=cbore_d);
            }
          }
        }
      }
    }
    manifold_outer_pipes();
  }
}

// ==========================================
// Helper Modules: Straight-Walled Arch Profiles
// ==========================================
module inner_arch_node(pos, w, h) {
  translate([pos[0], pos[1], pos[2] + h / 2])
    scale([w, w, h])
      sphere(d=1.0);
}

module outer_arch_node(pos, inner_w, inner_h, wall) {
  ow = inner_w + 2 * wall;
  oh = inner_h + 2 * wall;
  equator_z = pos[2] + (inner_h / 2);
  stem_h = max(0.2, equator_z - plate_thickness);

  union() {
    translate([pos[0], pos[1], plate_thickness - 0.05])
      cylinder(h=stem_h + 0.05, d=ow);

    translate([pos[0], pos[1], equator_z])
      scale([ow, ow, oh])
        sphere(d=1.0);
  }
}

module spine_loft(is_outer) {
  mid_x = plate_width_x / 2;
  mid_y = plate_length_y / 2;

  hull() {
    if (is_outer) {
      outer_arch_node([mid_x, mid_y, spine_base_z], spine_w_center, spine_h_center, wall_thickness);
      outer_arch_node([mid_x, first_y, spine_base_z], spine_w_end, spine_h_end, wall_thickness);
    } else {
      inner_arch_node([mid_x, mid_y, spine_base_z], spine_w_center, spine_h_center);
      inner_arch_node([mid_x, first_y, spine_base_z], spine_w_end, spine_h_end);
    }
  }
  hull() {
    if (is_outer) {
      outer_arch_node([mid_x, mid_y, spine_base_z], spine_w_center, spine_h_center, wall_thickness);
      outer_arch_node([mid_x, last_y, spine_base_z], spine_w_end, spine_h_end, wall_thickness);
    } else {
      inner_arch_node([mid_x, mid_y, spine_base_z], spine_w_center, spine_h_center);
      inner_arch_node([mid_x, last_y, spine_base_z], spine_w_end, spine_h_end);
    }
  }
}
module row_rib_loft(ry, is_outer) {
  mid_x = plate_width_x / 2;
  hull() {
    if (is_outer) {
      outer_arch_node([mid_x, ry, row_base_z], row_w_center, row_h_center, wall_thickness);
      outer_arch_node([first_x, ry, row_base_z], row_w_end, row_h_end, wall_thickness);
    } else {
      inner_arch_node([mid_x, ry, row_base_z], row_w_center, row_h_center);
      inner_arch_node([first_x, ry, row_base_z], row_w_end, row_h_end);
    }
  }
  hull() {
    if (is_outer) {
      outer_arch_node([mid_x, ry, row_base_z], row_w_center, row_h_center, wall_thickness);
      outer_arch_node([last_x, ry, row_base_z], row_w_end, row_h_end, wall_thickness);
    } else {
      inner_arch_node([mid_x, ry, row_base_z], row_w_center, row_h_center);
      inner_arch_node([last_x, ry, row_base_z], row_w_end, row_h_end);
    }
  }
}
module intake_assembly(is_outer) {
  mid_x = plate_width_x / 2;
  mid_y = plate_length_y / 2;
  w_off = is_outer ? 2 * wall_thickness : 0;
  d_top = is_outer ? intake_od : intake_id;
  d_socket = is_outer ? (intake_socket_id + 2 * intake_socket_wall) : intake_socket_id;
  w_bot = spine_w_center + w_off;
  l_bot = max(spine_w_center, intake_id * 1.15) + w_off;
  funnel_base_z = spine_base_z + (spine_h_center * 0.55);
  funnel_top_z = spine_top_outer_z + intake_transition_h;
  pipe_top_z = spine_top_outer_z + intake_height;
  socket_bot_z = max(funnel_top_z + 1.0, pipe_top_z - intake_socket_depth);
  socket_taper_z = socket_bot_z - 1.5;
  union() {
    hull() {
      translate([mid_x, mid_y, funnel_base_z])
        scale([w_bot, l_bot, 0.4])
          sphere(d=1.0);
      translate([mid_x, mid_y, funnel_top_z])
        cylinder(h=0.2, d=d_top);
    }
    if (enable_intake_socket) {
      translate([mid_x, mid_y, funnel_top_z])
        cylinder(h=max(0.5, socket_taper_z - funnel_top_z + 0.1), d=d_top);
      hull() {
        translate([mid_x, mid_y, socket_taper_z])
          cylinder(h=0.2, d=d_top);
        translate([mid_x, mid_y, socket_bot_z])
          cylinder(h=0.2, d=d_socket);
      }
      translate([mid_x, mid_y, socket_bot_z])
        cylinder(h=max(0.5, pipe_top_z - socket_bot_z + (is_outer ? 0 : 1.0)), d=d_socket);
      if (!is_outer && intake_socket_chamfer > 0) {
        translate([mid_x, mid_y, pipe_top_z - intake_socket_chamfer])
          cylinder(
            h=intake_socket_chamfer + 0.05,
            d1=intake_socket_id,
            d2=intake_socket_id + 2 * (intake_socket_chamfer + 0.05)
          );
      }
    } else {
      translate([mid_x, mid_y, funnel_top_z])
        cylinder(h=max(0.5, pipe_top_z - funnel_top_z + (is_outer ? 0 : 1.0)), d=d_top);
    }
  }
}
module manifold_outer_pipes() {
  mid_y = plate_length_y / 2;
  union() {
    if (hole_rows > 1) {
      spine_loft(is_outer=true);
    }
    for (r = [0:hole_rows - 1]) {
      ry = (hole_rows == 1) ? mid_y : first_y + r * row_pitch_y;
      row_rib_loft(ry, is_outer=true);
    }
    intake_assembly(is_outer=true);
  }
}
// ==========================================
// Outer Shell & Internal Fluid Network
// ==========================================
module outer_shell() {
  mid_x = plate_width_x / 2;
  union() {
    // 1. Flat base plate
    cube([plate_width_x, plate_length_y, plate_thickness]);
    // 2. Upturned Front Ski Nose (at Y = 0, extending toward -Y)
    if (enable_ski_noses && front_ski_length > 0) {
      translate([plate_width_x, 0.05, 0])
        rotate([0, 0, 180])
          ski_nose(plate_width_x, front_ski_length + 0.05, front_ski_lift, plate_thickness, ski_tip_roundness);
    }
    // 3. Smaller Upturned Rear Ski Nose (at Y = plate_length_y, extending toward +Y)
    if (enable_ski_noses && rear_ski_length > 0) {
      translate([0, plate_length_y - 0.05, 0])
        ski_nose(plate_width_x, rear_ski_length + 0.05, rear_ski_lift, plate_thickness, ski_tip_roundness * 0.7);
    }
    // 4. Manifold pipes & centered intake
    manifold_outer_pipes();
    // 5. Two 5-Length Vertical LEGO Technic Mounts
    if (enable_lego_mounts) {
      lego_technic_outer(mid_x + lego_offset_x, lego_y_front, lego_holes, lego_height, lego_orient_along_x);
      lego_technic_outer(mid_x + lego_offset_x, lego_y_back, lego_holes, lego_height, lego_orient_along_x);
    }
  }
}
module internal_fluid_network() {
  mid_x = plate_width_x / 2;
  mid_y = plate_length_y / 2;
  union() {
    // 1. Centered Vertical Intake Bore + Internal Transition Funnel
    intake_assembly(is_outer=false);
    // 2. Narrow & Tall Tapered Main Longitudinal Spine Bore
    if (hole_rows > 1) {
      spine_loft(is_outer=false);
    }
    // 3. Narrow & Tall Tapered Transverse Row Bores + 80° Rearward-Aimed Drop Holes
    nozzle_top_z = row_base_z + (row_h_end / 2);
    nozzle_len = (nozzle_top_z - 0.16) / cos(jet_backward_tilt_deg);
    for (r = [0:hole_rows - 1]) {
      ry = (hole_rows == 1) ? mid_y : first_y + r * row_pitch_y;
      row_rib_loft(ry, is_outer=false);
      for (c = [0:hole_cols - 1]) {
        hx = first_x + c * col_pitch_x;
        // Anchored at the rib centerline (ry, nozzle_top_z) and tilted backward (+Y)
        // by jet_backward_tilt_deg (10° -> 80° exit relative to plate)
          // rotate([180 - jet_backward_tilt_deg, 0, 0])
          //   cylinder(h=nozzle_len, d=hole_diameter);
          hull() {
            translate([hx, ry, nozzle_top_z])
                rotate([180, 0, 0])
                  cylinder(h=print_layer_h, d=1.2*hole_diameter);
       // - jet_backward_tilt_deg     
            translate([hx, ry + sin(jet_backward_tilt_deg) * nozzle_len, print_1_layer_z])
              cylinder(h=print_layer_h, d=hole_diameter);



          }
      }
    }
    // 4. Protected LEGO Technic Pin Holes & Top Counterbores
    if (enable_lego_mounts) {
      lego_technic_holes(mid_x + lego_offset_x, lego_y_front, lego_holes, lego_height, lego_hole_tolerance, lego_orient_along_x);
      lego_technic_holes(mid_x + lego_offset_x, lego_y_back, lego_holes, lego_height, lego_hole_tolerance, lego_orient_along_x);
    }
  }
}
// ==========================================
// Final Assembly
// ==========================================
difference() {
  outer_shell();
  internal_fluid_network();
  if (cutaway_view) {
    translate([-5, -front_ski_length - 5, -5])
      cube([(plate_width_x / 2) + 5, plate_length_y + front_ski_length + rear_ski_length + 10, spine_top_outer_z + intake_height + 10]);
  }
}
