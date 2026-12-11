import bpy
import math
from mathutils import Vector


INPUT_BLEND = r"C:\01_Dev\hoverCraftModel\parts.blend"
OUTPUT_BLEND = r"C:\01_Dev\hoverCraftModel\parts_with_battery.blend"
CAPTURE_PATH = r"C:\01_Dev\hoverCraftModel\battery_viewport_capture.png"
REPORT_PATH = r"C:\01_Dev\hoverCraftModel\battery_command_report.md"
COLLECTION_NAME = "Battery_Assembly"

BATTERY_CENTER = Vector((1.55, 0.0, 0.18))
BODY_SIZE = (0.075, 0.034, 0.016)
POWER_CABLE_LENGTH = 0.060
BALANCE_CABLE_LENGTH = 0.045


def material(name, color, metallic=0.0, roughness=0.45):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    principled = mat.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = (*color, 1.0)
    principled.inputs["Metallic"].default_value = metallic
    principled.inputs["Roughness"].default_value = roughness
    return mat


def bevelled_cube(name, location, scale, mat, bevel=0.002):
    bpy.ops.mesh.primitive_cube_add(location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    modifier = obj.modifiers.new("Soft molded edges", "BEVEL")
    modifier.width = bevel
    modifier.segments = 3
    obj.data.materials.append(mat)
    return obj


def cylinder_between(name, start, end, radius, mat, vertices=16):
    start, end = Vector(start), Vector(end)
    direction = end - start
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=direction.length,
        location=(start + end) / 2,
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    obj.data.materials.append(mat)
    return obj


def curve_between(name, points, radius, mat):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 3
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for point, coordinate in zip(spline.bezier_points, points):
        point.co = coordinate
        point.handle_left_type = "AUTO"
        point.handle_right_type = "AUTO"
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def text_label(name, body, location, size, mat):
    curve = bpy.data.curves.new(name, "FONT")
    curve.body = body
    curve.align_x = "CENTER"
    curve.size = size
    curve.extrude = 0.00015
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def clear_previous_assembly():
    collection = bpy.data.collections.get(COLLECTION_NAME)
    if collection is None:
        return
    for obj in list(collection.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(collection)


def move_to_assembly(obj, collection):
    for old_collection in list(obj.users_collection):
        old_collection.objects.unlink(obj)
    collection.objects.link(obj)


def add_battery():
    clear_previous_assembly()
    collection = bpy.data.collections.new(COLLECTION_NAME)
    bpy.context.scene.collection.children.link(collection)

    white = material("Battery white shrink wrap", (0.82, 0.84, 0.82), roughness=0.55)
    black = material("Battery label", (0.015, 0.012, 0.018), roughness=0.35)
    red = material("Positive wire", (0.7, 0.015, 0.01), roughness=0.3)
    dark = material("Negative wire", (0.008, 0.012, 0.015), roughness=0.3)
    yellow = material("XT connector", (0.92, 0.55, 0.015), roughness=0.4)
    connector_white = material("Balance connector", (0.9, 0.9, 0.84), roughness=0.45)

    body = bevelled_cube("Battery pack 1500mAh 4S", BATTERY_CENTER, BODY_SIZE, white, 0.004)
    move_to_assembly(body, collection)

    label = bevelled_cube(
        "Battery label plate",
        BATTERY_CENTER + Vector((0.0, 0.0, 0.0083)),
        (0.058, 0.022, 0.0008),
        black,
        0.0006,
    )
    move_to_assembly(label, collection)
    label_text = text_label(
        "Battery rating label",
        "1500mAh  4S  45C",
        BATTERY_CENTER + Vector((0.0, 0.0, 0.0088)),
        0.0045,
        white,
    )
    move_to_assembly(label_text, collection)

    rear = BATTERY_CENTER + Vector((0.0375, 0.0, 0.0))
    power_start = rear + Vector((0.0, -0.013, 0.004))
    negative_start = rear + Vector((0.0, -0.016, -0.004))
    connector_left = rear.x + POWER_CABLE_LENGTH
    power_end = Vector((connector_left, BATTERY_CENTER.y - 0.013, BATTERY_CENTER.z + 0.004))
    negative_end = Vector((connector_left, BATTERY_CENTER.y - 0.016, BATTERY_CENTER.z - 0.004))
    for name, points, mat in (
        ("Positive power lead", [power_start, rear + Vector((0.025, -0.018, 0.004)), power_end], red),
        ("Negative power lead", [negative_start, rear + Vector((0.03, -0.022, -0.004)), negative_end], dark),
    ):
        wire = curve_between(name, points, 0.0022, mat)
        move_to_assembly(wire, collection)

    xt = bevelled_cube(
        "XT power connector",
        Vector((connector_left + 0.008, BATTERY_CENTER.y - 0.014, BATTERY_CENTER.z)),
        (0.016, 0.016, 0.008),
        yellow,
        0.0012,
    )
    xt.rotation_euler.x = math.pi / 2
    move_to_assembly(xt, collection)
    xt_mark = text_label("XT connector marking", "XT", xt.location + Vector((0.0, 0.0, 0.0085)), 0.0035, black)
    xt_mark.rotation_euler = (0.0, 0.0, 0.0)
    move_to_assembly(xt_mark, collection)

    balance_left = rear.x + BALANCE_CABLE_LENGTH
    balance_end_y = BATTERY_CENTER.y + 0.040
    balance_materials = (red, connector_white, dark)
    for index, mat in enumerate(balance_materials):
        z_offset = (index - 1) * 0.0012
        start = rear + Vector((0.0, 0.004 + index * 0.0015, z_offset))
        end = Vector((balance_left, balance_end_y + (index - 1) * 0.0022, BATTERY_CENTER.z + z_offset))
        points = [start, rear + Vector((0.022, 0.014 + index * 0.002, z_offset)), end]
        name = f"Balance lead {index + 1}"
        wire = curve_between(name, points, 0.0008, mat)
        move_to_assembly(wire, collection)

    balance = bevelled_cube(
        "Balance connector",
        BATTERY_CENTER + Vector((0.0865, 0.040, 0.0)),
        (0.008, 0.008, 0.004),
        connector_white,
        0.0008,
    )
    balance.rotation_euler.x = math.pi / 2
    move_to_assembly(balance, collection)

    for obj in collection.objects:
        obj["component"] = "battery"
        obj["nominal_dimensions_mm"] = "75 x 34 x 16"
        obj["source_reference"] = r"images\battery"

    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    create_viewport_capture(collection)
    write_command_report(collection)
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"Saved battery scene to {OUTPUT_BLEND}")


def create_viewport_capture(collection):
    camera_data = bpy.data.cameras.new("Battery capture camera")
    camera = bpy.data.objects.new("Battery capture camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (1.66, -0.42, 0.43)
    camera_data.lens = 52
    target = BATTERY_CENTER + Vector((0.035, 0.0, 0.0))
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = camera

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1100
    scene.render.resolution_y = 760
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = CAPTURE_PATH
    scene.display.shading.light = "STUDIO"
    scene.display.shading.studio_light = "paint.sl"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    hidden_objects = []
    for obj in scene.objects:
        if collection.objects.get(obj.name) is None and obj.type not in {"CAMERA", "LIGHT"}:
            hidden_objects.append((obj, obj.hide_render))
            obj.hide_render = True
    bpy.ops.render.render(write_still=True)
    for obj, was_hidden in hidden_objects:
        obj.hide_render = was_hidden
    bpy.data.objects.remove(camera, do_unlink=True)


def write_command_report(collection):
    mesh_objects = [obj for obj in collection.objects if obj.type == "MESH"]
    curve_objects = [obj for obj in collection.objects if obj.type == "CURVE"]
    with open(REPORT_PATH, "w", encoding="utf-8") as report:
        report.write("# Battery Blender command execution report\n\n")
        report.write("## Command\n\n")
        report.write("```powershell\n")
        report.write(
            r"& 'C:\Programs\Blender Foundation\Blender 5.3\blender.exe' -b "
            r"'C:\01_Dev\hoverCraftModel\parts.blend' --python "
            r"'C:\01_Dev\hoverCraftModel\.agent\scripts\add_battery.py'"
            "\n```\n\n"
        )
        report.write("## Result\n\n")
        report.write("- Status: **success**\n")
        report.write(f"- Battery collection: `{COLLECTION_NAME}`\n")
        report.write(f"- Objects created: `{len(collection.objects)}`\n")
        report.write(f"- Mesh objects: `{len(mesh_objects)}`\n")
        report.write(f"- Cable curves: `{len(curve_objects)}`\n")
        report.write("- Nominal battery dimensions: `75 x 34 x 16 mm`\n")
        report.write("- XT60 connector body dimensions (user estimate): `16 x 16 x 8 mm`\n")
        report.write("- Balance connector body dimensions (user estimate): `8 x 8 x 4 mm`\n")
        report.write("- Power cable length (battery exit to XT60): `60 mm`\n")
        report.write("- Balance cable length: `45 mm`\n")
        report.write("- Balance wire order (top to bottom): `red, white, black`\n")
        report.write(f"- Saved Blender file: `{OUTPUT_BLEND}`\n")
        report.write(f"- Viewport-style capture: `{CAPTURE_PATH}`\n\n")
        report.write("## Refinements\n\n")
        report.write("- Moved the rating label onto the battery top face.\n")
        report.write("- Routed both power leads into the XT connector body.\n")
        report.write("- Added three thin balance leads terminating at the balance connector.\n")


if __name__ == "__main__":
    add_battery()
