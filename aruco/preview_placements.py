"""Render placement proposals ONLY; never edit models/ or active rack configuration.

Uses the uploaded STL and the current dish geometry. All textures are the existing
30 mm markers with their 5 mm white margins, placed on 40 mm square surfaces.
Run from the repository root: python aruco/preview_placements.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import mujoco
import numpy as np
from PIL import Image

from pipette_sim import specs as S
from pipette_sim.scene_builder import look_at, _dish, _shell_mesh, SceneConfig, Placement

FOLDER = Path(__file__).resolve().parent / "placement_preview"
FOLDER.mkdir(exist_ok=True)
PNG_SIDE = 1200
TILE_M = .040
HALF = TILE_M / 2
POSITIONS = [
    dict(id=17, label="FRONT TAB", position_m=[0, -.0502, .150], normal=[0, -1, 0], surface_mm=[40, 40]),
    dict(id=11, label="BACK TAB", position_m=[0, .0502, .150], normal=[0, 1, 0], surface_mm=[40, 40]),
    dict(id=12, label="LEFT SUPPORT", position_m=[-.0502, .0003, .0952], normal=[-1, 0, 0], surface_mm=[50, 150]),
    dict(id=13, label="RIGHT SUPPORT", position_m=[.0502, .0005, .0962], normal=[1, 0, 0], surface_mm=[50, 150]),
    dict(id=14, label="DISH FLOOR CENTER", position_m=[0, 0, S.DISH_FLOOR_Z + .0002], normal=[0, 0, 1], surface_mm=[2*S.DISH.radius*1000]*2),
]


def values(v):
    return " ".join(f"{float(x):.10g}" for x in v)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tag_quat(normal):
    normal = np.asarray(normal, float)
    up = np.array([0., 0., 1.]) if normal[2] == 0 else np.array([0., 1., 0.])
    right = np.cross(up, normal)
    rotation = np.column_stack((right, up, normal))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    return quat


def create_scene(kind):
    root = ET.Element("mujoco", model="aruco_placement_proposal_only")
    ET.SubElement(root, "compiler", angle="radian")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(PNG_SIDE), offheight=str(PNG_SIDE))
    ET.SubElement(visual, "headlight", ambient=".55 .55 .55", diffuse=".45 .45 .45", specular="0 0 0")
    ET.SubElement(visual, "quality", offsamples="4", shadowsize="2048")
    ET.SubElement(visual, "map", znear=".001", zfar="10")
    asset = ET.SubElement(root, "asset")
    # UVs explicitly associate image top with the top of each marker face.
    ET.SubElement(asset, "mesh", name="marker_surface", vertex=values([-HALF, -HALF, 0, HALF, -HALF, 0, HALF, HALF, 0, -HALF, HALF, 0]),
                  face="0 1 2 0 2 3", texcoord="0 1 1 1 1 0 0 0", inertia="shell")
    for item in POSITIONS:
        if (item["id"] == 14) != (kind == "dish"):
            continue
        marker = item["id"]
        ET.SubElement(asset, "texture", name=f"tag_{marker}", type="2d", file=str(ROOT / "aruco" / f"aruco_tag_{marker}.png"))
        ET.SubElement(asset, "material", name=f"tag_material_{marker}", texture=f"tag_{marker}",
                      texrepeat="1 1", texuniform="false", rgba="1 1 1 1", specular="0", shininess="0", emission=".12")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos=".25 -.35 .55", diffuse=".7 .7 .7", specular="0 0 0")
    ET.SubElement(world, "light", pos="-.3 .25 .35", diffuse=".4 .4 .4", specular="0 0 0")
    ET.SubElement(world, "geom", name="studio_floor", type="plane", size="1 1 .01", rgba=".20 .24 .29 1")
    if kind == "rack":
        ET.SubElement(asset, "mesh", name="uploaded_rack", file=str(ROOT / "models/assets/tubeholderstl.stl"), scale=".001 .001 .001")
        parent = ET.SubElement(world, "body", name="preview_rack")
        ET.SubElement(parent, "geom", type="mesh", mesh="uploaded_rack", pos="-.05 .05 0",
                      quat=".7071067812 .7071067812 0 0", rgba=".83 .86 .88 1", contype="0", conaffinity="0")
    else:
        # Reuse the existing dish's visible geometry, with its material names.
        ET.SubElement(asset, "material", name="glass", rgba=".80 .90 .95 .25", specular=".2")
        ET.SubElement(asset, "material", name="accent_purple", rgba=".62 .52 .86 1")
        ET.SubElement(asset, "material", name="liquid", rgba="1 1 1 1")
        shell = ET.fromstring(_shell_mesh("dish_shell", S.DISH.radius + S.DISH_WALL, S.DISH.radius, S.DISH.depth, n=48))
        asset.append(shell)
        asset.append(ET.fromstring(_shell_mesh("dish_trim", S.DISH.radius + S.DISH_WALL, S.DISH.radius, .001, n=48)))
        dish_xml = "\n".join(_dish(SceneConfig(dish=Placement(0, 0)), include_markers=False))
        parent = ET.fromstring(dish_xml)
        for geom in list(parent.findall("geom")):
            if geom.get("class") not in ("env_both", "env_vis"):
                parent.remove(geom)
            else:
                geom.attrib.pop("class", None)
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
        world.append(parent)
    for item in POSITIONS:
        if (item["id"] == 14) != (kind == "dish"):
            continue
        ET.SubElement(parent, "geom", name=f"preview_tag_{item['id']}", type="mesh", mesh="marker_surface",
                      pos=values(item["position_m"]), quat=values(tag_quat(item["normal"])),
                      material=f"tag_material_{item['id']}", contype="0", conaffinity="0", density="0")
    return root, world


def screen_point(model, data, camera, world):
    camera = model.camera(camera).id
    local = data.cam_xmat[camera].reshape(3, 3).T @ (np.asarray(world) - data.cam_xpos[camera])
    f = PNG_SIDE / (2 * np.tan(np.radians(model.cam_fovy[camera]) / 2))
    return tuple(int(round(v)) for v in (PNG_SIDE/2 + f*local[0]/-local[2], PNG_SIDE/2 - f*local[1]/-local[2]))


def panel(image, title, subtitle, labels, note):
    """Annotations live outside the actual tag images; never paint over code bits."""
    image = cv2.copyMakeBorder(image, 100, 95, 0, 0, cv2.BORDER_CONSTANT, value=(248, 246, 242))
    cv2.putText(image, title, (30, 42), cv2.FONT_HERSHEY_SIMPLEX, .9, (55, 42, 27), 2, cv2.LINE_AA)
    cv2.putText(image, subtitle, (30, 77), cv2.FONT_HERSHEY_SIMPLEX, .55, (100, 85, 65), 1, cv2.LINE_AA)
    for anchor, text, side, bounds in labels:
        x, y = anchor[0], anchor[1] + 100
        label_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)[0][0]
        label_x = 28 if side == "left" else PNG_SIDE - label_width - 28
        label_y = y - 35 if "TAB" in text else y + 45
        cv2.rectangle(image, (label_x-8, label_y-28), (label_x+label_width+8, label_y+12), (248, 246, 242), -1)
        cv2.putText(image, text, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, .6, (75, 55, 25), 2, cv2.LINE_AA)
        start = (label_x+label_width+8, label_y-5) if side == "left" else (label_x-8, label_y-5)
        end = (bounds[0] - 8 if side == "left" else bounds[2] + 8, y)
        cv2.line(image, start, end, (255, 220, 90), 2, cv2.LINE_AA)
    y = image.shape[0] - 57
    cv2.putText(image, "PREVIEW ONLY  |  30 mm black code + 5 mm white per side = 40 mm tile", (28, y),
                cv2.FONT_HERSHEY_SIMPLEX, .54, (70, 55, 35), 1, cv2.LINE_AA)
    cv2.putText(image, note, (28, y+30), cv2.FONT_HERSHEY_SIMPLEX, .5, (100, 85, 65), 1, cv2.LINE_AA)
    return image


def main():
    protected = [ROOT / name for name in ("models/scene.xml", "models/assets/tubeholderstl.stl",
                                         "pipette_sim/scene_builder.py", "config/rack_layout.json", "aruco/tag_manifest.json")]
    before = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    views = [
        dict(name="rack_front_right", kind="rack", camera=[.27, -.38, .25], target=[0,0,.098], fovy=30,
             title="Rack: FRONT + RIGHT support", subtitle="Front = rack -Y. Tag 17 replaces 10; tag tops point up.", ids=[17,13]),
        dict(name="rack_back_left", kind="rack", camera=[-.27, .38, .25], target=[0,0,.098], fovy=30,
             title="Rack: BACK + LEFT support", subtitle="Back = rack +Y. Opposite upper tab and opposite broad support face.", ids=[11,12]),
        dict(name="dish_floor", kind="dish", camera=[0, -.012, .22], target=[0,0,.005], fovy=42,
             title="Dish: ID 14 centered on the inside floor", subtitle="The marker faces UP into the camera, not down against the bench.", ids=[14]),
    ]
    validations, outputs = [], []
    for view in views:
        root, world = create_scene(view["kind"])
        ET.SubElement(world, "camera", name="preview", pos=values(view["camera"]),
                      xyaxes=look_at(view["camera"], view["target"]), fovy=str(view["fovy"]))
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, width=PNG_SIDE, height=PNG_SIDE) as renderer:
            renderer.update_scene(data, camera="preview")
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        _, detected, _ = detector.detectMarkers(image)
        found = sorted(detected.ravel().tolist()) if detected is not None else []
        print(view["name"], "expected", view["ids"], "decoded", found)
        validations.append(dict(view=view["name"], expected_ids=sorted(view["ids"]), decoded_ids=found))
        labels=[]
        for i, marker_id in enumerate(view["ids"]):
            item=next(p for p in POSITIONS if p["id"]==marker_id)
            anchor=screen_point(model,data,"preview",item["position_m"])
            normal=np.asarray(item["normal"],float)
            up=np.array([0.,0.,1.]) if normal[2]==0 else np.array([0.,1.,0.])
            right=np.cross(up,normal)
            corners=[screen_point(model,data,"preview",np.asarray(item["position_m"])+dx*right+dy*up)
                     for dx,dy in ((-HALF,-HALF),(-HALF,HALF),(HALF,-HALF),(HALF,HALF))]
            corners=np.array(corners)
            bounds=(*corners.min(axis=0),*corners.max(axis=0))
            labels.append((anchor,f"ID {marker_id} - {item['label']}","left" if i==0 else "right",bounds))
        note = "Upper tabs: 40 x 40 mm, so the white tile fits edge-to-edge. Supports: 50 mm wide."
        if view["kind"]=="dish":
            note=f"Dish opening: {2000*S.DISH.radius:.1f} mm. Nominal 40 mm tile shown; physical batch tile is 37.6 mm."
        image=panel(image, view["title"], view["subtitle"], labels, note)
        _, annotated_ids, _=detector.detectMarkers(image)
        annotated_found=sorted(annotated_ids.ravel().tolist()) if annotated_ids is not None else []
        if annotated_found != sorted(view["ids"]):
            raise RuntimeError("Annotations obscured a marker or a marker is not decodable in the preview")
        validations[-1]["annotated_decoded_ids"]=annotated_found
        output=FOLDER / f"{view['name']}.png"
        if not cv2.imwrite(str(output),image):
            raise RuntimeError(f"Could not save {output}")
        outputs.append(output)
    after={str(path.relative_to(ROOT)):digest(path) for path in protected}
    if before!=after:
        raise RuntimeError("A protected model/configuration changed during preview generation")
    # Compact contact sheet for a single review image.
    sheets=[]
    for path in outputs:
        img=Image.open(path).convert("RGB")
        img=img.resize((600,698),Image.Resampling.LANCZOS)
        sheets.append(img)
    sheet=Image.new("RGB",(1800,698),"white")
    for i,img in enumerate(sheets):
        sheet.paste(img,(600*i,0))
    sheet.save(FOLDER / "all_placements.png")
    proposal=dict(status="PLACEMENT_REFERENCE_NO_MODEL_EDITS",dictionary="DICT_4X4_50",
                  marker_length_m=.03,white_margin_each_side_m=.005,tile_size_m=.04,
                  rack_frame="Footprint center; front=-Y; back=+Y; left=-X; right=+X; Z up",
                  placement_offset_m=.0002,
                  markers=POSITIONS,views=validations,protected_files_unchanged=before==after,
                  protected_file_hashes=after,
                  notes=["No active model or detection configuration was modified.",
                         "Tabs are exactly the 40 mm tile size; do not crop the white margins.",
                         "Support tags use the outward broad faces, not their 10 mm-thick edges.",
                         "Dish marker sits on the upper face of the bottom, facing up.",
                         "Tag 17 replaces retired tag 10 at the same front mount.",
                         "Tags 12/13 centers use reported physical white-edge offsets; other mounts and all orientations remain nominal.",
                         "See docs/labware_mounting.txt; this preview uses nominal 40 mm tiles, not physical 37.6 mm tiles."])
    (FOLDER / "proposal.json").write_text(json.dumps(proposal,indent=2)+"\n",encoding="utf-8")
    print("Saved previews in",FOLDER,"; active model/configuration hashes unchanged.")


if __name__=="__main__":
    main()
