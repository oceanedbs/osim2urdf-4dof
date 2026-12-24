#!/usr/bin/env python3
"""
Quick structural comparison between an OpenSim .osim model and a URDF.

What it checks:
1) OpenSim joint parent/child offset frames for hip/knee/ankle
2) OpenSim CustomJoint spatial transform axes and coordinate couplings
3) URDF chain around the centered leg
4) Simple heuristics to flag common mismatch sources:
   - dropped joint-center offsets
   - missing coupled translations in the URDF knee
   - axis/sign/frame remapping issues
   - centered-leg simplification

Usage:
    osim2urdf compare model_scaled.osim model_single_leg_foot_base_boxes.urdf
"""

from __future__ import annotations
import sys
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def vec(text: str):
    if text is None:
        return None
    vals = [float(x) for x in text.strip().split()]
    return vals


def fmt(v):
    if v is None:
        return "None"
    return "[" + ", ".join(f"{x:+.6f}" for x in v) + "]"


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def find_osim_joint(root, name):
    for e in root.iter():
        if e.attrib.get("name") == name:
            return e
    return None


def get_child(parent, tag):
    for c in parent:
        if c.tag == tag:
            return c
    return None


def get_text(parent, tag, default=None):
    c = get_child(parent, tag)
    return c.text.strip() if c is not None and c.text is not None else default


def parse_osim_joint(root, name):
    joint = find_osim_joint(root, name)
    if joint is None:
        return None

    out = {
        "tag": joint.tag,
        "name": name,
        "coordinates": [],
        "frames": {},
        "spatial_axes": [],
    }

    coords = get_child(joint, "coordinates")
    if coords is not None:
        for c in coords:
            if "name" in c.attrib:
                out["coordinates"].append(c.attrib["name"])

    frames = get_child(joint, "frames")
    if frames is not None:
        for f in frames:
            fname = f.attrib.get("name", "unnamed")
            out["frames"][fname] = {
                "socket_parent": get_text(f, "socket_parent"),
                "translation": vec(get_text(f, "translation", "0 0 0")),
                "orientation": vec(get_text(f, "orientation", "0 0 0")),
            }

    st = get_child(joint, "SpatialTransform")
    if st is not None:
        for ta in st:
            axis_name = ta.attrib.get("name", "unnamed")
            coords_text = get_text(ta, "coordinates", "")
            axis = vec(get_text(ta, "axis", "0 0 0"))
            fun = get_child(ta, "LinearFunction")
            ftype = None
            coeffs = None
            if fun is not None:
                ftype = "LinearFunction"
                coeffs = vec(get_text(fun, "coefficients", ""))
            else:
                mf = get_child(ta, "MultiplierFunction")
                if mf is not None:
                    fun2 = None
                    for ch in mf.iter():
                        if ch.tag.endswith("Function") and ch is not mf:
                            fun2 = ch
                            break
                    if fun2 is not None:
                        ftype = f"Multiplier({fun2.tag})"
                        coeffs = vec(get_text(fun2, "coefficients", ""))
                    else:
                        ftype = "Multiplier(unknown)"
                else:
                    pf = get_child(ta, "PolynomialFunction")
                    if pf is not None:
                        ftype = "PolynomialFunction"
                        coeffs = vec(get_text(pf, "coefficients", ""))
                    else:
                        const = get_child(ta, "Constant")
                        if const is not None:
                            ftype = "Constant"
                            coeffs = [float(get_text(const, "value", "0"))]
                        else:
                            ftype = "Unknown"

            out["spatial_axes"].append({
                "name": axis_name,
                "coordinates": coords_text,
                "axis": axis,
                "function_type": ftype,
                "coefficients": coeffs,
            })

    return out


def urdf_joint_map(root):
    joints = {}
    for j in root.findall("joint"):
        joints[j.attrib["name"]] = j
    return joints


def parse_urdf_joint(joint):
    origin = joint.find("origin")
    axis = joint.find("axis")
    parent = joint.find("parent")
    child = joint.find("child")
    return {
        "name": joint.attrib["name"],
        "type": joint.attrib["type"],
        "parent": parent.attrib["link"] if parent is not None else None,
        "child": child.attrib["link"] if child is not None else None,
        "xyz": vec(origin.attrib.get("xyz", "0 0 0")) if origin is not None else [0, 0, 0],
        "rpy": vec(origin.attrib.get("rpy", "0 0 0")) if origin is not None else [0, 0, 0],
        "axis": vec(axis.attrib["xyz"]) if axis is not None else None,
    }


def print_osim_joint(info):
    print(f"\n=== OpenSim joint: {info['name']} ({info['tag']}) ===")
    print("Coordinates:", ", ".join(info["coordinates"]) if info["coordinates"] else "(none)")
    print("Frames:")
    for fname, f in info["frames"].items():
        print(f"  - {fname}")
        print(f"      socket_parent: {f['socket_parent']}")
        print(f"      translation : {fmt(f['translation'])}")
        print(f"      orientation : {fmt(f['orientation'])}")
    print("SpatialTransform:")
    for a in info["spatial_axes"]:
        print(f"  - {a['name']}: coord='{a['coordinates']}', axis={fmt(a['axis'])}, function={a['function_type']}, coeffs={a['coefficients']}")


def print_urdf_joint(info):
    print(f"  - {info['name']} ({info['type']})")
    print(f"      parent: {info['parent']}")
    print(f"      child : {info['child']}")
    print(f"      xyz   : {fmt(info['xyz'])}")
    print(f"      rpy   : {fmt(info['rpy'])}")
    if info["axis"] is not None:
        print(f"      axis  : {fmt(info['axis'])}")


def main(osim_path: str, urdf_path: str):
    osim_root = ET.parse(osim_path).getroot()
    urdf_root = ET.parse(urdf_path).getroot()

    print(f"OpenSim file: {osim_path}")
    print(f"URDF file   : {urdf_path}")

    # Relevant OpenSim joints
    hip = parse_osim_joint(osim_root, "hip_r")
    knee = parse_osim_joint(osim_root, "walker_knee_r")
    ankle = parse_osim_joint(osim_root, "ankle_r")

    for info in [hip, knee, ankle]:
        if info is not None:
            print_osim_joint(info)

    # Relevant URDF joints
    jmap = urdf_joint_map(urdf_root)
    urdf_names = [
        "world_z_to_calcn_c",
        "pelvis_tilt",
        "pelvis_rotation",
        "pelvis_list",
        "hip_c_rotation1",
        "hip_c_rotation2",
        "hip_c_rotation3",
        "hip_c_rotation1_reversed_fixed",
        "walker_knee_c_rotation1",
        "walker_knee_c_rotation2",
        "walker_knee_c_rotation3",
        "walker_knee_c_rotation1_reversed_fixed",
        "walker_knee_c_childfix",
        "ankle_c",
        "ankle_c_reversed_fixed",
    ]

    print("\n=== URDF centered-leg chain ===")
    for name in urdf_names:
        if name in jmap:
            print_urdf_joint(parse_urdf_joint(jmap[name]))
        else:
            print(f"  - {name}: NOT FOUND")

    print("\n=== Heuristic checks ===")

    # 1) Check whether OpenSim knee has coupled translations
    if knee is not None:
        trans_axes = [a for a in knee["spatial_axes"] if a["name"].startswith("translation")]
        nonzero_trans = []
        for a in trans_axes:
            coeffs = a["coefficients"] or []
            if any(abs(c) > 1e-12 for c in coeffs):
                nonzero_trans.append(a["name"])
        if nonzero_trans:
            print(f"[FLAG] OpenSim knee has angle-dependent translations in: {', '.join(nonzero_trans)}")
            print("       If the URDF knee is purely revolute with fixed offsets, tibia and knee-center positions can diverge.")
        else:
            print("[OK] No nonzero knee translations detected in OpenSim.")

    # 2) Compare hip offset between OpenSim and centered URDF
    if hip is not None and "pelvis_offset" in hip["frames"] and "hip_c_rotation1_reversed_fixed" in jmap:
        osim_hip = hip["frames"]["pelvis_offset"]["translation"]
        urdf_hip = parse_urdf_joint(jmap["hip_c_rotation1_reversed_fixed"])["xyz"]
        print(f"\nOpenSim hip pelvis offset : {fmt(osim_hip)}")
        print(f"URDF hip pelvis offset    : {fmt(urdf_hip)}")
        diff = [u - (-o) for u, o in zip(urdf_hip, osim_hip)]  # common reversed-frame expectation
        print(f"URDF - (-OpenSim)         : {fmt(diff)}")
        if len(diff) == 3 and abs(diff[2]) > 1e-6:
            print("[FLAG] Centered URDF hip does not preserve the full OpenSim hip offset. One component appears removed/changed.")
            print("       This can create lateral knee and COM mismatches even before any dynamics are involved.")

    # 3) Knee frame offsets
    if knee is not None and "femur_r_offset" in knee["frames"] and "walker_knee_c_rotation1_reversed_fixed" in jmap:
        osim_knee_parent = knee["frames"]["femur_r_offset"]["translation"]
        urdf_knee_parent = parse_urdf_joint(jmap["walker_knee_c_rotation1_reversed_fixed"])["xyz"]
        print(f"\nOpenSim knee parent offset: {fmt(osim_knee_parent)}")
        print(f"URDF knee parent fixed    : {fmt(urdf_knee_parent)}")
        print("Note: these may differ because the URDF uses reversed frames and centered-leg transforms.")
        if norm([urdf_knee_parent[i] - (-osim_knee_parent[i]) for i in range(3)]) > 0.02:
            print("[FLAG] Knee parent-side transform differs noticeably from a simple reversed-frame copy.")

    # 4) Axis/remapping warning
    if "world_z_to_calcn_c" in jmap:
        root_fix = parse_urdf_joint(jmap["world_z_to_calcn_c"])
        print(f"\nURDF root frame remap rpy : {fmt(root_fix['rpy'])}")
        print("[INFO] Because the URDF remaps frames at the root, compare all positions only after expressing both models in the same world convention.")

    print("\n=== Suggested investigation order ===")
    print("1) Compare a single static pose first, ideally all coordinates = 0.")
    print("2) Compare joint centers, not body origins.")
    print("3) Freeze all but one coordinate: knee flexion, then hip adduction, then hip rotation.")
    print("4) Check whether you need q-dependent knee translations in the URDF or Pinocchio replay.")
    print("5) Temporarily test a non-centered right-leg URDF to isolate the centering effect.")
    print("6) Verify the OpenSim-to-URDF axis remapping with 2-3 landmarks manually.")


