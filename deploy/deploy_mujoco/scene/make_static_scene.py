#!/usr/bin/env python3
# Génère scene/rico_scene_static.xml : copie de rico_scene.xml où tous les joints
# des props (freejoint, slide, tissu) et les flex (cloth) sont supprimés -> props
# soudés au monde, nq retombe à celui du robot seul. Le G1 est dans un include à part.
import xml.etree.ElementTree as ET
import sys

src, dst = sys.argv[1], sys.argv[2]
tree = ET.parse(src)
root = tree.getroot()

removed = {"freejoint": 0, "joint": 0, "flex": 0}
# flex est un élément top-level (sibling de worldbody)
for flex in list(root.findall("flex")):
    root.remove(flex)
    removed["flex"] += 1
# joints dans tous les bodies (worldbody inclus)
for parent in root.iter():
    for j in list(parent.findall("freejoint")):
        parent.remove(j)
        removed["freejoint"] += 1
    for j in list(parent.findall("joint")):
        parent.remove(j)
        removed["joint"] += 1

ET.indent(tree, space="  ")
tree.write(dst, encoding="unicode", xml_declaration=False)
print("supprimé:", removed, "->", dst)
