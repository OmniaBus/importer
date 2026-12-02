"""Cut a bounding box out of a large .osm.pbf file (complete ways, relations kept if any member is inside)."""

from __future__ import annotations

from collections.abc import Callable

import osmium

Progress = Callable[[str], None]


def extract_bbox(src: str, dst: str, bbox: tuple[float, float, float, float],
                 progress: Progress | None = None) -> dict[str, int]:
    """Write all objects touching `bbox` (min_lon, min_lat, max_lon, max_lat) from `src` to `dst`.

    Ways crossing the border are kept complete (with all their nodes), so roads do not end
    abruptly at the edge. Relations are kept when at least one member is included; their
    other members are not pulled in.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    say = progress or (lambda _msg: None)

    say("pass 1/3: nodes inside the box")
    inside: set[int] = set()
    for n in osmium.FileProcessor(src, osmium.osm.NODE):
        loc = n.location
        if loc.valid() and min_lon <= loc.lon <= max_lon and min_lat <= loc.lat <= max_lat:
            inside.add(n.id)

    say("pass 2/3: ways and relations")
    ways: set[int] = set()
    way_nodes: set[int] = set()
    for w in osmium.FileProcessor(src, osmium.osm.WAY):
        refs = [n.ref for n in w.nodes]
        if any(r in inside for r in refs):
            ways.add(w.id)
            way_nodes.update(refs)
    relations: set[int] = set()
    for r in osmium.FileProcessor(src, osmium.osm.RELATION):
        for m in r.members:
            if (m.type == "n" and m.ref in inside) or (m.type == "w" and m.ref in ways):
                relations.add(r.id)
                break

    say("pass 3/3: writing")
    nodes = inside | way_nodes
    counts = {"nodes": 0, "ways": 0, "relations": 0}
    with osmium.SimpleWriter(dst, overwrite=True) as writer:
        for obj in osmium.FileProcessor(src):
            if obj.is_node() and obj.id in nodes:
                writer.add_node(obj)
                counts["nodes"] += 1
            elif obj.is_way() and obj.id in ways:
                writer.add_way(obj)
                counts["ways"] += 1
            elif obj.is_relation() and obj.id in relations:
                writer.add_relation(obj)
                counts["relations"] += 1
    return counts
