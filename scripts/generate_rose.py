"""
Generate an STL file of a rose with the name "LAURA" embossed on the stem.

Total length: ~200 mm (~8 inches).
Output: output/rose_laura.stl
"""

import math
import os

import numpy as np
from stl import mesh

# ---------------------------------------------------------------------------
# Triangle accumulator
# ---------------------------------------------------------------------------
TRIS: list[tuple[tuple[float, float, float], ...]] = []


def add_tri(v1, v2, v3):
    TRIS.append((v1, v2, v3))


def add_quad(v1, v2, v3, v4):
    add_tri(v1, v2, v3)
    add_tri(v1, v3, v4)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def add_box(x0, y0, z0, x1, y1, z1):
    """Add an axis-aligned box (12 triangles). All faces outward-facing."""
    p000 = (x0, y0, z0)
    p100 = (x1, y0, z0)
    p110 = (x1, y1, z0)
    p010 = (x0, y1, z0)
    p001 = (x0, y0, z1)
    p101 = (x1, y0, z1)
    p111 = (x1, y1, z1)
    p011 = (x0, y1, z1)

    # bottom (-Z)
    add_quad(p000, p010, p110, p100)
    # top (+Z)
    add_quad(p001, p101, p111, p011)
    # -Y
    add_quad(p000, p100, p101, p001)
    # +Y
    add_quad(p010, p011, p111, p110)
    # -X
    add_quad(p000, p001, p011, p010)
    # +X
    add_quad(p100, p110, p111, p101)


def add_tapered_cylinder(z_bottom, z_top, r_bottom, r_top, segments=32,
                         x_offset=0.0, y_offset=0.0, cap_bottom=True,
                         cap_top=True):
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    bot = [(r_bottom * math.cos(a) + x_offset,
            r_bottom * math.sin(a) + y_offset, z_bottom) for a in angles]
    top = [(r_top * math.cos(a) + x_offset,
            r_top * math.sin(a) + y_offset, z_top) for a in angles]
    for i in range(segments):
        j = (i + 1) % segments
        add_quad(bot[i], bot[j], top[j], top[i])
    if cap_bottom:
        c = (x_offset, y_offset, z_bottom)
        for i in range(segments):
            j = (i + 1) % segments
            add_tri(c, bot[j], bot[i])
    if cap_top:
        c = (x_offset, y_offset, z_top)
        for i in range(segments):
            j = (i + 1) % segments
            add_tri(c, top[i], top[j])


def add_sphere(cx, cy, cz, radius, lat_steps=14, lon_steps=20):
    """Add a UV sphere."""
    for i in range(lat_steps):
        theta1 = math.pi * i / lat_steps
        theta2 = math.pi * (i + 1) / lat_steps
        for j in range(lon_steps):
            phi1 = 2 * math.pi * j / lon_steps
            phi2 = 2 * math.pi * (j + 1) / lon_steps

            def pt(theta, phi):
                return (cx + radius * math.sin(theta) * math.cos(phi),
                        cy + radius * math.sin(theta) * math.sin(phi),
                        cz + radius * math.cos(theta))
            v1 = pt(theta1, phi1)
            v2 = pt(theta2, phi1)
            v3 = pt(theta2, phi2)
            v4 = pt(theta1, phi2)
            if i == 0:
                add_tri(v1, v2, v3)
            elif i == lat_steps - 1:
                add_tri(v1, v2, v4)
                # avoid degenerate
            else:
                add_quad(v1, v2, v3, v4)


# ---------------------------------------------------------------------------
# Stem
# ---------------------------------------------------------------------------
STEM_BOTTOM_Z = 0.0
STEM_TOP_Z = 168.0
STEM_R_BOTTOM = 3.2
STEM_R_TOP = 2.4


def build_stem():
    add_tapered_cylinder(STEM_BOTTOM_Z, STEM_TOP_Z, STEM_R_BOTTOM, STEM_R_TOP,
                         segments=32)


# ---------------------------------------------------------------------------
# Text "LAURA" embossed on stem (block stencil font)
# ---------------------------------------------------------------------------
# Each glyph is a list of axis-aligned rectangles in unit square (0..1, 0..1)
FONT = {
    'L': [
        (0.00, 0.00, 0.22, 1.00),
        (0.00, 0.00, 0.85, 0.20),
    ],
    'A': [
        (0.00, 0.00, 0.22, 0.85),
        (0.63, 0.00, 0.85, 0.85),
        (0.00, 0.85, 0.85, 1.00),
        (0.22, 0.45, 0.63, 0.60),
    ],
    'U': [
        (0.00, 0.18, 0.22, 1.00),
        (0.63, 0.18, 0.85, 1.00),
        (0.00, 0.00, 0.85, 0.18),
        (0.05, 0.10, 0.22, 0.22),
        (0.63, 0.10, 0.80, 0.22),
    ],
    'R': [
        (0.00, 0.00, 0.22, 1.00),
        (0.00, 0.85, 0.85, 1.00),
        (0.63, 0.55, 0.85, 1.00),
        (0.00, 0.50, 0.85, 0.65),
        # diagonal leg approximated by stair-step blocks
        (0.22, 0.35, 0.45, 0.50),
        (0.40, 0.20, 0.62, 0.35),
        (0.58, 0.05, 0.85, 0.20),
        (0.62, 0.00, 0.85, 0.10),
    ],
}


def emboss_text_on_stem(text, z_start, letter_h, letter_w, gap, emboss=1.2,
                        face_angle=0.0):
    """
    Place each letter of `text` on the stem surface as a raised slab.
    The text runs along the stem (Z direction); each letter's height = letter_h.
    `face_angle`: angular position around stem axis (radians) where text is centered.

    For a typical 3-4 mm radius stem, flat slabs sit close enough to the
    surface that the result reads clearly when printed.
    """
    stem_r_at = lambda z: STEM_R_BOTTOM + (STEM_R_TOP - STEM_R_BOTTOM) * \
        (z - STEM_BOTTOM_Z) / (STEM_TOP_Z - STEM_BOTTOM_Z)

    cos_a, sin_a = math.cos(face_angle), math.sin(face_angle)
    # Tangent direction (perpendicular to face_angle, in XY plane)
    tx, ty = -sin_a, cos_a

    z_cursor = z_start
    for ch in text:
        glyph = FONT.get(ch.upper())
        if glyph is None:
            z_cursor += letter_h + gap
            continue
        z_bot = z_cursor
        z_top = z_cursor + letter_h
        # Sink letter slightly into stem so it merges cleanly
        r_inner = stem_r_at((z_bot + z_top) / 2) - 0.4
        r_outer = stem_r_at((z_bot + z_top) / 2) + emboss

        for (rx0, ry0, rx1, ry1) in glyph:
            # Local letter coords -> tangential offset / vertical offset
            t0 = (rx0 - 0.5) * letter_w
            t1 = (rx1 - 0.5) * letter_w
            zz0 = z_bot + ry0 * letter_h
            zz1 = z_bot + ry1 * letter_h
            # Build a curved slab: small box but in cylindrical coords
            # We'll approximate with a planar quad-front + curved back.
            # Easiest: create 4 outer corner points (planar at r_outer in tangent plane)
            # and 4 inner corner points (on stem cylinder at r_inner).
            # Outer face is planar (faces outward along face_angle).
            # Build with 4 vertical quads (sides) + 1 outer face + 1 inner face.

            # Outer 4 corners: at radius r_outer, on the tangent plane
            ox = r_outer * cos_a
            oy = r_outer * sin_a
            outer_bl = (ox + tx * t0, oy + ty * t0, zz0)
            outer_br = (ox + tx * t1, oy + ty * t1, zz0)
            outer_tr = (ox + tx * t1, oy + ty * t1, zz1)
            outer_tl = (ox + tx * t0, oy + ty * t0, zz1)

            # Inner 4 corners: lie on stem cylinder, mapped from tangential offsets
            # tangential offset t -> angular offset dphi ~ t / r_inner
            def inner_pt(t, z):
                dphi = t / r_inner
                ang = face_angle + dphi
                return (r_inner * math.cos(ang), r_inner * math.sin(ang), z)

            inner_bl = inner_pt(t0, zz0)
            inner_br = inner_pt(t1, zz0)
            inner_tr = inner_pt(t1, zz1)
            inner_tl = inner_pt(t0, zz1)

            # Outer face (+ outward, toward +face_angle direction)
            add_quad(outer_bl, outer_br, outer_tr, outer_tl)
            # Inner face (faces toward stem center) - reverse winding
            add_quad(inner_bl, inner_tl, inner_tr, inner_br)
            # Bottom (z = zz0)
            add_quad(inner_bl, inner_br, outer_br, outer_bl)
            # Top (z = zz1)
            add_quad(inner_tl, outer_tl, outer_tr, inner_tr)
            # Left side (-t)
            add_quad(inner_bl, outer_bl, outer_tl, inner_tl)
            # Right side (+t)
            add_quad(inner_br, inner_tr, outer_tr, outer_br)

        z_cursor = z_top + gap


# ---------------------------------------------------------------------------
# Leaf
# ---------------------------------------------------------------------------
def add_leaf(z_attach, base_angle, length=28.0, width=14.0, thickness=1.0,
             tilt_up=0.35):
    """
    Build a curved leaf attached to the stem.

    The leaf is a flat tapered shape (almond outline) extruded by `thickness`,
    pointing outward at `base_angle` (radians around stem axis), tilted
    upward by `tilt_up` radians.
    """
    # Build leaf in local frame: x along leaf length (out from stem),
    # y across width, z = thickness.
    n = 18  # samples along length
    half_widths = []
    for i in range(n + 1):
        u = i / n
        # Almond outline: 0 at base, peak around u=0.45, taper to 0 at tip
        w = width * 0.5 * math.sin(math.pi * u) ** 0.7
        half_widths.append(w)

    # Generate 3D points in stem coordinate system
    stem_r_at = lambda z: STEM_R_BOTTOM + (STEM_R_TOP - STEM_R_BOTTOM) * \
        (z - STEM_BOTTOM_Z) / (STEM_TOP_Z - STEM_BOTTOM_Z)
    r_stem = stem_r_at(z_attach)

    cos_b, sin_b = math.cos(base_angle), math.sin(base_angle)
    # Direction outward (radial)
    rx, ry = cos_b, sin_b
    # Tangential
    tx, ty = -sin_b, cos_b

    cos_t = math.cos(tilt_up)
    sin_t = math.sin(tilt_up)

    top_pts = []
    bot_pts = []
    for i in range(n + 1):
        u = i / n
        # Distance from stem along leaf axis (tilted up)
        d = r_stem - 0.5 + u * length  # start slightly inside stem
        hw = half_widths[i]
        # Slight curve: leaf droops/curls a bit at tip
        droop = 0.0
        # Tilt: position along x_radial decreases sin_t component, z increases cos_t
        # Actually easier: leaf direction = (rx*cos_t, ry*cos_t, sin_t)
        cx = rx * d * cos_t
        cy = ry * d * cos_t
        cz = z_attach + d * sin_t - droop
        # Width direction is tangential (perpendicular to leaf axis & vertical-ish)
        wx, wy, wz = tx, ty, 0.0
        # Top and bottom of leaf (offset along leaf-normal)
        # Leaf normal ~ (-rx*sin_t, -ry*sin_t, cos_t)
        nx = -rx * sin_t
        ny = -ry * sin_t
        nz = cos_t
        # Center line points
        # Build 2 ribs: top surface and bottom surface
        # Add a slight cup curl: midline is offset upward a bit
        cup = 1.5 * math.sin(math.pi * u) * (hw / max(width * 0.5, 1e-6))

        for side in (-1, +1):
            pass  # placeholder

        # We'll record the top edge and bottom edge of the leaf at this rib:
        # edges are offset by ±hw along width direction.
        # For each edge, top and bottom surface differ by thickness along normal.
        edge_left_center = (cx - hw * wx, cy - hw * wy, cz - hw * wz)
        edge_right_center = (cx + hw * wx, cy + hw * wy, cz + hw * wz)

        # Top surface points at edges (offset +thickness/2 along normal)
        t_off = thickness / 2 + cup
        b_off = -thickness / 2

        def offset(p, off):
            return (p[0] + off * nx, p[1] + off * ny, p[2] + off * nz)

        tl = offset(edge_left_center, t_off)
        tr = offset(edge_right_center, t_off)
        bl = offset(edge_left_center, b_off)
        br = offset(edge_right_center, b_off)
        top_pts.append((tl, tr))
        bot_pts.append((bl, br))

    # Build top surface (between consecutive ribs, between left and right edges)
    for i in range(n):
        tl0, tr0 = top_pts[i]
        tl1, tr1 = top_pts[i + 1]
        bl0, br0 = bot_pts[i]
        bl1, br1 = bot_pts[i + 1]

        # Top face (winding so normal faces +n)
        add_quad(tl0, tl1, tr1, tr0)
        # Bottom face
        add_quad(bl0, br0, br1, bl1)
        # Left side
        add_quad(tl0, bl0, bl1, tl1)
        # Right side
        add_quad(tr0, tr1, br1, br0)

    # Cap base (where leaf meets stem) and tip
    tl0, tr0 = top_pts[0]
    bl0, br0 = bot_pts[0]
    add_quad(tl0, tr0, br0, bl0)
    tlN, trN = top_pts[-1]
    blN, brN = bot_pts[-1]
    add_quad(tlN, blN, brN, trN)


# ---------------------------------------------------------------------------
# Rose head: layered petals around a central core
# ---------------------------------------------------------------------------
ROSE_BASE_Z = 165.0   # bottom of rose head
ROSE_PEAK_Z = 203.0   # top of rose head (~8 inches total)


def add_petal(angle_center, z_base, z_top, r_inner, r_outer, arc_span,
              curl_back=0.0, thickness=0.8):
    """
    Build a single petal as a curved shell with thickness.

    Parameters
    ----------
    angle_center : center azimuth (rad) of the petal
    z_base, z_top : vertical span (mm)
    r_inner : radius at petal base (close to bud center) - bottom of petal
    r_outer : radius at petal top edge - controls how much it spreads
    arc_span : angular width (rad) of petal at its widest
    curl_back : how much the top edge curls outward (fraction of (r_outer-r_inner))
    thickness : petal thickness (mm)
    """
    n_v = 14   # samples vertical
    n_u = 12   # samples horizontal across petal

    # Build inner and outer surface points
    inner_grid = []
    outer_grid = []
    for j in range(n_v + 1):
        v = j / n_v  # 0 at base, 1 at tip
        # petal radius at this height: grows from r_inner near base, max around middle/top
        r_h = r_inner + (r_outer - r_inner) * (v ** 1.2)
        # arc width at this height: narrow at base, max at upper-middle, narrows at very top
        arc_h = arc_span * (0.35 + 0.65 * math.sin(math.pi * v))
        # vertical position
        z = z_base + (z_top - z_base) * v
        # outward curl: top of petal pushed outward more
        r_h += curl_back * (r_outer - r_inner) * (v ** 2)
        # slight upward curl at tip (not lower)
        z += 1.2 * (v ** 2)

        row_in = []
        row_out = []
        for i in range(n_u + 1):
            u = i / n_u
            theta = angle_center + (u - 0.5) * arc_h
            # Surface center point
            x = r_h * math.cos(theta)
            y = r_h * math.sin(theta)
            zz = z
            # Add a subtle wave to top edge (heart-shaped indent)
            if v > 0.85:
                indent = 0.6 * math.sin(math.pi * 2 * u) * (v - 0.85) / 0.15
                zz -= max(0, indent)
            # Normal direction: roughly radial outward
            nx = math.cos(theta)
            ny = math.sin(theta)
            nz = 0.0
            # Inner/outer surface
            row_in.append((x - nx * thickness * 0.5,
                           y - ny * thickness * 0.5,
                           zz))
            row_out.append((x + nx * thickness * 0.5,
                            y + ny * thickness * 0.5,
                            zz))
        inner_grid.append(row_in)
        outer_grid.append(row_out)

    # Outer surface (faces +radial)
    for j in range(n_v):
        for i in range(n_u):
            a = outer_grid[j][i]
            b = outer_grid[j][i + 1]
            c = outer_grid[j + 1][i + 1]
            d = outer_grid[j + 1][i]
            add_quad(a, b, c, d)

    # Inner surface (faces -radial) - reverse winding
    for j in range(n_v):
        for i in range(n_u):
            a = inner_grid[j][i]
            b = inner_grid[j][i + 1]
            c = inner_grid[j + 1][i + 1]
            d = inner_grid[j + 1][i]
            add_quad(a, d, c, b)

    # Bottom edge (close base): connect inner row 0 to outer row 0
    for i in range(n_u):
        a = outer_grid[0][i]
        b = outer_grid[0][i + 1]
        c = inner_grid[0][i + 1]
        d = inner_grid[0][i]
        add_quad(a, d, c, b)
    # Top edge
    for i in range(n_u):
        a = outer_grid[-1][i]
        b = outer_grid[-1][i + 1]
        c = inner_grid[-1][i + 1]
        d = inner_grid[-1][i]
        add_quad(a, b, c, d)
    # Left edge (i=0)
    for j in range(n_v):
        a = outer_grid[j][0]
        b = outer_grid[j + 1][0]
        c = inner_grid[j + 1][0]
        d = inner_grid[j][0]
        add_quad(a, b, c, d)
    # Right edge (i=n_u)
    for j in range(n_v):
        a = outer_grid[j][-1]
        b = outer_grid[j + 1][-1]
        c = inner_grid[j + 1][-1]
        d = inner_grid[j][-1]
        add_quad(a, d, c, b)


def build_rose_head():
    # Receptacle / sepal cup at base (a slightly bulbous ovoid)
    cup_z0 = ROSE_BASE_Z - 4.0
    cup_z1 = ROSE_BASE_Z + 6.0
    add_tapered_cylinder(cup_z0, ROSE_BASE_Z, STEM_R_TOP, 7.0, segments=24)
    add_tapered_cylinder(ROSE_BASE_Z, cup_z1, 7.0, 5.5, segments=24,
                         cap_bottom=False)

    # Inner core: a small bullet shape at center (the tightly-rolled inner petals)
    core_z0 = ROSE_BASE_Z + 2.0
    core_z1 = ROSE_PEAK_Z - 2.0
    add_tapered_cylinder(core_z0, core_z0 + 6, 1.5, 4.0, segments=20,
                         cap_bottom=True, cap_top=False)
    add_tapered_cylinder(core_z0 + 6, core_z1 - 4, 4.0, 4.5, segments=20,
                         cap_bottom=False, cap_top=False)
    # Rounded top
    add_sphere(0, 0, core_z1 - 4, 4.5, lat_steps=10, lon_steps=20)

    # Layer 1: 5 inner petals tightly wrapping core
    z_b = ROSE_BASE_Z + 4
    z_t = ROSE_PEAK_Z - 1
    for k in range(5):
        ang = 2 * math.pi * k / 5 + 0.1
        add_petal(angle_center=ang, z_base=z_b, z_top=z_t,
                  r_inner=2.5, r_outer=5.5, arc_span=2.2,
                  curl_back=0.05, thickness=0.7)

    # Layer 2: 7 middle petals, larger, more open
    z_b = ROSE_BASE_Z + 2
    z_t = ROSE_PEAK_Z - 5
    for k in range(7):
        ang = 2 * math.pi * k / 7 + math.pi / 7 + 0.05
        add_petal(angle_center=ang, z_base=z_b, z_top=z_t,
                  r_inner=4.5, r_outer=10.0, arc_span=1.9,
                  curl_back=0.25, thickness=0.8)

    # Layer 3: 9 outer petals, fully spread, curling outward
    z_b = ROSE_BASE_Z + 1
    z_t = ROSE_PEAK_Z - 10
    for k in range(9):
        ang = 2 * math.pi * k / 9 + 0.5 * math.pi / 9
        add_petal(angle_center=ang, z_base=z_b, z_top=z_t,
                  r_inner=6.0, r_outer=15.5, arc_span=1.7,
                  curl_back=0.55, thickness=0.9)

    # Layer 4: 11 outermost petals, fullest spread
    z_b = ROSE_BASE_Z + 0.5
    z_t = ROSE_PEAK_Z - 16
    for k in range(11):
        ang = 2 * math.pi * k / 11 + 0.3 * math.pi / 11
        add_petal(angle_center=ang, z_base=z_b, z_top=z_t,
                  r_inner=7.0, r_outer=18.5, arc_span=1.55,
                  curl_back=0.85, thickness=1.0)


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------
def main():
    build_stem()

    # Two leaves on the stem at different heights and opposite sides
    add_leaf(z_attach=55.0, base_angle=math.radians(40),
             length=30.0, width=14.0, thickness=1.0, tilt_up=0.4)
    add_leaf(z_attach=145.0, base_angle=math.radians(220),
             length=24.0, width=11.0, thickness=1.0, tilt_up=0.45)

    # Embossed name on the front of the stem (visible from +X direction)
    # Letter height 9mm * 5 letters + 4 gaps of 2mm = 53mm, centered on stem.
    text = "LAURA"
    letter_h = 9.0
    letter_w = 6.5
    gap = 2.0
    total_h = len(text) * letter_h + (len(text) - 1) * gap
    z_start = (STEM_BOTTOM_Z + STEM_TOP_Z) / 2 - total_h / 2 - 10
    emboss_text_on_stem(text, z_start=z_start, letter_h=letter_h,
                        letter_w=letter_w, gap=gap, emboss=1.4,
                        face_angle=0.0)

    build_rose_head()

    # Convert triangles to a numpy-stl mesh
    n = len(TRIS)
    data = np.zeros(n, dtype=mesh.Mesh.dtype)
    for i, tri in enumerate(TRIS):
        data['vectors'][i] = np.array(tri)
    rose = mesh.Mesh(data, remove_empty_areas=False)

    out_path = os.path.join(os.path.dirname(__file__), '..', 'output',
                            'rose_laura.stl')
    out_path = os.path.abspath(out_path)
    rose.save(out_path)

    # Report stats
    pts = data['vectors'].reshape(-1, 3)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    print(f"Wrote {out_path}")
    print(f"  Triangles: {n}")
    print(f"  Bounding box (mm):")
    print(f"    X: {mins[0]:8.2f} .. {maxs[0]:8.2f}  (width  {maxs[0]-mins[0]:.2f})")
    print(f"    Y: {mins[1]:8.2f} .. {maxs[1]:8.2f}  (depth  {maxs[1]-mins[1]:.2f})")
    print(f"    Z: {mins[2]:8.2f} .. {maxs[2]:8.2f}  (height {maxs[2]-mins[2]:.2f})")
    print(f"  Total length: {(maxs[2]-mins[2])/25.4:.2f} inches")
    print(f"  File size:    {os.path.getsize(out_path)/1024:.1f} KB")


if __name__ == "__main__":
    main()
