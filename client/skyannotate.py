#!/usr/bin/env python3
"""Annotate a finished SkyCam wide-field image: constellation figures, star names, deep-sky objects
drawn at their true size and orientation, a north arrow and a scale bar.

    ~/ASICAP/.venv/bin/python3 -u client/skyannotate.py --image final_trim.tif \
        --solution stack/solved.json --crop 0,1508,0,1872 --trim 40,90,40,40 --out final_annotated.tif

The solution is phonesolve.py's JSON for the dngstack.py stack (sensor orientation). The finished
image is assumed to be that stack cropped to --crop (y0,y1,x0,x1 in sensor pixels), rotated 90
degrees clockwise to portrait (as the phone shows it), then trimmed by --trim (top,bottom,left,right).
"""
import argparse, csv, json, math, os
import numpy as np, cv2, tifffile

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--solution", required=True)
ap.add_argument("--crop", required=True, help="y0,y1,x0,x1 of the sensor-orientation stack")
ap.add_argument("--trim", default="0,0,0,0", help="top,bottom,left,right trimmed after rotating to portrait")
ap.add_argument("--catalog", default=os.path.join(os.path.dirname(__file__), "..", "catalog", "bsc_v6.csv"))
ap.add_argument("--out", required=True)
a = ap.parse_args()

sol = json.load(open(a.solution))
R = np.array(sol["R_cam_to_sky"]); f = sol["f_px"]; k1 = sol["k1"]; cx, cy = sol["cx"], sol["cy"]
y0, y1, x0, x1 = map(int, a.crop.split(",")); tt, tb, tl, tr = map(int, a.trim.split(","))
img = tifffile.imread(a.image)
if img.dtype != np.uint8:
    img = (img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 1.0) * 255 + 0.5).clip(0, 255).astype(np.uint8)
img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2BGR)
H, W = img.shape[:2]
hc = y1 - y0                                            # crop height before rotation


def vec(ra, de):
    ra, de = math.radians(ra), math.radians(de)
    return np.array([math.cos(de) * math.cos(ra), math.cos(de) * math.sin(ra), math.sin(de)])


def to_img(v):
    """Sky unit vector -> (col,row) in the finished image, or None if behind the camera."""
    c = R.T @ v
    if c[2] <= 0.1:
        return None
    xu, yu = c[0] / c[2], c[1] / c[2]
    xd, yd = xu, yu
    for _ in range(6):                                  # phonesolve: x_u = x_d / (1 + k1 r_d^2)
        r2 = xd * xd + yd * yd
        xd, yd = xu * (1 + k1 * r2), yu * (1 + k1 * r2)
    xs, ys = cx + f * xd - x0, cy + f * yd - y0         # sensor pixel inside the crop
    row, col = xs, (hc - 1) - ys                        # rotate 90 deg clockwise
    return col - tl, row - tt


def inside(p, m=0):
    return p is not None and m <= p[0] < W - m and m <= p[1] < H - m


ft = cv2.freetype.createFreeType2(); ft.loadFontData("/System/Library/Fonts/Supplemental/Arial.ttf", 0)
ftb = cv2.freetype.createFreeType2(); ftb.loadFontData("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0)
S = W / 1428                                            # sizes tuned on a 1428-px-wide image
over = img.copy()
placed = []                                             # label boxes already drawn (x0, y0, x1, y1)


def box(t, p, size, bold=False, centre=False):
    fnt = ftb if bold else ft
    (tw, th), _ = fnt.getTextSize(t, int(size * S), -1)
    x, y = int(p[0] - (tw / 2 if centre else 0)), int(p[1])
    return (x - 3, y - th - 3, x + tw + 3, y + 5)


def free(b):
    return all(b[2] < q[0] or b[0] > q[2] or b[3] < q[1] or b[1] > q[3] for q in placed)


def text(t, p, size, colour, bold=False, centre=False, tries=((0, 0),)):
    """Draw at the first offset in `tries` whose box does not overlap an earlier label."""
    for dx, dy in tries:
        q = (p[0] + dx * S, p[1] + dy * S)
        if free(box(t, q, size, bold, centre)):
            p = q; break
    placed.append(box(t, p, size, bold, centre))
    fnt = ftb if bold else ft
    (tw, th), _ = fnt.getTextSize(t, int(size * S), -1)
    x, y = int(p[0] - (tw / 2 if centre else 0)), int(p[1])
    # dark halo so labels stay readable over stars
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        fnt.putText(img, t, (x + dx, y + dy), int(size * S), (0, 0, 0), -1, cv2.LINE_AA, False)
    fnt.putText(img, t, (x, y), int(size * S), colour, -1, cv2.LINE_AA, False)


# ---- catalogue: Bayer key like "Gam1 And" -> (ra, dec, V)
stars = {}
for r in csv.DictReader(open(a.catalog)):
    n = r["Name"]
    bayer, sup, const = n[3:6].strip(), n[6:7].strip(), n[7:10].strip()
    if bayer and const:
        stars[f"{bayer}{sup} {const}"] = (float(r["RAJ2000"]), float(r["DEJ2000"]), float(r["Vmag"]))
def star(k):
    return stars.get(k) or stars.get(k.replace(" ", "1 ", 1))

figures = {
    "CASSIOPEIA": [["Eps Cas", "Del Cas", "Gam Cas", "Alp Cas", "Bet Cas"]],
    "ANDROMEDA": [["Alp And", "Del And", "Bet And", "Gam1 And"], ["Bet And", "Mu And", "Nu And"]],
    "PERSEUS": [["Gam Per", "Alp Per", "Del Per", "Eps Per", "Zet Per"], ["Alp Per", "Kap Per", "Bet Per", "Rho Per"]],
    "TRIANGULUM": [["Alp Tri", "Bet Tri", "Gam Tri", "Alp Tri"]],
    "ARIES": [["Gam2 Ari", "Bet Ari", "Alp Ari", "41 Ari"]],
    "PEGASUS": [["Alp And", "Bet Peg"], ["Alp And", "Gam Peg"]],
}
proper = {"Alp And": "Alpheratz", "Bet And": "Mirach", "Gam1 And": "Almach", "Alp Cas": "Schedar", "Bet Cas": "Caph",
          "Gam Cas": "Navi", "Del Cas": "Ruchbah", "Eps Cas": "Segin", "Alp Per": "Mirfak", "Bet Per": "Algol",
          "Alp Tri": "Mothallah", "Alp Ari": "Hamal", "Bet Ari": "Sheratan", "Gam2 Ari": "Mesarthim",
          "Bet Peg": "Scheat", "Gam Peg": "Algenib", "Alp Tau": "Aldebaran", "Alp Cet": "Menkar"}

line_col = (230, 170, 90)                               # BGR: soft blue
names_todo = []
for name, chains in figures.items():
    pts_all = []
    for ch in chains:
        ps = [to_img(vec(*star(k)[:2])) if star(k) else None for k in ch]
        for p, q in zip(ps, ps[1:]):
            if p is None or q is None or not (inside(p, -400) and inside(q, -400)):
                continue
            d = np.hypot(q[0] - p[0], q[1] - p[1])
            if d < 30: continue
            u = ((q[0] - p[0]) / d, (q[1] - p[1]) / d); g = 11 * S
            cv2.line(over, (int(p[0] + u[0] * g), int(p[1] + u[1] * g)), (int(q[0] - u[0] * g), int(q[1] - u[1] * g)),
                     line_col, max(1, int(1.6 * S)), cv2.LINE_AA)
        pts_all += [p for p in ps if inside(p)]
    if pts_all:
        c = np.mean(pts_all, axis=0)
        nm_pos = (min(max(c[0], 60 * S), W - 60 * S), min(max(c[1] + 34 * S, 40 * S), H - 20 * S))
        names_todo.append((name, nm_pos))
img[:] = cv2.addWeighted(over, 0.55, img, 0.45, 0)

for k, nm in proper.items():
    s = star(k)
    if not s: continue
    p = to_img(vec(*s[:2]))
    if inside(p, 10):
        text(nm, (p[0] + 10 * S, p[1] - 8 * S), 14, (170, 220, 255))

for name, pos in names_todo:
    text(name, pos, 17, (215, 160, 90), bold=True, centre=True,
         tries=((0, 0), (0, 30), (0, -45), (0, 60), (70, 0), (-70, 0), (0, 90), (0, -80)))

# ---- deep-sky objects at true size: (label, ra, dec, major', minor', PA deg)
dso = [("M 31  Andromeda Galaxy", 10.6847, 41.2690, 190, 60, 35), ("M 33  Triangulum Galaxy", 23.4621, 30.6599, 70, 42, 23),
       ("M 45  Pleiades", 56.75, 24.1167, 110, 110, 0), ("Double Cluster", 35.16, 57.14, 75, 40, 90),
       ("M 34", 40.53, 42.76, 35, 35, 0), ("NGC 752", 29.42, 37.79, 75, 75, 0)]
for lab, ra, de, maj, mnr, pa in dso:
    ring = []
    for t in np.linspace(0, 2 * math.pi, 80):
        # ellipse in the sky's tangent plane: PA measured from north through east
        dn = (maj / 2 * math.cos(t) * math.cos(math.radians(pa)) - mnr / 2 * math.sin(t) * math.sin(math.radians(pa))) / 60
        de_ = (maj / 2 * math.cos(t) * math.sin(math.radians(pa)) + mnr / 2 * math.sin(t) * math.cos(math.radians(pa))) / 60
        q = to_img(vec(ra + de_ / max(math.cos(math.radians(de)), 1e-3), de + dn))
        if q is not None: ring.append(q)
    p = to_img(vec(ra, de))
    if not inside(p, 5) or len(ring) < 10: continue
    pad = np.array(ring); ctr = pad.mean(0); pad = ctr + (pad - ctr) * 1.25 + np.sign(pad - ctr) * 6 * S   # outline just outside the object
    cv2.polylines(img, [pad.astype(np.int32)], True, (120, 235, 140), max(1, int(1.6 * S)), cv2.LINE_AA)
    top = pad[np.argmin(pad[:, 1])]
    text(lab, (top[0], top[1] - 8 * S), 17, (120, 235, 140), bold=True, centre=True)

# ---- north arrow and 10-degree scale bar, bottom right
centre_sky = R @ np.array([0, 0, 1.0])
ra_c = math.degrees(math.atan2(centre_sky[1], centre_sky[0])) % 360; de_c = math.degrees(math.asin(centre_sky[2]))
base = np.array([W - 120 * S, H - 230 * S])
p0, pn = to_img(vec(ra_c, de_c)), to_img(vec(ra_c, de_c + 3))
if p0 and pn:
    v = np.array(pn) - np.array(p0); v = v / np.linalg.norm(v) * 70 * S
    cv2.arrowedLine(img, tuple(base.astype(int)), tuple((base + v).astype(int)), (230, 230, 230), max(1, int(2 * S)), cv2.LINE_AA, tipLength=0.25)
    text("N", base + v * 1.35 + np.array([-6 * S, 6 * S]), 18, (230, 230, 230), bold=True)
pa_, pb_ = to_img(vec(ra_c, de_c - 5)), to_img(vec(ra_c, de_c + 5))
if pa_ and pb_:
    L = np.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1])
    y = int(H - 140 * S); xr = int(W - 40 * S)
    cv2.line(img, (int(xr - L), y), (xr, y), (230, 230, 230), max(1, int(2 * S)), cv2.LINE_AA)
    for xx in (int(xr - L), xr): cv2.line(img, (xx, y - int(6 * S)), (xx, y + int(6 * S)), (230, 230, 230), max(1, int(2 * S)), cv2.LINE_AA)
    text("10°", (xr - L / 2, y - 16 * S), 16, (230, 230, 230), centre=True)

tifffile.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), photometric="rgb")
print("wrote", a.out, img.shape)
