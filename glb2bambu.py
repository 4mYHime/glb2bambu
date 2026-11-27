#!/usr/bin/env python3
"""
glb2bambu.py — 把 Tripo 等 AI 生成的带贴图 glb，转换成 Bambu Studio 可直接多色打印的文件。

做的事情：
  1. 读取 glb 的网格和 baseColor 贴图（只依赖 numpy + Pillow）
  2. 每个三角面在贴图上多点取色，按调色板（自动聚类或手动指定）分成 N 种颜色
  3. 平滑分区：邻域多数投票 + 去掉面积过小的色块（打印不出来的碎点）
  4. 焊接 UV 接缝处的重复顶点，转成 Z 轴向上，按目标高度缩放（毫米）
  5. 输出：
     - <名称>_Ncolor.obj + .mtl   每种颜色一个材质，Bambu 导入后“简化颜色”直接就是 N 色
     - <名称>_Ncolor.3mf          三角面已按耗材 1..N 涂色（paint_color），打开即为涂好色的模型
     - <名称>_Ncolor_preview.png  正/侧/背面预览图

用法示例：
  python3 glb2bambu.py model.glb                       # 自动聚 4 色，高 80 mm
  python3 glb2bambu.py model.glb -k 5 --height 60
  python3 glb2bambu.py model.glb --palette "#202020,#f0e8d8,#e07888"   # 指定颜色（耗材 1,2,3 的顺序）
"""
import argparse
import io
import json
import os
import struct
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------- glb 读取

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_glb(path):
    data = open(path, "rb").read()
    magic, _ver, _len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        sys.exit("不是 glb 文件")
    off, js, binc = 12, None, None
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        elif ctype == 0x004E4942:
            binc = chunk
        off += 8 + clen
    return js, binc


def accessor(js, binc, idx):
    a = js["accessors"][idx]
    bv = js["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    nc = _NC[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * nc
    cnt = a["count"]
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(binc, dt, cnt * nc, start).reshape(cnt, nc)
    else:
        raw = np.frombuffer(binc, np.uint8, stride * (cnt - 1) + dt.itemsize * nc, start)
        arr = np.lib.stride_tricks.as_strided(raw, (cnt, dt.itemsize * nc), (stride, 1)).copy()
        arr = arr.view(dt).reshape(cnt, nc)
    arr = arr.astype(np.float64) if dt != np.uint32 else arr.astype(np.int64)
    if a.get("normalized") and dt.kind in "iu":
        arr = arr / np.iinfo(dt).max
    return arr


def image_from(js, binc, tex_idx):
    src = js["textures"][tex_idx]["source"]
    im = js["images"][src]
    bv = js["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return Image.open(io.BytesIO(binc[o: o + bv["byteLength"]])).convert("RGB")


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    T = np.eye(4)
    if "translation" in n:
        T[:3, 3] = n["translation"]
    R = np.eye(4)
    if "rotation" in n:
        x, y, z, w = n["rotation"]
        R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    S = np.eye(4)
    if "scale" in n:
        S[0, 0], S[1, 1], S[2, 2] = n["scale"]
    return T @ R @ S


def collect_mesh(js, binc):
    """返回 (positions Nx3, faces Fx3, face_uv Fx3x2, face_tex 每面贴图编号, textures 列表)"""
    P, F, UV, TID = [], [], [], []
    textures, tex_key = [], {}
    nverts = 0

    def visit(ni, M):
        nonlocal nverts
        n = js["nodes"][ni]
        M = M @ node_matrix(n)
        if "mesh" in n:
            for prim in js["meshes"][n["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                pos = accessor(js, binc, prim["attributes"]["POSITION"])
                pos = (np.c_[pos, np.ones(len(pos))] @ M.T)[:, :3]
                idx = (accessor(js, binc, prim["indices"]).reshape(-1, 3) if "indices" in prim
                       else np.arange(len(pos)).reshape(-1, 3))
                uv = (accessor(js, binc, prim["attributes"]["TEXCOORD_0"])
                      if "TEXCOORD_0" in prim["attributes"] else np.zeros((len(pos), 2)))
                mat = js["materials"][prim["material"]] if "material" in prim else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                if "baseColorTexture" in pbr:
                    t = pbr["baseColorTexture"]["index"]
                    if t not in tex_key:
                        tex_key[t] = len(textures)
                        textures.append(np.asarray(image_from(js, binc, t)))
                    tid = tex_key[t]
                else:  # 无贴图：使用材质纯色
                    c = np.array(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1])[:3])
                    textures.append((np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8).reshape(1, 1, 3))
                    tid = len(textures) - 1
                P.append(pos)
                F.append(idx + nverts)
                UV.append(uv[idx])
                TID.append(np.full(len(idx), tid, np.int32))
                nverts += len(pos)
        for c in n.get("children", []):
            visit(c, M)

    scene = js["scenes"][js.get("scene", 0)]
    for ni in scene["nodes"]:
        visit(ni, np.eye(4))
    return np.vstack(P), np.vstack(F), np.vstack(UV), np.concatenate(TID), textures


# ---------------------------------------------------------------- 颜色

def srgb_to_lab(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def sample_faces(uv, tid, textures):
    """每个面取 4 个点（重心 + 3 个内点）的颜色，返回 F x 4 x 3"""
    w = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    pts = np.einsum("sk,fkd->fsd", w, uv)  # F x 4 x 2
    out = np.zeros(pts.shape[:2] + (3,), np.uint8)
    for t, img in enumerate(textures):
        m = tid == t
        if not m.any():
            continue
        H, W = img.shape[:2]
        p = pts[m]
        x = np.floor((p[..., 0] % 1.0) * W).astype(np.int64).clip(0, W - 1)
        y = np.floor((p[..., 1] % 1.0) * H).astype(np.int64).clip(0, H - 1)
        out[m] = img[y, x]
    return out


def kmeans(X, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):  # k-means++
        d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C, atol=1e-3):
            break
        C = newC
    return C


def lab_to_srgb(lab):
    lab = np.atleast_2d(lab)
    fy = (lab[:, 0] + 16) / 116
    fx, fz = fy + lab[:, 1] / 500, fy - lab[:, 2] / 200
    f = np.stack([fx, fy, fz], 1)
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * np.array([0.95047, 1.0, 1.08883])
    Mi = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    c = np.clip(xyz @ Mi.T, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.round(c * 255).astype(int)


def hex2rgb(h):
    h = h.strip().lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


# ---------------------------------------------------------------- 网格拓扑

def weld(P, F, decimals=6):
    key = np.round(P, decimals)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    F2 = inv.reshape(-1)[F]
    good = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return uniq, F2, good


def face_pairs(F):
    """共享边的相邻面对 (a, b)"""
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), 1)
    fid = np.repeat(np.arange(len(F)), 3)
    key = e[:, 0] * (F.max() + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k, f = key[o], fid[o]
    same = k[1:] == k[:-1]
    return np.stack([f[:-1][same], f[1:][same]], 1)


def majority_smooth(lab, pairs, K, iters):
    for _ in range(iters):
        cnt = np.zeros((len(lab), K), np.int32)
        cnt[np.arange(len(lab)), lab] += 2  # 自身权重略高，避免抖动
        np.add.at(cnt, (pairs[:, 0], lab[pairs[:, 1]]), 1)
        np.add.at(cnt, (pairs[:, 1], lab[pairs[:, 0]]), 1)
        lab = cnt.argmax(1)
    return lab


def components(lab, pairs):
    n = len(lab)
    comp = np.arange(n)
    p = pairs[lab[pairs[:, 0]] == lab[pairs[:, 1]]]
    while True:
        m = np.minimum(comp[p[:, 0]], comp[p[:, 1]])
        new = comp.copy()
        np.minimum.at(new, p[:, 0], m)
        np.minimum.at(new, p[:, 1], m)
        new = new[new]
        while True:
            nn = new[new]
            if np.array_equal(nn, new):
                break
            new = nn
        if np.array_equal(new, comp):
            return comp
        comp = new


def remove_islands(lab, pairs, area, min_area, K, rounds=4):
    for _ in range(rounds):
        comp = components(lab, pairs)
        carea = np.bincount(comp, weights=area, minlength=len(lab))
        small = carea[comp] < min_area
        if not small.any():
            break
        # 小色块：投票给边界外最多的颜色（按边界面数）
        cross = pairs[comp[pairs[:, 0]] != comp[pairs[:, 1]]]
        votes = np.zeros((len(lab), K))
        a, b = cross[:, 0], cross[:, 1]
        np.add.at(votes, (comp[a], lab[b]), 1)
        np.add.at(votes, (comp[b], lab[a]), 1)
        target = votes.argmax(1)
        has = votes.sum(1) > 0
        change = small & has[comp]
        if not change.any():
            break
        lab = np.where(change, target[comp], lab)
    return lab


# ---------------------------------------------------------------- 输出

def tri_paint_code(state):
    """PrusaSlicer/Bambu 三角面涂色编码（整面单色，未细分）"""
    if state < 3:
        return "%X" % (state << 2)
    return "%X" % (state - 3) + "C"


def write_obj(path, V, F, lab, palette, names):
    base = os.path.splitext(os.path.basename(path))[0]
    with open(os.path.splitext(path)[0] + ".mtl", "w") as m:
        for i, c in enumerate(palette):
            r, g, b = (np.array(c) / 255.0)
            m.write(f"newmtl {names[i]}\nKd {r:.4f} {g:.4f} {b:.4f}\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1\n\n")
    with open(path, "w") as f:
        f.write(f"mtllib {base}.mtl\n")
        f.write("".join("v %.4f %.4f %.4f\n" % tuple(v) for v in V))
        for i in range(len(palette)):
            sel = F[lab == i] + 1
            if len(sel):
                f.write(f"usemtl {names[i]}\n")
                f.write("".join("f %d %d %d\n" % tuple(t) for t in sel))


def write_3mf(path, V, F, lab, palette):
    verts = "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(v) for v in V)
    codes = [tri_paint_code(i + 1) for i in range(len(palette))]
    tris = "".join('<triangle v1="%d" v2="%d" v3="%d" paint_color="%s"/>' % (a, b, c, codes[l])
                   for (a, b, c), l in zip(F.tolist(), lab.tolist()))
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
             '<metadata name="Title">glb2bambu</metadata>\n'
             '<resources><object id="1" type="model"><mesh><vertices>' + verts +
             '</vertices><triangles>' + tris + '</triangles></mesh></object></resources>\n'
             '<build><item objectid="1"/></build>\n</model>\n')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def render_preview(path, V, F, lab, palette, size=420):
    views = [("a", np.array([0, 1, 0])), ("b", np.array([-1, 0, 0])),
             ("c", np.array([0, -1, 0])), ("d", np.array([1, 0, 0]))]
    pal = np.array(palette, float)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    canvas = Image.new("RGB", (size * len(views), size), (60, 62, 72))
    lo, hi = V.min(0), V.max(0)
    scale = 0.9 * size / max(hi - lo)
    for vi, (_name, d) in enumerate(views):
        right = np.cross(np.array([0, 0, 1.0]), -d)
        up = np.array([0, 0, 1.0])
        vis = (n @ -d) > 0
        depth = (tri[vis].mean(1) @ d)
        order = np.argsort(-depth)
        t = tri[vis][order]
        x = (t @ right - (lo + hi) @ right / 2) * scale + size / 2 + vi * size
        y = size / 2 - (t @ up - (lo[2] + hi[2]) / 2) * scale
        light = np.clip(0.35 + 0.65 * (n[vis][order] @ (-d * 0.8 + up * 0.6) / 1.0), 0.3, 1.0)
        cols = (pal[lab[vis][order]] * light[:, None]).clip(0, 255).astype(int)
        dr = ImageDraw.Draw(canvas)
        for i in range(len(t)):
            dr.polygon([(x[i, 0], y[i, 0]), (x[i, 1], y[i, 1]), (x[i, 2], y[i, 2])], fill=tuple(cols[i]))
    canvas.save(path)


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(description="glb → Bambu Studio 多色打印文件")
    ap.add_argument("glb")
    ap.add_argument("-k", "--colors", type=int, default=4, help="自动聚类的颜色数（默认 4）")
    ap.add_argument("--palette", help='手动指定颜色，如 "#202020,#f0e8d8,#e07888"，顺序即耗材 1,2,3…')
    ap.add_argument("--height", type=float, default=80, help="模型高度（毫米，默认 80）")
    ap.add_argument("--smooth", type=int, default=3, help="平滑迭代次数（默认 3）")
    ap.add_argument("--min-area", type=float, default=1.5, help="小于此面积(mm²)的色块并入周围颜色（默认 1.5）")
    ap.add_argument("--lweight", type=float, default=0.5, help="明度权重（默认 0.5，越小越忽略明暗）")
    ap.add_argument("-o", "--out", help="输出文件名前缀（默认与 glb 同目录同名）")
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()

    js, binc = load_glb(a.glb)
    P, F, UV, TID, textures = collect_mesh(js, binc)
    print(f"读取：{len(P)} 顶点，{len(F)} 三角面，{len(textures)} 张贴图")

    # glTF 为 Y 轴向上 → 打印坐标 Z 轴向上；底面落在 z=0，并居中
    P = np.c_[P[:, 0], -P[:, 2], P[:, 1]]
    V, Fw, good = weld(P, F)
    F, UV, TID, Fw = F[good], UV[good], TID[good], Fw[good]
    s = a.height / (V[:, 2].max() - V[:, 2].min())
    V = (V - [(V[:, 0].max() + V[:, 0].min()) / 2, (V[:, 1].max() + V[:, 1].min()) / 2, V[:, 2].min()]) * s
    print(f"焊接后：{len(V)} 顶点，{len(Fw)} 三角面；尺寸 {np.ptp(V, 0).round(1)} mm")

    samples = sample_faces(UV, TID, textures)                  # F x 4 x 3
    lw = np.array([a.lweight, 1.0, 1.0])  # 降低明度权重：阴影/高光主要改变明度，不应改变颜色归属
    lab_s = srgb_to_lab(samples.reshape(-1, 3)).reshape(len(Fw), 4, 3) * lw
    tri = V[Fw]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

    if a.palette:
        palette = [hex2rgb(h) for h in a.palette.split(",")]
        C = srgb_to_lab(palette) * lw
    else:
        rng = np.random.default_rng(0)
        pick = rng.choice(len(Fw), size=min(150000, len(Fw)), replace=False, p=area / area.sum())
        C = kmeans(lab_s[pick].reshape(-1, 3), a.colors)
        C = C[np.argsort(C[:, 0])]  # 由暗到亮排序
        palette = lab_to_srgb(C / lw).tolist()
    K = len(palette)

    d = ((lab_s[:, :, None, :] - C[None, None]) ** 2).sum(-1)    # F x 4 x K
    votes = np.zeros((len(Fw), K))
    np.add.at(votes, (np.repeat(np.arange(len(Fw)), 4), d.argmin(-1).ravel()), 1)
    votes -= d.mean(1) * 1e-6                                    # 平票时取平均距离最近者
    lab = votes.argmax(1)

    pairs = face_pairs(Fw)
    lab = majority_smooth(lab, pairs, K, a.smooth)
    lab = remove_islands(lab, pairs, area, a.min_area, K)

    names = [f"color{i + 1}_{r:02x}{g:02x}{b:02x}" for i, (r, g, b) in enumerate(palette)]
    print("\n调色板（= Bambu 中的耗材顺序）：")
    for i, (r, g, b) in enumerate(palette):
        pct = area[lab == i].sum() / area.sum() * 100
        print(f"  耗材 {i + 1}: #{r:02x}{g:02x}{b:02x}  占表面积 {pct:5.1f}%")

    prefix = a.out or os.path.splitext(a.glb)[0]
    prefix = f"{prefix}_{K}color"
    write_obj(prefix + ".obj", V, Fw, lab, palette, names)
    write_3mf(prefix + ".3mf", V, Fw, lab, palette)
    if not a.no_preview:
        render_preview(prefix + "_preview.png", V, Fw, lab, palette)
    print(f"\n已输出：\n  {prefix}.3mf\n  {prefix}.obj (+ .mtl)" + ("" if a.no_preview else f"\n  {prefix}_preview.png"))


if __name__ == "__main__":
    main()
