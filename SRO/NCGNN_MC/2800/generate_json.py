import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from pymatgen.core import Structure

# ========= 配置 =========
POSCAR_ROOT = Path("../../POSCAR/TiZrHfNbTa")
OUT_DATASET = Path("TiZrHfNbTa.json")
OUT_EMBED = Path("onehot-embedding.json")
ENERGY_XLSX = Path("energy.xlsx")  # 你的能量表

CARBON_SYMBOL = "C"
METALS_ORDER = ["Ti", "Zr", "Hf", "Nb", "Ta"]

# 邻居搜索
PROBE_R = 20.0          # 搜索到足够远，保证能找到2NN
SHELL_GROUP_TOL = 0.08  # 把距离聚类成壳层的容差(Å)，0.05~0.12 通常都行
NDIGITS = 6
# =======================


def find_poscars(root: Path):
    files = []
    for d in sorted(root.glob("POSCAR_set*"), key=lambda p: int(re.search(r"\d+", p.name).group())):
        if not d.is_dir():
            continue
        fs = list(d.glob("*.vasp"))
        fs = [f for f in fs if re.fullmatch(r"\d+\.vasp", f.name)]
        fs.sort(key=lambda f: int(f.stem))  # 0..69
        files.extend(fs)
    return files


def fmt_frac_coords(frac, ndigits=6):
    x, y, z = [float(v) % 1.0 for v in frac]  # wrap 到 [0,1)
    x, y, z = round(x, ndigits), round(y, ndigits), round(z, ndigits)
    return f"[{x},{y},{z}]"


def one_hot(elements_sorted):
    mapping = {}
    for i, el in enumerate(elements_sorted):
        v = [0] * len(elements_sorted)
        v[i] = 1
        mapping[el] = v
    return mapping


def split_sublattices(structure: Structure, carbon_symbol: str = "C"):
    carbon_idx = []
    metal_idx = []
    for i, site in enumerate(structure.sites):
        if site.specie.symbol == carbon_symbol:
            carbon_idx.append(i)
        else:
            metal_idx.append(i)
    return carbon_idx, metal_idx


def load_targets_from_energy_xlsx(xlsx_path: Path, n_expected: int):
    """
    读取 energy.xlsx，按行顺序对应 set1:0-69, set2:0-69, ... set15:0-69
    规则：取第一个 sheet 中“第一列数值列”作为 target。
    """
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    # 找一个最可能的能量列：优先 'target'/'energy'，否则取第一个数值列
    candidates = [c for c in df.columns if str(c).lower() in ("target", "energy", "e", "y")]
    if candidates:
        col = candidates[0]
        y = df[col].to_numpy()
    else:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError("energy.xlsx 里找不到数值列（target/energy 或任意数值列）")
        col = num_cols[0]
        y = df[col].to_numpy()

    y = np.asarray(y, dtype=float).reshape(-1)
    if len(y) < n_expected:
        raise ValueError(f"energy.xlsx 行数不够：{len(y)} < 期望 {n_expected}")
    if len(y) > n_expected:
        # 多出来的行忽略
        y = y[:n_expected]
    return y.tolist(), col


def group_shells(distances: np.ndarray, tol: float):
    """
    把距离按 tol 聚成壳层：返回每个壳层的 (min, max, center)
    """
    ds = np.sort(distances)
    shells = []
    start = 0
    for i in range(1, len(ds)):
        if ds[i] - ds[start] > tol:
            seg = ds[start:i]
            shells.append((float(seg.min()), float(seg.max()), float(seg.mean())))
            start = i
    seg = ds[start:]
    shells.append((float(seg.min()), float(seg.max()), float(seg.mean())))
    return shells


def infer_metal_shell_ranges(structure: Structure, metal_idx, probe_r=20.0, tol=0.08):
    """
    在金属子晶格上，自动找 1NN 和 2NN 的距离范围：
    返回 shell1_range=(min1,max1), shell2_range=(min2,max2)
    """
    metal_set = set(metal_idx)
    dlist = []
    for i in metal_idx:
        nbrs = structure.get_neighbors(structure[i], r=probe_r)
        for nb in nbrs:
            j = int(nb.index)
            if j in metal_set:
                d = float(nb.nn_distance)
                if d > 1e-6:
                    dlist.append(d)
    if len(dlist) < 10:
        raise RuntimeError("金属-金属距离样本太少，检查结构/PROBE_R")

    shells = group_shells(np.array(dlist, dtype=float), tol=tol)
    # 取前两个壳层
    if len(shells) < 2:
        raise RuntimeError("只识别到一个壳层，可能 PROBE_R 太小或 tol 太大")
    (min1, max1, _), (min2, max2, _) = shells[0], shells[1]
    return (min1, max1), (min2, max2)


def wc_sro_metal_1nn_2nn_fixed_order(structure: Structure, metal_idx, metals_order,
                                     probe_r=20.0, shell_tol=0.08):
    """
    只在金属子晶格上算 W-C SRO，输出 1NN+2NN 两个值：
      alpha_k[A,B] = 1 - P_k(A->B) / c_B   (k=1,2)

    返回:
      c_metal
      alpha1[a][b], alpha2[a][b]
      shell1_range, shell2_range
      Z1avg_A, Z2avg_A
    """
    metal_set = set(metal_idx)

    # 金属子晶格组分（只在 metal_idx 内归一）
    counts = Counter(structure[i].specie.symbol for i in metal_idx)
    total_metal = len(metal_idx)
    if total_metal == 0:
        raise RuntimeError("No metal sites found.")
    c_metal = {m: (counts.get(m, 0) / total_metal) for m in metals_order}

    # 自动识别金属子晶格的 1NN/2NN 距离范围
    shell1_range, shell2_range = infer_metal_shell_ranges(
        structure, metal_idx, probe_r=probe_r, tol=shell_tol
    )
    (min1, max1) = shell1_range
    (min2, max2) = shell2_range

    # 统计 N_AB 和 Z_A（分别对1NN/2NN）
    N1 = {a: {b: 0 for b in metals_order} for a in metals_order}
    N2 = {a: {b: 0 for b in metals_order} for a in metals_order}
    N_A = {a: counts.get(a, 0) for a in metals_order}
    Z1_sum = {a: 0 for a in metals_order}
    Z2_sum = {a: 0 for a in metals_order}

    for i in metal_idx:
        a = structure[i].specie.symbol
        if a not in N1:
            continue

        nbrs = structure.get_neighbors(structure[i], r=max2 + shell_tol + 0.5)
        metal_nbrs = [(nb, float(nb.nn_distance)) for nb in nbrs if int(nb.index) in metal_set]

        # 分壳层计数
        z1 = z2 = 0
        for nb, d in metal_nbrs:
            b = nb.specie.symbol
            if b not in N1[a]:
                continue
            if (min1 - shell_tol) <= d <= (max1 + shell_tol):
                N1[a][b] += 1
                z1 += 1
            elif (min2 - shell_tol) <= d <= (max2 + shell_tol):
                N2[a][b] += 1
                z2 += 1

        Z1_sum[a] += z1
        Z2_sum[a] += z2

    Z1avg_A = {a: (Z1_sum[a] / N_A[a] if N_A[a] > 0 else 0.0) for a in metals_order}
    Z2avg_A = {a: (Z2_sum[a] / N_A[a] if N_A[a] > 0 else 0.0) for a in metals_order}

    # 计算 alpha1/alpha2
    alpha1 = {a: {b: 0.0 for b in metals_order} for a in metals_order}
    alpha2 = {a: {b: 0.0 for b in metals_order} for a in metals_order}

    for a in metals_order:
        for b in metals_order:
            if c_metal[b] == 0:
                alpha1[a][b] = 0.0
                alpha2[a][b] = 0.0
                continue

            if N_A[a] > 0 and Z1avg_A[a] > 0:
                P1 = N1[a][b] / (N_A[a] * Z1avg_A[a])
                alpha1[a][b] = 1.0 - (P1 / c_metal[b])

            if N_A[a] > 0 and Z2avg_A[a] > 0:
                P2 = N2[a][b] / (N_A[a] * Z2avg_A[a])
                alpha2[a][b] = 1.0 - (P2 / c_metal[b])

    return c_metal, alpha1, alpha2, shell1_range, shell2_range, Z1avg_A, Z2avg_A


def build_sample(structure: Structure, carbon_idx, metal_idx,
                 metals_order, c_metal, alpha1, alpha2,
                 target=0.0, ndigits=6):
    a, b, c = map(float, structure.lattice.abc)
    alpha_ang, beta_ang, gamma_ang = map(float, structure.lattice.angles)

    comp = {}

    # 碳子晶格：只有碳，fraction=1，edge=0
    for i in carbon_idx:
        key = fmt_frac_coords(structure[i].frac_coords, ndigits=ndigits)
        comp[key] = {
            CARBON_SYMBOL: {
                "fraction": 1.0,
                "edge": [[0.0, 0.0]]  # ← 和金属 edge 维度一致（1NN, 2NN）
            }
        }

    # 金属子晶格：固定 metals_order，fraction=c_metal
    # edge：每条边特征向量=[alpha1, alpha2]
    for i in metal_idx:
        key = fmt_frac_coords(structure[i].frac_coords, ndigits=ndigits)
        comp_site = {}
        for a_el in metals_order:
            comp_site[a_el] = {
                "fraction": float(c_metal.get(a_el, 0.0)),
                "edge": [[float(alpha1[a_el][b_el]), float(alpha2[a_el][b_el])] for b_el in metals_order]
            }
        comp[key] = comp_site

    return {
        "a": a, "b": b, "c": c,
        "alpha": alpha_ang, "beta": beta_ang, "gamma": gamma_ang,
        "comp": comp,
        "target": float(target)
    }


def main():
    files = find_poscars(POSCAR_ROOT)
    if not files:
        raise FileNotFoundError(f"No POSCAR files found under {POSCAR_ROOT.resolve()}")

    # 读取 target（严格按你说的文件顺序）
    targets, used_col = load_targets_from_energy_xlsx(ENERGY_XLSX, n_expected=len(files))
    print(f"Loaded targets from {ENERGY_XLSX} using column: {used_col}  (n={len(targets)})")

    # embedding：包含 C + metals_order
    elements_for_embed = [CARBON_SYMBOL] + METALS_ORDER
    OUT_EMBED.write_text(json.dumps(one_hot(elements_for_embed), indent=2, ensure_ascii=False), encoding="utf-8")

    dataset = {}
    for idx, f in enumerate(files):
        s = Structure.from_file(str(f))
        carbon_idx, metal_idx = split_sublattices(s, carbon_symbol=CARBON_SYMBOL)

        c_metal, a1, a2, sh1, sh2, Z1, Z2 = wc_sro_metal_1nn_2nn_fixed_order(
            s, metal_idx, METALS_ORDER, probe_r=PROBE_R, shell_tol=SHELL_GROUP_TOL
        )

        sample = build_sample(
            s, carbon_idx, metal_idx,
            METALS_ORDER, c_metal, a1, a2,
            target=targets[idx], ndigits=NDIGITS
        )
        dataset[str(idx)] = sample

        if idx % 10 == 0:
            print(f"[{idx}/{len(files)}] {f}", flush=True)
            print("  metal fractions:", {k: round(v, 4) for k, v in c_metal.items()},
                  "sum=", round(sum(c_metal.values()), 6))
            print("  shell1(min,max):", tuple(round(x, 4) for x in sh1),
                  "shell2(min,max):", tuple(round(x, 4) for x in sh2))
            print("  Z1avg:", {k: round(v, 2) for k, v in Z1.items()},
                  "Z2avg:", {k: round(v, 2) for k, v in Z2.items()})
            a0 = METALS_ORDER[0]
            print(f"  alpha[{a0},*] (1NN,2NN) order={METALS_ORDER}:",
                  [[round(a1[a0][b], 4), round(a2[a0][b], 4)] for b in METALS_ORDER])

    # 写文件（1050 个样本很大；indent=2 会慢但可读）
    OUT_DATASET.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Wrote embedding: {OUT_EMBED.resolve()}")
    print(f"✅ Wrote dataset:   {OUT_DATASET.resolve()} (samples={len(dataset)})")


if __name__ == "__main__":
    main()
