# ===== 基础 =====
import os
import json
import tempfile
import numpy as np
import time
import logging
import random

# ===== ASE / pymatgen =====
from pymatgen.core import Structure
from scipy.spatial import cKDTree
import numpy as np
import pandas as pd
from ase.io import read, write
from ase import Atoms

# ===== torch / NGCNN =====
import torch
from data import SSDataset, collate_batch
from model import SSNGNN

# ===== 你生成 json 时用到的函数（必须原封不动复用）=====
from collections import Counter
from generate_json import (
    split_sublattices,
    wc_sro_metal_1nn_2nn_fixed_order,
    build_sample,
    METALS_ORDER,
    CARBON_SYMBOL,
    PROBE_R,
    SHELL_GROUP_TOL,
)


class Normalizer(object):
    """Normalize a Tensor and restore it later. """

    def __init__(self, tensor):
        """tensor is taken as a sample to calculate the mean and std"""
        self.mean = torch.mean(tensor,0,True).to(tensor.device)
        self.std = torch.std(tensor,0,True).to(tensor.device)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict, device):
        self.mean = state_dict['mean'].to(device)
        self.std = state_dict['std'].to(device)

class NGCNNEnergyModel:
    def __init__(self, checkpoint, embedding, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 加载训练好的模型
        ckpt = torch.load(checkpoint, map_location=self.device)
        args = ckpt["args"]

        # 构造一个 dummy dataset 只为拿特征维度
        local_train_data = os.path.join(os.path.dirname(checkpoint), "TiZrHfNbTa_train.json")
        train_data = local_train_data if os.path.isfile(local_train_data) else args["train_data"]
        with open(train_data, "r", encoding="utf-8") as f:
            data = json.load(f)
        first_key = next(iter(data.keys()))

        # 写一个临时 json，只含一个样本
        tmp = {"0": data[first_key]}
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "one.json")
            with open(p, "w") as f:
                json.dump(tmp, f)
            one_dataset = SSDataset(p, embedding)

        comp_fea_len = one_dataset[0][1].shape[-1]
        edge_fea_len = one_dataset[0][2].shape[-1]
        bond_fea_len = one_dataset[0][5].shape[-1]

        self.model = SSNGNN(
            comp_fea_len=comp_fea_len,
            elem_fea_len=args["elem_fea_len"],
            edge_fea_len=edge_fea_len,
            n_comp_mp_layers=args["n_comp_mp_layers"],
            mp_heads=args["mp_heads"],
            mp_gate=args["mp_gate"],
            mp_msg=args["mp_msg"],
            pooling_heads=args["pooling_heads"],
            pooling_gate=args["pooling_gate"],
            pooling_msg=args["pooling_msg"],
            atom_fea_len=args["atom_fea_len"],
            fc_hidden_dims=args["fc_hidden_dims"],
            bond_fea_len=bond_fea_len,
            atom_hidden_fea_len=args["atom_hidden_fea_len"],
            n_struct_conv_layers=args["n_struct_conv_layers"],
            h_fea_len=args["h_fea_len"],
            n_h=args["n_h"],
            classification=False  # 这里假设是回归任务
        )

        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # 加载 normalizer
        self.normalizer = Normalizer(torch.zeros(1))
        self.normalizer.load_state_dict(ckpt["normalizer"], self.device)


        self.embedding = embedding

    def predict(self, atoms):
        """
        输入: ase.Atoms
        输出: 预测的能量 (float, eV)
        """
        with tempfile.TemporaryDirectory() as tmp:
            poscar = os.path.join(tmp, "POSCAR")
            write(poscar, atoms, format="vasp")
            structure = Structure.from_file(poscar)

        carbon_idx, metal_idx = split_sublattices(structure, carbon_symbol=CARBON_SYMBOL)

        # 计算金属的短程有序 (SRO) 常数
        c_metal, alpha1, alpha2, shell1_range, shell2_range, Z1avg_A, Z2avg_A = wc_sro_metal_1nn_2nn_fixed_order(
            structure, metal_idx, METALS_ORDER, probe_r=PROBE_R, shell_tol=SHELL_GROUP_TOL
        )

        # 构建样本（包含结构信息和目标值）
        sample = build_sample(
            structure, carbon_idx, metal_idx,
            METALS_ORDER, c_metal, alpha1, alpha2,
            target=0.0  # 预测任务没有目标值，目标值设为0
        )

        # 将样本数据转换为模型输入
        with tempfile.TemporaryDirectory() as tmp2:
            json_path = os.path.join(tmp2, "one.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"0": sample}, f, ensure_ascii=False)

            # self.embedding 必须是 embedding.json 的路径字符串
            dataset = SSDataset(json_path, self.embedding)
            batch = collate_batch([dataset[0]])

        comp_weights, comp_fea, edge_fea, self_fea_idx, comp_nbr_fea_idx, comp_node_idx, \
            struct_nbr_fea, struct_nbr_fea_idx, struct_node_idx, _ = batch

        # 转换到正确的设备
        comp_weights = comp_weights.to(self.device)
        comp_fea = comp_fea.to(self.device)
        edge_fea = edge_fea.to(self.device)
        self_fea_idx = self_fea_idx.to(self.device)
        comp_nbr_fea_idx = comp_nbr_fea_idx.to(self.device)
        comp_node_idx = comp_node_idx.to(self.device)
        struct_nbr_fea = struct_nbr_fea.to(self.device)
        struct_nbr_fea_idx = struct_nbr_fea_idx.to(self.device)
        struct_node_idx = [i.to(self.device) for i in struct_node_idx]

        # 使用模型预测能量
        with torch.no_grad():
            out, _ = self.model(
                comp_weights, comp_fea, edge_fea,
                self_fea_idx, comp_nbr_fea_idx, comp_node_idx,
                struct_nbr_fea, struct_nbr_fea_idx, struct_node_idx
            )

        # 将预测的能量从标准化中恢复
        energy = self.normalizer.denorm(out).item()
        return energy


def precompute_tree(atoms, boxsize):
    positions = atoms.get_positions()
    cell = atoms.get_cell().lengths()
    normalized_positions = np.mod(positions, cell)
    atoms.set_positions(normalized_positions)
    return cKDTree(normalized_positions, boxsize=boxsize)


def get_neighbor_in_shell(tree, coords, cutoff):
    outer = set(tree.query_ball_point(coords, r=cutoff + 0.1))
    inner = set(tree.query_ball_point(coords, r=cutoff - 0.1))
    return list(outer - inner)


# 获取金属原子之间的最近邻距离
def get_metal_neighbors(atoms):
    metal_indices = [i for i, atom in enumerate(atoms) if atom.symbol != 'C']
    metal_positions = atoms.get_positions()[metal_indices]

    tree = cKDTree(metal_positions)
    distances, _ = tree.query(metal_positions, k=2)  # k=2 说明每个原子和自己之外的最近邻之间的距离

    nearest_distances = distances[:, 1]
    return nearest_distances


def get_cutoff_from_poscar(poscar_filename):
    atoms = read(poscar_filename)
    nearest_distances = get_metal_neighbors(atoms)

    return np.min(nearest_distances)


def cal_enthalpy(atoms, ngcnn_model, cutoff=None):
    if cutoff is None:
        cutoff = get_cutoff_from_poscar('POSCAR')  # 根据你输入的文件名获取 cutoff

    energy = ngcnn_model.predict(atoms)
    return energy


def get_sro(a: str, b: str, atoms, tree, cutoff=None):
    # 如果没有传入 cutoff，则自动从 POSCAR 文件中获取
    if cutoff is None:
        cutoff = get_cutoff_from_poscar('POSCAR')  # 根据你输入的文件名获取 cutoff
    metal_indices = [i for i, atom in enumerate(atoms) if atom.symbol != 'C']
    a_indices = [i for i in metal_indices if atoms[i].symbol == a]
    if not a_indices:
        return 0.0
    cj = len([i for i in metal_indices if atoms[i].symbol == b]) / len(metal_indices)
    b_count = 0
    for i in a_indices:
        neighbors = get_neighbor_in_shell(tree, atoms[i].position, cutoff)
        b_count += sum(1 for n in neighbors if atoms[n].symbol == b)
    pij = b_count / (len(a_indices) * 12)
    alpha_ij = 1 - pij / cj if cj > 0 else 0
    return alpha_ij


def cal_sro_degree(atoms, tree, cutoff=3.18):
    species = list(set(atom.symbol for atom in atoms if atom.symbol != 'C'))
    sro_sum = 0
    for i in species:
        for j in species:
            sro_sum += abs(get_sro(i, j, atoms, tree, cutoff))
    return sro_sum


def swap(atoms: Atoms):
    metal_indices = [atom.index for atom in atoms if atom.symbol != 'C']
    max_attempts = 100
    for _ in range(max_attempts):
        i, j = random.sample(metal_indices, 2)
        if atoms[i].symbol != atoms[j].symbol:
            new_atoms = atoms.copy()
            pos_i, pos_j = new_atoms[i].position.copy(), new_atoms[j].position.copy()
            new_atoms[i].position = pos_j
            new_atoms[j].position = pos_i
            return new_atoms, (i, j)
    raise RuntimeError("No valid metal pair to swap.")



def mmc_accept_swap(old_atoms, new_atoms, enthalpy_old, enthalpy_new, temp, kb=8.617e-5):
    delta_H = enthalpy_new - enthalpy_old
    if delta_H <= 0:
        # 新结构更稳定，直接接受
        return True, new_atoms, 1.0
    else:
        prob = np.exp(-delta_H / (kb * temp))
        if np.random.rand() < prob:
            return True, new_atoms, prob
        else:
            return False, old_atoms, prob


def mmc_run(atoms, steps, start_temperature, end_temperature, ngcnn_model):
    # 初始化日志系统
    logging.basicConfig(
        filename="mmc_log.txt",
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    logging.info("Starting MMC simulation")

    total_timer = time.time()
    step_timer = time.time()

    temp_list = np.linspace(start_temperature, end_temperature, steps)
    species = sorted(set(atom.symbol for atom in atoms if atom.symbol != 'C'))
    sro_matrix = np.zeros((steps, len(species) ** 2))

    atoms_loop = atoms.copy()

    #  记录初始结构焓
    initial_enthalpy = cal_enthalpy(atoms_loop, ngcnn_model)
    logging.info(f"Initial structure enthalpy: {initial_enthalpy:.4f} eV")

    logging.info("step\ttemp\tenthalpy\taccept_prob\taccepted")

    for step, temp in enumerate(temp_list, start=1):
        # 原子交换：确保 swap() 返回 new_atoms, (i, j)
        atoms_new, (i, j) = swap(atoms_loop)

        # 焓计算
        H_old = cal_enthalpy(atoms_loop, ngcnn_model)
        H_new = cal_enthalpy(atoms_new, ngcnn_model)

        # Metropolis 接受判据
        accepted, atoms_loop, prob = mmc_accept_swap(atoms_loop, atoms_new, H_old, H_new, temp)

        # SRO 计算
        tree = precompute_tree(atoms_loop, boxsize=atoms_loop.get_cell().lengths())
        n = 0
        for sp_i in species:
            for sp_j in species:
                sro_matrix[step - 1][n] = get_sro(sp_i, sp_j, atoms_loop, tree)
                n += 1

        enthalpy = cal_enthalpy(atoms_loop, ngcnn_model)

        # 时间记录
        delta_time = time.time() - step_timer
        step_timer = time.time()

        # 交换信息记录
        try:
            selected_species = atoms_loop[i].symbol
            site_i = atoms_loop[i].position.round(3).tolist()
            site_j = atoms_loop[j].position.round(3).tolist()
        except:
            selected_species = "?"
            site_i = site_j = [0.0, 0.0, 0.0]

        logging.info(
            f"Step {step:>4} | Temp: {temp:.2f} K | Wall interval: {delta_time:.2e} s | "
            f"Accepted: {str(accepted):<5} | Enthalpy: {enthalpy:.4f} eV | "
            f"Prob: {prob:.4e} | Atom: {selected_species:<2} | Site A: {site_i} | Site B: {site_j}"
        )

        if step % 100 == 0:
            write(f"sro_structure/CONTCAR_{step}", atoms_loop, format="vasp")

    # 写最终结果
    write("CONTCAR_out.vasp", atoms_loop, format="vasp")

    sro_df = pd.DataFrame(sro_matrix, columns=[f"{i}{j}" for i in species for j in species])
    sro_df.to_excel("sro.xlsx", index=False)

    total_time = time.time() - total_timer
    logging.info(f"MMC completed in {total_time:.2f} seconds.")


ngcnn_model = NGCNNEnergyModel(
    checkpoint="best.pth.tar",
    embedding="onehot-embedding.json",
    device="cuda"
)
atoms_initial = read('POSCAR', format='vasp')
mmc_run(atoms_initial, 10000, 3600, 3600, ngcnn_model)
