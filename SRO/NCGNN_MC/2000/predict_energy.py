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
        with open(args["train_data"], "r") as f:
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


ngcnn_model = NGCNNEnergyModel(
    checkpoint="best.pth.tar",
    embedding="onehot-embedding.json",
    device="cuda"
)
atoms_initial = read('POSCAR', format='vasp')
energy = cal_enthalpy(atoms_initial, ngcnn_model)
print(energy)