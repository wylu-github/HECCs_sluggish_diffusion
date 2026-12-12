import os
import numpy as np
import pandas as pd
from dscribe.descriptors import SOAP,LMBTR,ACSF
from ase.io import read, write
from ase import Atoms
from ase.geometry import get_distances
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
import joblib
import time


def precompute_tree(atoms, boxsize):
    positions = atoms.get_positions()
    cell = atoms.get_cell().lengths()
    normalized_positions = np.mod(positions, cell)
    atoms.set_positions(normalized_positions)
    return cKDTree(normalized_positions, boxsize=boxsize)


def get_neighbor_in_shell(tree, coords, cutoff):
    neighbors_in_outer_shell = set(tree.query_ball_point(coords, r=cutoff + 0.1))
    neighbors_in_inner_shell = set(tree.query_ball_point(coords, r=cutoff - 0.1))
    return list(neighbors_in_outer_shell - neighbors_in_inner_shell)


def get_migration_atom(atoms, vac2_site, tree=None, tolerance=0.01):
    species = ['Ti', 'Zr', 'Hf', 'Nb', 'Ta']
    if tree is None:
        tree = cKDTree(atoms.get_positions())
    dist, idx = tree.query(vac2_site)

    if dist < tolerance:
        element = atoms[idx].symbol
        return [1 if element == el else 0 for el in species]
    else:
        return [0] * len(species)


def get_neighbor_features(atoms, tree, site, radii):
    species = ['Ti', 'Zr', 'Hf', 'Nb', 'Ta']
    features = np.zeros(len(species) * len(radii), dtype=int)
    site = np.mod(site, atoms.get_cell().lengths())
    for i, cutoff in enumerate(radii):
        neighbors = get_neighbor_in_shell(tree, site, cutoff)
        neighbor_species = np.array([atoms[i].symbol for i in neighbors])
        counts = np.array([(neighbor_species == el).sum() for el in species])
        features[i * len(species):(i + 1) * len(species)] = counts
    return features.tolist()


def periodic_midpoint(atoms, site1, site2):
    cell = atoms.get_cell().lengths()
    displacement = np.array(site2, dtype=float) - np.array(site1, dtype=float)
    displacement -= np.round(displacement / cell) * cell
    return np.mod(np.array(site1, dtype=float) + 0.5 * displacement, cell)


def get_neighbor_vac(atoms, tree, vac1_site):
    radii = [3.18, 4.5, 5.51]
    return get_neighbor_features(atoms, tree, vac1_site, radii)


def get_neighbor_transition(atoms, tree, vac1_site, vac2_site):
    transition_site = periodic_midpoint(atoms, vac1_site, vac2_site)
    radii = [2.76, 3.56, 4.21]
    return get_neighbor_features(atoms, tree, transition_site, radii)


def get_neighbor_carbon(atoms, tree, carbon_site):
    radii = [2.25, 3.897, 5.03]
    return get_neighbor_features(atoms, tree, carbon_site, radii)

