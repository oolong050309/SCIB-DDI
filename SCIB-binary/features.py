"""
分子图特征提取模块
从 SMILES 构建 PyG Data 对象，包含原子（节点）特征与键（边）特征。
"""

from rdkit import Chem
import torch
from torch_geometric.data import Data

# ────────────────────── 原子特征 ──────────────────────

ATOM_TYPES = [
    'C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'Si',
    'B', 'Na', 'K', 'Ca', 'Mg', 'Fe', 'Zn', 'Cu', 'Mn', 'Co',
    'Se', 'Hg', 'Sn', 'As', 'Li', 'Al', 'Ni', 'Ag', 'Au', 'Pt',
    'Pd', 'Ti', 'V', 'Cr', 'Mo', 'W', 'Bi', 'Sb', 'Te', 'Ga',
    'Ge', 'Gd', 'Tc', 'Ru',
]

HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

CHIRAL_TAGS = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]


def _one_hot(value, allowable, default_idx=-1):
    """安全 one-hot 编码，值不在列表中时使用 default_idx 位置。"""
    vec = [0] * len(allowable)
    try:
        idx = allowable.index(value)
    except ValueError:
        idx = default_idx
    vec[idx] = 1
    return vec


def atom_features(atom):
    """提取单个原子的特征向量。"""
    features = []
    features += _one_hot(atom.GetSymbol(), ATOM_TYPES)           # 44
    features += _one_hot(atom.GetDegree(), list(range(11)))      # 11
    features += _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])  # 5
    features += _one_hot(atom.GetChiralTag(), CHIRAL_TAGS)       # 4
    features += _one_hot(atom.GetTotalNumHs(), list(range(5)))   # 5
    features += _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)  # 6
    features += [int(atom.GetIsAromatic())]                      # 1
    features += [int(atom.IsInRing())]                           # 1
    return features  # 总维度: 44+11+5+4+5+6+1+1 = 77


ATOM_FEAT_DIM = 77

# ────────────────────── 键特征 ──────────────────────

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

STEREO_TYPES = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]


def bond_features(bond):
    """提取单个键的特征向量。"""
    features = []
    features += _one_hot(bond.GetBondType(), BOND_TYPES)         # 4
    features += [int(bond.GetIsConjugated())]                    # 1
    features += [int(bond.IsInRing())]                           # 1
    features += _one_hot(bond.GetStereo(), STEREO_TYPES)         # 3
    return features  # 总维度: 4+1+1+3 = 9


BOND_FEAT_DIM = 9


FUNCTIONAL_GROUP_SMARTS = [
    ('carboxyl', '[CX3](=O)[OX1H0-,OX2H1]'),
    ('amide', '[NX3][CX3](=O)[#6]'),
    ('ester', '[#6][CX3](=O)[OX2H0][#6]'),
    ('amine', '[NX3;H2,H1,H0;!$(NC=O)]'),
    ('hydroxyl', '[OX2H]'),
    ('carbonyl', '[CX3]=[OX1]'),
    ('ether', '[OD2]([#6])[#6]'),
    ('sulfonamide', '[SX4](=[OX1])(=[OX1])([NX3])'),
    ('sulfone', '[SX4](=[OX1])(=[OX1])([#6])[#6]'),
    ('phosphate', '[PX4](=[OX1])([OX2])([OX2])'),
    ('halogen', '[F,Cl,Br,I]'),
    ('nitrile', '[CX2]#N'),
    ('nitro', '[NX3](=O)=O'),
    ('aromatic_ring', 'a1aaaaa1'),
    ('hetero_aromatic', '[a;!c]'),
    ('thiol', '[SX2H]'),
]

_FG_PATTERN_CACHE = None


def _compiled_functional_group_patterns():
    global _FG_PATTERN_CACHE
    if _FG_PATTERN_CACHE is None:
        _FG_PATTERN_CACHE = [
            (name, Chem.MolFromSmarts(smarts))
            for name, smarts in FUNCTIONAL_GROUP_SMARTS
        ]
        _FG_PATTERN_CACHE = [
            (name, patt) for name, patt in _FG_PATTERN_CACHE if patt is not None
        ]
    return _FG_PATTERN_CACHE


def functional_group_motif_mask(smiles, num_motifs=6):
    mol = Chem.MolFromSmiles(smiles)
    num_motifs = int(num_motifs)
    if mol is None or num_motifs <= 0:
        return None, None, None

    num_atoms = mol.GetNumAtoms()
    motifs = []
    seen = set()
    for type_idx, (_, patt) in enumerate(_compiled_functional_group_patterns(), start=1):
        for match in mol.GetSubstructMatches(patt):
            atoms = tuple(sorted(set(int(i) for i in match)))
            if not atoms or atoms in seen:
                continue
            seen.add(atoms)
            motifs.append((atoms, type_idx))

    motifs = sorted(motifs, key=lambda x: (-len(x[0]), x[1], x[0]))[:num_motifs]
    motif_mask = torch.zeros((num_atoms, num_motifs), dtype=torch.float32)
    motif_type = torch.zeros((1, num_motifs), dtype=torch.long)
    for j, (atoms, type_idx) in enumerate(motifs):
        motif_mask[list(atoms), j] = 1.0
        motif_type[0, j] = int(type_idx)

    if not motifs and num_atoms > 0:
        motif_mask[:, 0] = 1.0

    motif_count = torch.tensor([max(len(motifs), 1 if num_atoms > 0 else 0)], dtype=torch.long)
    return motif_mask, motif_type, motif_count


# ────────────────────── SMILES → PyG Data ──────────────────────


def smiles_to_graph(smiles, num_motifs=0):
    """
    将 SMILES 字符串转换为 PyG Data 对象。
    返回 None 如果 SMILES 无效。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 节点特征
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    # 边索引与边特征 (双向)
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bf)
        edge_attr.append(bf)

    if len(edge_index) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if num_motifs and num_motifs > 0:
        motif_mask, motif_type, motif_count = functional_group_motif_mask(
            smiles, num_motifs=num_motifs,
        )
        if motif_mask is not None:
            data.motif_mask = motif_mask
            data.motif_type = motif_type
            data.motif_count = motif_count
    return data
