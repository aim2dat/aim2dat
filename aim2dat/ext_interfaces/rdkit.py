"""Wrapper functions for the rdkit interface."""

# Third party library imports
from rdkit import Chem
from rdkit.Geometry.rdGeometry import Point3D


def _create_mol_from_structure(structure):
    rdkit_mol = Chem.RWMol()
    conformer = Chem.Conformer(len(structure))
    for el, pos in structure.iter_sites(get_cart_pos=True):
        atom = rdkit_mol.AddAtom(Chem.Atom(el))
        p3d = Point3D(*pos)
        conformer.SetAtomPosition(atom, p3d)
    if "bond_orders" in structure.extras:
        for (idx1, idx2), order in structure.extras["bond_orders"].items():
            if order == 1:
                bond_type = Chem.BondType.SINGLE
            elif order == 2:
                bond_type = Chem.BondType.DOUBLE
            elif order == 3:
                bond_type = Chem.BondType.TRIPLE
            else:
                bond_type = Chem.BondType.AROMATIC
            rdkit_mol.AddBond(idx1, idx2, bond_type)
    rdkit_mol.AddConformer(conformer, assignId=True)
    return rdkit_mol


def _extract_structure_from_mol(mol):
    try:
        conformer = mol.GetConformer()
    except ValueError:
        raise ValueError("rdkit molecule does not have a conformer.")

    return {
        "elements": [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        "positions": conformer.GetPositions(),
        "pbc": False,
    }
