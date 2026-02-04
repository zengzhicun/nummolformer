import argparse
import os
import torch
from typing import Any
from wall_e import BaseMetric, registry

from dataset.calc_mol_attribute import extract_features_with_fdef
from dock import  get_scores
from wall_e import now

group_dict = [
    "SingleAtomDonor",
    "SingleAtomAcceptor",
    "AcidicGroup",
    "BasicGroup",
    "PosN",
    "Imidazole",
    "Guanidine",
    "ZnBinder1",
    "ZnBinder2",
    "ZnBinder3",
    "ZnBinder4",
    "ZnBinder5",
    "ZnBinder6",
    "Arom4",
    "Arom5",
    "Arom6",
    "Arom7",
    "Arom8",
    "ThreeWayAttach",
    "ChainTwoWayAttach",
    "Nitro2",
    "RH6_6",
    "RH5_5",
    "RH4_4",
    "RH3_3",
    "tButyl",
    "iPropyl",
]



class CountsMetric(BaseMetric):
    def compute_metrics(self, results: list) -> dict:
        valid_mols = registry.get("valid_mols")
        counts_label = registry.get("counts_label")
        mse_here = []
        for mol_sample, count in zip(valid_mols, counts_label):
            groups = extract_features_with_fdef(mol_sample)
            if groups is None:
                continue
            count_sample = []
            for fg in group_dict:
                if fg in groups.keys():
                    count_sample.append(groups[fg]["count"])
                else:
                    count_sample.append(0)

            _mse = (count - torch.tensor(count_sample)) ** 2 / len(group_dict)
            mse_here.append(_mse.sum())

        return {
            "counts_mse": sum(mse_here) / len(mse_here)
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass



class ValidityMetric(BaseMetric):
    def compute_metrics(self, results: list) -> dict:
        valid_num = 0
        valid_mols = []
        valid_smiles = []
        counts_label = []
        all_samples_num = 0

        for index, batch_result in enumerate(results):
            smiles_list = batch_result["smiles"]
            counts_list = batch_result["counts"]

            for i, (smiles, counts) in enumerate(zip(smiles_list, counts_list)):
                all_samples_num += 1
                from rdkit import Chem
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    valid_num += 1
                    valid_mols.append(mol)
                    valid_smiles.append(smiles)
                    counts_label.append(counts)

        registry.register("valid_mols", valid_mols)
        registry.register("valid_smiles", valid_smiles)
        registry.register("counts_label", counts_label)
        return {
            "validity": valid_num / all_samples_num,
        }


    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        self.results.append({
            "smiles": data_samples["smiles"],
            "counts": data_batch["counts"],
        })


class UniquenessMetric(BaseMetric):
    """
    depends on ValidityMetric, so Validity should be run firstly.
    """

    def compute_metrics(self, results: list) -> dict:
        """
        Compute the uniqueness metric.
        """
        valid_smiles = registry.get("valid_smiles")
        unique_smiles = set()
        for smiles in valid_smiles:
            unique_smiles.add(smiles)

        return {
            "uniqueness": len(unique_smiles) / len(valid_smiles),
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass

import pickle
# 加载训练集 SMILES
with open('./train_smiles.pkl', 'rb') as f:
    train_smiles_list = pickle.load(f)
train_smiles_set = set(train_smiles_list)

class NoveltyMetric(BaseMetric):
    """
    Novelty metric to check if the generated molecules are novel.
    """

    def __init__(self):
        super().__init__()
        self.results = []

    def process(self, data_batch: Any, data_samples: Any) -> None:
        self.results.append(data_samples["smiles"])

    def compute_metrics(self, results) -> dict:
        """
        Compute the novelty metric: fraction of generated molecules
        not present in the training set.
        """
        generated_smiles = set()
        for batch_smiles in self.results:
            if isinstance(batch_smiles, list):
                generated_smiles.update(batch_smiles)
            else:
                generated_smiles.add(batch_smiles)

        novel_smiles = [s for s in generated_smiles if s not in train_smiles_set]

        return {
            "novelty": len(novel_smiles) / max(len(generated_smiles), 1)
        }


class ObeyLipinskiMetric(BaseMetric):
    """
    Obey Lipinski's rule of five metric to check if the generated mol obeys Lipinski's rule of five.
    """

    def compute_metrics(self, results: list) -> dict:
        """
        Compute the Lipinski's rule of five metric.
        """
        from rdkit import Chem
        import numpy as np
        from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski

        mols = registry.get("valid_mols")
        lipinskis = []
        for mol in mols:
            try:
                Chem.SanitizeMol(mol)
                rule_1 = Descriptors.ExactMolWt(mol) < 500
                rule_2 = Lipinski.NumHDonors(mol) <= 5
                rule_3 = Lipinski.NumHAcceptors(mol) <= 10
                rule_4 = (logp := Crippen.MolLogP(mol) >= -2) & (logp <= 5)
                rule_5 = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol) <= 10
            except Exception:
                continue
            else:
                if all([rule_1, rule_2, rule_3, rule_4, rule_5]):
                    lipinskis.append(True)
                else:
                    lipinskis.append(False)

        return {
            "lipinski": sum(lipinskis) / len(mols),
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass


class QEDMetric(BaseMetric):
    """
    QED metric to check the drug-likeness of the generated mol.
    """

    def compute_metrics(self, results: list) -> dict:
        """
        Compute the QED (Quantitative Estimate of Drug-likeness) metric.
        """
        from rdkit import Chem
        from rdkit.Chem import QED

        mols = registry.get("valid_mols")
        qed_scores = []

        for mol in mols:
            try:
                Chem.SanitizeMol(mol)
                qed_score = QED.qed(mol)
                qed_scores.append(qed_score)
            except Exception:
                continue

        if len(qed_scores) == 0:
            return {"qed": 0.0}

        return {
            "qed": sum(qed_scores) / len(qed_scores),
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass


class SAMetric(BaseMetric):
    """
    SA metric to check the synthetic accessibility of the generated mol.
    """

    def compute_metrics(self, results: list) -> dict:
        """
        Compute the SA (Synthetic Accessibility) metric.
        """
        from rdkit import Chem
        try:
            from rdkit.Contrib.SA_Score import sascorer
        except ImportError:
            # Fallback for different RDKit installations
            try:
                import sascorer
            except ImportError:
                print("Warning: SA Score module not found. Returning 0.0")
                return {"sa_score": 0.0}

        mols = registry.get("valid_mols")
        sa_scores = []

        for mol in mols:
            try:
                Chem.SanitizeMol(mol)
                sa_score = sascorer.calculateScore(mol)
                normalized_sa = (10 - sa_score) / 9 
                sa_scores.append(normalized_sa)
            except Exception:
                continue

        if len(sa_scores) == 0:
            return {"sa_score": 0.0}

        return {
            "sa_score": sum(sa_scores) / len(sa_scores),
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass


class CanRightMetric(BaseMetric):

    def compute_metrics(self, results: list) -> dict:
        valid_mols = registry.get("valid_mols")
        counts_label = registry.get("counts_label")

        if not valid_mols or not counts_label:
            return {"all_right": 0.0}

        correct_count = 0
        total_count = 0

        for mol_sample, count in zip(valid_mols, counts_label):
            groups = extract_features_with_fdef(mol_sample)
            if groups is None:
                continue

            count_sample = []
            for fg in group_dict:
                if fg in groups.keys():
                    count_sample.append(groups[fg]["count"])
                else:
                    count_sample.append(0)

            mae = sum(abs(c1 - c2) for c1, c2 in zip(count.tolist(), count_sample))

            if mae <= 3:
                correct_count += 1
            total_count += 1

        if total_count == 0:
            return {"all_right": 0.0}

        return {
            "all_right": correct_count / total_count,
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass


class AllRightMetric(BaseMetric):

    def compute_metrics(self, results: list) -> dict:
        valid_mols = registry.get("valid_mols")
        counts_label = registry.get("counts_label")

        if not valid_mols or not counts_label:
            return {"can_right": 0.0}

        perfect_match_count = 0
        total_count = 0

        for mol_sample, count in zip(valid_mols, counts_label):
            groups = extract_features_with_fdef(mol_sample)
            if groups is None:
                continue

            count_sample = []
            for fg in group_dict:
                if fg in groups.keys():
                    count_sample.append(groups[fg]["count"])
                else:
                    count_sample.append(0)

            if count.tolist() == count_sample:
                perfect_match_count += 1
            total_count += 1

        if total_count == 0:
            return {"can_right": 0.0}

        return {
            "can_right": perfect_match_count / total_count,
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pass


class RMSDMetric(BaseMetric):
    def compute_metrics(self, results: list) -> dict:
        rmsd_list = []
        for result in results:
            coord_label_list = result["coordinates_label"]
            coord_pred_list = result["coordinates_pred"]
            for coord_label, coord_pred in zip(coord_label_list, coord_pred_list):
                for i, coord_label_i in enumerate(coord_label):
                    tmp_rmsd = []
                    if len(coord_label_i) != len(coord_pred):
                        continue
                    if len(coord_pred) % 3 != 0:
                        continue
                    coord_label_i = coord_label_i.reshape(-1, 3)
                    coord_pred = coord_pred.reshape(-1, 3)
                    rmsd = ((coord_label_i - coord_pred) ** 2).sum(axis=1).mean() ** 0.5
                    tmp_rmsd.append(rmsd)
                try:
                    rmsd_list.append(min(tmp_rmsd))
                except Exception:
                    continue
        if len(rmsd_list) == 0:
            return {
                "rmsd": float("inf"),
            }
        return {
            "rmsd": sum(rmsd_list) / len(rmsd_list),
        }

    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        self.results.append({
            "coordinates_label": data_batch["coordinates"],
            "coordinates_pred": data_samples["coordinates"],
        })

class DockScoreMetric(BaseMetric):
    """
    Dock score metric to check the docking score of the generated mol.
    """
    def compute_metrics(self, results: list) -> dict:
        """
        Compute the docking score metric.
        """
        score_list = []
        smiles_list = []
        pocket_pdb_path_list = []
        pocket_name_list = []
        for result in results:
            pocket_pdb_path = result["pocket_pdb"]
            pocket_pdb_path_list.extend(pocket_pdb_path)
            smiles = result["smiles"]
            smiles_list.extend(smiles)
            pocket_name = result["pocket_name"]
            pocket_name_list.extend(pocket_name)

        assert len(smiles_list) == len(pocket_pdb_path_list) == len(pocket_name_list), \
            f"smiles_list: {len(smiles_list)}, pocket_pdb_path_list: {len(pocket_pdb_path_list)}, pocket_name_list: {len(pocket_name_list)}"
        for i in range(len(smiles_list)):
            repeter_file = os.path.join('dataset/pocket_ligand/pdbqt', pocket_pdb_path_list[i] + 'qt')
            score = get_scores([smiles_list[i]], repeter_file, pocket_name_list[i], 1)
            score_list.append(score)

        with open(f'dock_result_{now()}.pkl', 'wb') as f:
            import pickle
            data = {
                "smiles": smiles_list,
                "pocket_name": pocket_name_list,
                "score": score_list,
                "pocket_pdb": pocket_pdb_path_list,
            }
            pickle.dump(data, f)

        dock_list = [score[0][1] for score in score_list]
        qed_list = [score[0][2] for score in score_list]
        sa_list = [score[0][3] for score in score_list]

        return {
            "dock_score": sum(dock_list) / len(score_list),
            "qed_score": sum(qed_list) / len(score_list),
            "sa_score": sum(sa_list) / len(score_list),
        }


    def process(self, data_batch: Any, data_samples: argparse.Namespace) -> None:
        pocket_name = []
        for pocket_pdb_path in data_batch["pocket_pdb_path"]:
            name = pocket_pdb_path.split('/')[0]
            pocket_name.append(name)
        self.results.append({
            "smiles": data_samples["smiles"],
            "pocket_pdb": data_batch["pocket_pdb_path"],
            "pocket_name": pocket_name,
        })
