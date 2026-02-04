import os
import re
import subprocess
import multiprocessing
import glob
import tempfile
import shutil
import uuid

from rdkit import Chem
from rdkit.Chem import MolFromSmiles, AllChem
from tdc import Oracle
from wall_e import now

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import math

def sigmoid_normalization(x, threshold=0.5, k=10):
    return 1 / (1 + math.exp(-k * (x - threshold)))

def rdkit_qed_score(smiles):
    from rdkit.Chem import QED
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return QED.qed(mol)


def rdkit_sa_score(smiles):
    from rdkit.Contrib.SA_Score import sascorer

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return sascorer.calculateScore(mol)


def get_scores(smiles, receptor_file, receptor_dir, n_process=4):
    os.makedirs(receptor_dir, exist_ok=True)

    try:
        chunk_size = len(smiles) // n_process + (1 if len(smiles) % n_process else 0)
        smiles_chunks = [smiles[i:i + chunk_size] for i in range(0, len(smiles), chunk_size)]

        task_args = [(chunk, receptor_file, receptor_dir) for chunk in smiles_chunks]

        with multiprocessing.Pool(processes=n_process) as pool:
            results = pool.starmap(process_smiles_chunk, task_args)

        return [score for chunk_result in results for score in chunk_result]
    except Exception as e:
        print(e)
    finally:
        # shutil.rmtree(temp_dir, ignore_errors=True)
        None


def process_smiles_chunk(smiles_chunk, receptor_pdbqt_path, temp_dir):
    """处理单个SMILES分块的分数计算"""
    process_id = str(uuid.uuid4())[:8]
    scores = []

    for i, smi in enumerate(smiles_chunk):
        try:
            mol = MolFromSmiles(smi)
            if mol is None:
                raise ValueError("Invalid SMILES")

            unique_id = f"{process_id}_{i}"
            ligand_sdf_file = os.path.join(temp_dir, f"ligand_{unique_id}.sdf")
            docking_output = os.path.join(temp_dir, f"docking_{unique_id}.pdbqt")
            generate_3d_structure(smi, ligand_sdf_file)
            docking_score = perform_docking(
                receptor_pdbqt_path,
                ligand_sdf_file,
                docking_output,
                temp_dir
            )
            qed_score = rdkit_qed_score(smi)
            sa_score = (10 - rdkit_sa_score(smi)) / 9
            main_score = (
                reverse_sigmoid_transformation(docking_score) * 0.4 +
                sigmoid_normalization(qed_score, threshold=0.2, k=10) * 0.3 +
                sigmoid_normalization(sa_score, threshold=0.5, k=10) * 0.3
            )
            scores.append([main_score, docking_score, qed_score, sa_score])

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error processing {smi[:10]}...: {str(e)}")
            scores.append([-1.0, -1.0, -1.0, -1.0])

    return scores



def generate_3d_structure(smi, output_path):

    cmd = f"obabel -:'{smi}' -osdf --gen3d -O {output_path}"
    try:
        result = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT,
                                        timeout=30, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Error generating 3D structure for {smi}...: {e.output}")


def get_ligand_center(mol_path):
    """获取配体分子的中心坐标"""
    with tempfile.NamedTemporaryFile(suffix=".box", delete=True) as tmp_file:
        cmd = f"obabel -isdf {mol_path} -obox -O {tmp_file.name}"
        result = subprocess.check_output(cmd.split(), stderr=subprocess.STDOUT,
                                     timeout=30, universal_newlines=True)

        with open(tmp_file.name, 'r') as f:
            next(f)
            center_line = f.readline().strip()

        return re.findall(r'[-+]?[0-9]*\.?[0-9]+', center_line)

# def pdb2pdbqt(pdb_path, pdbqt_path):
#     """
#     调用obabel将pdb转换为pdbqt, 弃用
#     """
#     cmd = f"obabel -ipdb {pdb_path} -opdbqt -xr -O {pdbqt_path}"
#     result = subprocess.check_output(cmd.split(), stderr=subprocess.STDOUT,
#                                      timeout=30, universal_newlines=True)
#     return result


def sdf_to_pdbqt(sdf_path, pdbqt_path):
    cmd = f"obabel -isdf {sdf_path} -opdbqt -O {pdbqt_path} --partialcharge gasteiger"
    result = subprocess.check_output(cmd.split(), stderr=subprocess.STDOUT,
                                     timeout=30, universal_newlines=True)
    return result


def perform_docking(receptor_pdbqt_path, ligand_sdf_path, output_pdbqt_path, temp_dir, box_size=(50, 50, 50)):
    receptor_pdbqt = os.path.join(temp_dir, f"receptor.pdbqt")
    ligand_pdbqt = os.path.join(temp_dir, f"ligand.pdbqt")
    log_file = os.path.join(temp_dir, f"qvina.log")

    try:
        sdf_to_pdbqt(ligand_sdf_path, ligand_pdbqt)

        center = get_ligand_center(ligand_sdf_path)
        cmd = [
            './qvina02',
            '--receptor', receptor_pdbqt_path,
            '--ligand', ligand_pdbqt,
            '--out', output_pdbqt_path,
            '--center_x', center[0],
            '--center_y', center[1],
            '--center_z', center[2],
            '--size_x', str(box_size[0]),
            '--size_y', str(box_size[1]),
            '--size_z', str(box_size[2]),
            '--cpu', '4',
            '--num_modes', '10',
            '--exhaustiveness', '8',
            '--log', log_file
        ]

        try:
            result = subprocess.run(
                cmd,
                check=True,
                text=True,
                timeout=120,
                capture_output=True
            )
            if result.stderr:
                
                print(f"")
            score = parse_docking_score(result.stdout)
        except subprocess.TimeoutExpired:
            print("")
            score = 99.9
        except subprocess.CalledProcessError as e:
            print(f"")
            score = 99.9
    finally:
        None

    return score


def parse_docking_score(output):
    for line in output.split('\n'):
        if line.startswith('-----+'):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                return float(parts[1])
            except ValueError:
                continue
    return 99.9


def reverse_sigmoid_transformation(score):
    """将对接分数转换为0-1范围的值"""
    if score > 99:
        return 0.0

    LOW = -11
    HIGH = -6
    K = 0.2

    try:
        exponent = K * (score - (HIGH + LOW) / 2) * 10 / (HIGH - LOW)
        return 1 / (1 + 10 ** exponent)
    except Exception:
        return 0.0

