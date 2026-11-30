"""UMA-s-1p1 / OC20 scalar-feature mean pooling used by CatRetriever."""

import random

import numpy as np


class UMAEmbedder:
    def __init__(self, device="auto", seed=22):
        import torch
        from fairchem.core import FAIRChemCalculator, pretrained_mlip

        self.torch = torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device=device)
        predictor.model.eval()
        self.calc = FAIRChemCalculator(predictor, task_name="oc20")
        backbone = getattr(predictor.model, "module", predictor.model).backbone
        self.captured = None
        self.hook = backbone.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self.captured = output

    def __call__(self, atoms):
        if not len(atoms) or abs(np.linalg.det(atoms.cell.array)) < 1e-8:
            raise ValueError("Structure must have atoms and a nonzero-volume cell")
        atoms = atoms.copy()
        atoms.pbc = True
        atoms.calc = self.calc
        self.captured = None
        with self.torch.no_grad():
            atoms.get_potential_energy()
        node = self.captured
        if isinstance(node, dict):
            node = node.get("node_embedding", node.get("node_emb"))
        if not isinstance(node, self.torch.Tensor):
            raise RuntimeError("UMA backbone did not return node embeddings")
        if node.ndim == 4 and node.shape[0] == 1:
            node = node[0]
        if node.ndim == 3:
            node = node[:, 0, :]
        if tuple(node.shape) != (len(atoms), 128):
            raise ValueError(f"Unexpected UMA node shape: {tuple(node.shape)}")
        return node.mean(dim=0).detach().cpu().numpy().astype(np.float32)[None, :]

    def close(self):
        self.hook.remove()


def save_embedding(path, atoms, vector, kind, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **{f"{kind}_emb": vector},
        formula=atoms.get_chemical_formula(),
        chemical_system="-".join(sorted(set(atoms.get_chemical_symbols()))),
        num_atoms=np.int32(len(atoms)), model="uma-s-1p1", task="oc20", **metadata,
    )
