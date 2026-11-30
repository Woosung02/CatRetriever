"""Regression checks for discovery file interfaces and scientific conventions."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsorption_energy import DEFAULT_HKLS, load_targets
from catretriever.metadata import (
    chemical_system, metadata_by_sample, parse_hkl, parse_mattergen_id,
    read_csv, sample_id, write_csv,
)
from generate_bulks import build_command
from retrieve import read_embedding
from select_targets import select, score_or_none


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.metadata = {
            "slab_00001": {"sample_name": "sample_001", "chemical_system": "Fe-Ni", "hkl": "(1,1,1)"},
            "slab_00002": {"sample_name": "slab_00002", "chemical_system": "Co-Pt", "hkl": "<unk>"},
        }

    def test_identifier_and_miller_conventions(self):
        self.assertEqual(sample_id("sample_010"), "slab_00010")
        self.assertEqual(chemical_system("Ni-Fe"), "Fe-Ni")
        for text in ["(2,2,-1)", "2 2 -1", "[2, 2, -1]"]:
            self.assertEqual(parse_hkl(text), (2, 2, -1))
        self.assertEqual(parse_hkl("111"), (1, 1, 1))
        for text in ["<unk>", "000", "1.5,2,3", "1,2", "a1 b2 c3"]:
            with self.assertRaises(ValueError):
                parse_hkl(text)

    def test_duplicate_sample_aliases_are_rejected(self):
        path = self.directory / "metadata.csv"
        write_csv(path, [
            dict(sample_name="sample_001", chemical_system="Fe-Ni"),
            dict(sample_name="slab_00001", chemical_system="Ni-Fe"),
        ], ["sample_name", "chemical_system"])
        with self.assertRaises(ValueError):
            metadata_by_sample(path)

    def test_selection_boundary_and_both_sources(self):
        scores = [dict(sample_id="sample_001", query_idx="0", mp_top1_id="mp-1",
                       mp_top1_score="0.9", mattergen_top1_id="MG|Fe-Ni|gen_00001",
                       mattergen_top1_score="0.95")]
        accepted, low, invalid = select(scores, self.metadata, 0.9)
        self.assertEqual([len(accepted[s]) for s in ["mp", "mattergen"]], [1, 1])
        self.assertEqual(low, [])
        self.assertEqual(invalid, [])
        self.assertEqual(accepted["mp"][0]["h"], 1)

    def test_missing_mp_candidates_still_go_to_generation(self):
        scores = [dict(sample_id="sample_001", mp_top1_id="", mp_top1_score="")]
        accepted, low, _ = select(scores, self.metadata, 0.9)
        self.assertEqual(len(low), 1)
        self.assertEqual(low[0]["sample_system"], "Fe-Ni")
        self.assertEqual(accepted["mp"], [])

    def test_unknown_hkl_is_reported_alongside_low_score(self):
        accepted, low, invalid = select([
            dict(sample_id="slab_00002", mp_top1_score="0.5", mp_top1_id="mp-2")
        ], self.metadata, 0.9)
        self.assertEqual((len(accepted["mp"]), len(low), len(invalid)), (0, 1, 1))

    def test_repeated_query_and_invalid_scores_are_rejected(self):
        row = dict(sample_id="sample_001", mp_top1_score="0.95", mp_top1_id="mp-1")
        with self.assertRaises(ValueError):
            select([row, row], self.metadata, 0.9)
        with self.assertRaises(ValueError):
            score_or_none("2.0")
        self.assertIsNone(score_or_none("nan"))

    def test_selection_cli_outputs_feed_adsorption_reader(self):
        metadata_path = self.directory / "metadata.csv"
        write_csv(metadata_path, list(self.metadata.values()), ["sample_name", "chemical_system", "hkl"])
        score_path = self.directory / "scores.csv"
        write_csv(score_path, [dict(sample_id="sample_001", mp_top1_id="mp-1", mp_top1_score="0.9")],
                  ["sample_id", "mp_top1_id", "mp_top1_score"])
        out = self.directory / "selection"
        subprocess.run([sys.executable, str(ROOT / "select_targets.py"), "--scores", str(score_path),
                        "--slab_metadata", str(metadata_path), "--threshold", "0.9", "--out_dir", str(out)],
                       check=True, capture_output=True, text=True)
        self.assertEqual(load_targets(out / "mp_targets.csv", "specified"), {("mp", "mp-1"): [(1, 1, 1)]})
        self.assertEqual(load_targets(out / "mattergen_targets.csv", "specified"), {})
        self.assertEqual((out / "low_score_systems.txt").read_text(), "")

    def test_repeated_bulk_targets_merge_facets(self):
        path = self.directory / "targets.csv"
        write_csv(path, [dict(source="mattergen", bulk_id="MG|Fe-Ni|gen_00003", h=1, k=1, l=l)
                         for l in [0, 1, 1]], ["source", "bulk_id", "h", "k", "l"])
        targets = load_targets(path, "specified")
        self.assertEqual(targets[("mattergen", "MG|Fe-Ni|gen_00003")], [(1, 1, 0), (1, 1, 1)])
        self.assertEqual(len(load_targets(path, "default5")[("mattergen", "MG|Fe-Ni|gen_00003")]), 5)

    def test_mixed_sources_and_multiple_files_support_all_facet_modes(self):
        first, second = self.directory / "first.csv", self.directory / "second.csv"
        fields = ["source", "bulk_id", "h", "k", "l"]
        write_csv(first, [
            dict(source="mp", bulk_id="mp-1", h=1, k=0, l=0),
            dict(source="mattergen", bulk_id="MG|Ni-Fe|gen_3", h=1, k=1, l=1),
        ], fields)
        write_csv(second, [
            dict(source="mp", bulk_id="mp-1", h=2, k=2, l=-1),
            dict(source="mattergen", bulk_id="MG|Fe-Ni|gen_00003", h=1, k=1, l=1),
        ], fields)
        paths = [first, second]
        expected = {("mp", "mp-1"): [(1, 0, 0), (2, 2, -1)],
                    ("mattergen", "MG|Fe-Ni|gen_00003"): [(1, 1, 1)]}
        self.assertEqual(load_targets(paths, "query"), expected)
        self.assertEqual(load_targets(paths, "specified"), expected)
        self.assertEqual(load_targets(paths, "default5"), {key: DEFAULT_HKLS for key in expected})
        custom = load_targets(paths, "custom", ["1,1,0", "2,2,-1", "1,1,0"])
        self.assertEqual(custom, {key: [(1, 1, 0), (2, 2, -1)] for key in expected})

    def test_targets_without_query_hkl_can_use_independent_facets(self):
        scores = [dict(sample_id="slab_00002", mp_top1_id="mp-2", mp_top1_score="0.85")]
        accepted, low, invalid = select(scores, self.metadata, 0.84)
        self.assertEqual((len(accepted["mp"]), len(low), len(invalid)), (1, 0, 1))
        path = self.directory / "unknown_hkl.csv"
        write_csv(path, accepted["mp"], list(accepted["mp"][0]))
        self.assertEqual(load_targets(path, "default5"), {("mp", "mp-2"): DEFAULT_HKLS})
        self.assertEqual(load_targets(path, "custom", ["1,1,1"]), {("mp", "mp-2"): [(1, 1, 1)]})
        with self.assertRaisesRegex(ValueError, "query mode needs valid"):
            load_targets(path, "query")

    def test_query_mode_accepts_single_hkl_column(self):
        path = self.directory / "targets.csv"
        write_csv(path, [dict(source="mp", bulk_id="mp-1", hkl="(2,2,-1)")],
                  ["source", "bulk_id", "hkl"])
        self.assertEqual(load_targets(path, "query"), {("mp", "mp-1"): [(2, 2, -1)]})

    def test_adsorption_cli_validates_modes_before_loading_models(self):
        first, second = self.directory / "mp.csv", self.directory / "mg.csv"
        for path in [first, second]:
            write_csv(path, [], ["source", "bulk_id"])
        command = [sys.executable, str(ROOT / "adsorption_energy.py"),
                   "--targets", str(first), str(second)]
        for options in [[], ["--hkl_mode", "default5"], ["--hkl_mode", "specified"],
                        ["--hkl_mode", "custom", "--hkls", "1,0,0", "2,2,-1", "(-1,1,1)"]]:
            with self.subTest(options=options):
                result = subprocess.run(command + options, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("No selected targets", result.stdout)
        for options in [["--hkl_mode", "custom"], ["--hkl_mode", "query", "--hkls", "1,0,0"],
                        ["--hkl_mode", "custom", "--hkls", "0,0,0"],
                        ["--hkl_mode", "custom", "--hkls", "1.5,1,1"]]:
            with self.subTest(options=options):
                result = subprocess.run(command + options, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_selection_cli_defaults_to_study_threshold_and_keeps_scores(self):
        metadata = self.directory / "metadata.csv"
        scores = self.directory / "scores.csv"
        write_csv(metadata, [self.metadata["slab_00001"]], ["sample_name", "chemical_system", "hkl"])
        write_csv(scores, [dict(sample_id="sample_001", query_idx=i, mp_top1_id="mp-1", mp_top1_score=score)
                           for i, score in enumerate([0.83, 0.84, 0.85])],
                  ["sample_id", "query_idx", "mp_top1_id", "mp_top1_score"])
        before = scores.read_bytes()
        for options, expected in [([], ["0.84", "0.85"]), (["--threshold", "0.85"], ["0.85"])]:
            out = self.directory / ("study" if not options else "override")
            subprocess.run([sys.executable, str(ROOT / "select_targets.py"), "--scores", str(scores),
                            "--slab_metadata", str(metadata), "--out_dir", str(out)] + options,
                           check=True, capture_output=True, text=True)
            self.assertEqual([row["score"] for row in read_csv(out / "mp_targets.csv")], expected)
        self.assertEqual(scores.read_bytes(), before)

    def test_mattergen_frame_identity(self):
        self.assertEqual(parse_mattergen_id("MG|Ni-Fe|gen_00003"), ("Fe-Ni", 3))
        self.assertEqual(parse_mattergen_id("MG|Fe-Ni|Fe-Ni|gen_00003|gen_00003"), ("Fe-Ni", 3))
        with self.assertRaises(ValueError):
            parse_mattergen_id("MG|Fe-Ni|gen_-1")

    def test_embedding_reader_shape_values_and_object_metadata(self):
        path = self.directory / "embedding.npz"
        np.savez(path, bulk_emb=np.ones((1, 128)), metadata=np.array(["old format"], dtype=object))
        self.assertEqual(read_embedding(path, "bulk_emb", single=True).shape, (1, 128))
        for values in [np.ones((2, 128)), np.ones((1, 127)), np.full((1, 128), np.nan)]:
            np.savez(path, bulk_emb=values)
            with self.assertRaises(ValueError):
                read_embedding(path, "bulk_emb", single=True)

    def test_empty_target_csv_does_not_select_all_queries(self):
        metadata_path = self.directory / "metadata.csv"
        write_csv(metadata_path, list(self.metadata.values()), ["sample_name", "chemical_system", "hkl"])
        targets = self.directory / "targets.csv"
        write_csv(targets, [], ["sample_id", "query_idx"])
        output = self.directory / "retrieval.csv"
        subprocess.run([sys.executable, str(ROOT / "retrieve.py"), "--slab_npz_dir", "absent",
                        "--bulk_npz_dir", "absent", "--slab_metadata", str(metadata_path),
                        "--target_csv", str(targets), "--out_csv", str(output)],
                       check=True, capture_output=True, text=True)
        self.assertEqual(read_csv(output, ["sample_id", "query_idx"]), [])

    def test_generation_command_uses_single_property_argument(self):
        args = Namespace(out_dir=self.directory, energy_above_hull=0.1, batch_size=16, num_batches=2, guidance=2.0)
        command = build_command("mattergen-generate", "Fe-Ni", args)
        self.assertIn("--num_batches=2", command)
        props = [value for value in command if value.startswith("--properties_to_condition_on=")]
        self.assertEqual(len(props), 1)
        self.assertIn("'chemical_system': 'Fe-Ni'", props[0])

    def test_generation_dry_run_does_not_write_outputs(self):
        systems = self.directory / "systems.txt"
        systems.write_text("Ni-Fe\nFe-Ni\n")
        out = self.directory / "generated"
        result = subprocess.run([sys.executable, str(ROOT / "generate_bulks.py"), "--systems_file", str(systems),
                                 "--energy_above_hull", "0.1", "--out_dir", str(out), "--dry_run"],
                                check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.count("--pretrained-name="), 1)
        self.assertFalse(out.exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class ModelTests(unittest.TestCase):
    def test_training_and_retrieval_projectors_match(self):
        import torch
        from train import Projector
        from catretriever.models import load_projectors

        query, bulk = load_projectors(ROOT / "CatRetriever.pt", "cpu")
        original = Projector().eval()
        original.load_state_dict(query.state_dict())
        vector = torch.arange(128, dtype=torch.float32)[None, :]
        torch.testing.assert_close(query(vector), original(vector))
        self.assertEqual(bulk(vector).shape, (1, 128))


@unittest.skipUnless(importlib.util.find_spec("ase") and importlib.util.find_spec("networkx"),
                     "ASE and NetworkX are required")
class AdsorptionGraphTests(unittest.TestCase):
    def test_nitrogen_substrate_is_not_an_adsorbate(self):
        from ase import Atoms
        from catretriever.adsorption_sites import adsorbate_indices

        atoms = Atoms("PtNN", positions=[[0, 0, 0], [2, 0, 0], [0, 0, 2]], cell=[10, 10, 10])
        atoms.set_tags([1, 1, 2])
        self.assertEqual(adsorbate_indices(atoms), [2])

    def test_identical_sites_merge_and_distinct_connectivity_remains(self):
        from ase import Atoms
        from catretriever.adsorption_sites import unique_sites

        atop = Atoms("Pt2N", positions=[[0, 0, 0], [2.6, 0, 0], [0, 0, 1.7]], cell=[12, 12, 12], pbc=True)
        atop.set_tags([1, 1, 2])
        bridge = atop.copy()
        bridge.positions[2] = [1.3, 0, 1.5]
        self.assertEqual(unique_sites([atop, atop.copy(), bridge]), [0, 2])


if __name__ == "__main__":
    unittest.main()
