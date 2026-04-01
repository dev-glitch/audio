from __future__ import annotations

import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ti_nspire_transfer as helper  # noqa: E402


class NdlessSpecTests(unittest.TestCase):
    def test_resolve_spec_for_cx_ii_6_2(self) -> None:
        spec = helper.resolve_spec("6.2.0.333")
        self.assertEqual(spec.release_tag, "r2021")
        self.assertEqual(spec.release_asset, "ndless-r2021.zip")
        self.assertEqual(spec.installer_name, "ndless_installer_4.5.5-6.2.0.tns")
        self.assertEqual(spec.resources_name, "ndless_resources.tns")


class StagingNameTests(unittest.TestCase):
    def test_choose_staged_name_preserves_stem_and_adds_slug_on_collision(self) -> None:
        used: set[str] = set()

        first = helper.choose_staged_name(Path("doom.wad"), used)
        used.add(first)
        self.assertEqual(first, "doom.wad.tns")

        second = helper.choose_staged_name(Path("mods/doom.wad"), used)
        used.add(second)
        self.assertEqual(second, "doom.wad__mods.tns")

        third = helper.choose_staged_name(Path("mods/retro/doom.wad"), used)
        self.assertEqual(third, "doom.wad__mods__retro.tns")

    def test_scan_source_files_skips_hidden_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source"
            stage_root = tmp_path / "stage"
            (source / "visible").mkdir(parents=True)
            (source / ".git").mkdir()
            (source / "visible" / "game.bin").write_text("payload", encoding="utf-8")
            (source / ".git" / "config").write_text("ignore", encoding="utf-8")
            (source / ".hidden").write_text("ignore", encoding="utf-8")

            files = helper.scan_source_files(source, stage_root)
            self.assertEqual([path.relative_to(source.resolve()) for path in files], [Path("visible/game.bin")])

    def test_ensure_local_stage_file_overwrites_existing_read_only_stage_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source.tns"
            staged = tmp_path / "stage" / "source.tns"

            source.write_text("new payload", encoding="utf-8")
            staged.parent.mkdir(parents=True)
            staged.write_text("old payload", encoding="utf-8")
            staged.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

            helper.ensure_local_stage_file(source, staged)

            self.assertEqual(staged.read_text(encoding="utf-8"), "new payload")
            self.assertTrue(staged.stat().st_mode & stat.S_IWUSR)


class ZipExtractionTests(unittest.TestCase):
    def test_extract_zip_member_finds_named_payload_by_basename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "bundle.zip"
            resources_out = tmp_path / "ndless_resources.tns"
            installer_out = tmp_path / "ndless_installer_4.5.5-6.2.0.tns"

            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("nested/path/ndless_resources.tns", "resources")
                archive.writestr("another/path/ndless_installer_4.5.5-6.2.0.tns", "installer")

            helper.extract_zip_member(zip_path, "ndless_resources.tns", resources_out)
            helper.extract_zip_member(zip_path, "ndless_installer_4.5.5-6.2.0.tns", installer_out)

            self.assertEqual(resources_out.read_text(encoding="utf-8"), "resources")
            self.assertEqual(installer_out.read_text(encoding="utf-8"), "installer")


if __name__ == "__main__":
    unittest.main()
