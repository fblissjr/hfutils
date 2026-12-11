"""CLI-level tests for `hfutils convert <src> --to <layout>`."""

import torch
from safetensors.torch import load_file, save_file
from typer.testing import CliRunner

from hfutils.cli import app
from hfutils.errors import StreamMergeError
from tests.conftest import make_diffusers_pipeline as _make_pipeline
from tests.conftest import make_sharded_component as _make_sharded

runner = CliRunner()


class TestConvertToComfyui:
    def test_packs_full_pipeline(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "MyModel",
        ])
        assert result.exit_code == 0, result.output

        merged = load_file(str(comfy / "diffusion_models/MyModel.safetensors"))
        assert set(merged.keys()) == {"a.weight", "a.bias", "b.weight", "b.bias"}
        assert (comfy / "vae/MyModel_vae.safetensors").exists()
        assert (comfy / "text_encoders/MyModel_te.safetensors").exists()

    def test_only_filter_repeatable(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X",
            "--only", "transformer", "--only", "vae",
        ])
        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/X.safetensors").exists()
        assert (comfy / "vae/X_vae.safetensors").exists()
        assert not (comfy / "text_encoders").exists()

    def test_single_file_requires_as(self, tmp_path):
        f = tmp_path / "m.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)

        result = runner.invoke(app, [
            "convert", str(f), "--to", "comfyui",
            "--root", str(tmp_path / "c"), "--name", "X",
        ])
        assert result.exit_code != 0
        assert "--as" in result.output

    def test_single_file_with_as(self, tmp_path):
        f = tmp_path / "m.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(f), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--as", "diffusion_model",
        ])
        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/X.safetensors").exists()

    def test_dry_run_writes_nothing(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--dry-run",
        ])
        assert result.exit_code == 0, result.output
        assert "DRY RUN" in result.output
        assert not comfy.exists()

    def test_default_name_from_source_dir(self, tmp_path):
        pipeline_dir = tmp_path / "MyPipeline"
        pipeline_dir.mkdir()
        _make_pipeline(pipeline_dir)
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(pipeline_dir), "--to", "comfyui",
            "--root", str(comfy), "--only", "transformer",
        ])
        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/MyPipeline.safetensors").exists()

    def test_missing_root_errors_cleanly(self, tmp_path):
        _make_pipeline(tmp_path)
        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui", "--name", "X",
        ])
        assert result.exit_code != 0
        assert "--root" in result.output


class TestConvertToSingle:
    def test_merges_sharded_dir(self, tmp_path):
        src_dir = tmp_path / "sharded"
        src_dir.mkdir()
        expected = _make_sharded(src_dir)
        out = tmp_path / "merged.safetensors"

        result = runner.invoke(app, [
            "convert", str(src_dir), "--to", "single", "--out", str(out),
        ])
        assert result.exit_code == 0, result.output

        merged = load_file(str(out))
        assert set(merged.keys()) == set(expected.keys())
        for k, v in expected.items():
            assert torch.equal(merged[k], v)

    def test_copies_single_file(self, tmp_path):
        src = tmp_path / "in.safetensors"
        save_file({"w": torch.randn(3, 3)}, src)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(src), "--to", "single", "--out", str(out),
        ])
        assert result.exit_code == 0, result.output
        assert torch.equal(load_file(str(out))["w"], load_file(str(src))["w"])

    def test_pipeline_without_component_errors(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "single", "--out", str(out),
        ])
        assert result.exit_code != 0
        assert "--component" in result.output

    def test_component_flag_merges_pipeline_subdir(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "single", "--out", str(out),
            "--component", "transformer",
        ])
        assert result.exit_code == 0, result.output
        assert out.exists()
        merged = load_file(str(out))
        assert set(merged.keys()) == {"a.weight", "a.bias", "b.weight", "b.bias"}

    def test_unknown_component_errors(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "single", "--out", str(out),
            "--component", "bogus",
        ])
        assert result.exit_code != 0
        assert "bogus" in result.output

    def test_component_on_non_pipeline_errors(self, tmp_path):
        f = tmp_path / "m.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(f), "--to", "single", "--out", str(out),
            "--component", "transformer",
        ])
        assert result.exit_code != 0

    def test_missing_out_errors_cleanly(self, tmp_path):
        src_dir = tmp_path / "sharded"
        src_dir.mkdir()
        _make_sharded(src_dir)

        result = runner.invoke(app, [
            "convert", str(src_dir), "--to", "single",
        ])
        assert result.exit_code != 0
        assert "--out" in result.output

    def test_dry_run_writes_nothing(self, tmp_path):
        src_dir = tmp_path / "sharded"
        src_dir.mkdir()
        _make_sharded(src_dir)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(src_dir), "--to", "single", "--out", str(out),
            "--dry-run",
        ])
        assert result.exit_code == 0, result.output
        assert "DRY RUN" in result.output
        assert not out.exists()

    def test_all_flag_converts_all_pipeline_components_to_dir(self, tmp_path):
        pipeline_dir = tmp_path / "MyPipe"
        pipeline_dir.mkdir()
        _make_pipeline(pipeline_dir)
        out_dir = tmp_path / "out_dir"

        result = runner.invoke(app, [
            "convert", str(pipeline_dir), "--to", "single",
            "--all", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, result.output
        assert (out_dir / "MyPipe.safetensors").exists()
        assert (out_dir / "MyPipe_vae.safetensors").exists()
        assert (out_dir / "MyPipe_te.safetensors").exists()

    def test_repeatable_component_converts_selected_parts_to_dir(self, tmp_path):
        pipeline_dir = tmp_path / "MyPipe"
        pipeline_dir.mkdir()
        _make_pipeline(pipeline_dir)
        out_dir = tmp_path / "out_dir"

        result = runner.invoke(app, [
            "convert", str(pipeline_dir), "--to", "single",
            "--component", "transformer", "--component", "vae",
            "--out", str(out_dir), "--name", "Custom",
        ])
        assert result.exit_code == 0, result.output
        assert (out_dir / "Custom.safetensors").exists()
        assert (out_dir / "Custom_vae.safetensors").exists()
        assert not (out_dir / "Custom_te.safetensors").exists()

    def test_all_flag_with_safetensors_file_out_errors(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "single",
            "--all", "--out", str(out),
        ])
        assert result.exit_code != 0
        assert "directory" in result.output.lower()



class TestConvertErrorHandling:
    def test_streammergeerror_reported_cleanly_not_as_traceback(self, tmp_path):
        """A real StreamMergeError (duplicate tensor name across shards)
        escaping PlanRunner.run() must be caught and reported cleanly, not
        crash with a raw traceback -- previously nothing wrapped this call."""
        src_dir = tmp_path / "colliding"
        src_dir.mkdir()
        save_file({"w": torch.randn(2, 2)}, src_dir / "shard-00001.safetensors")
        save_file({"w": torch.randn(2, 2)}, src_dir / "shard-00002.safetensors")
        out = tmp_path / "out.safetensors"

        result = runner.invoke(app, [
            "convert", str(src_dir), "--to", "single", "--out", str(out),
        ])

        assert result.exit_code == 1
        assert not isinstance(result.exception, StreamMergeError)
        assert "Error" in result.output
        assert "uplicate" in result.output

    def test_verify_checks_all_ops_not_just_first_failure(self, tmp_path, monkeypatch):
        """The old `all(_verify_written(...) for op in plan.ops)` short-
        circuited on the first failing op in a multi-component plan,
        silently skipping verification (and printing) for the rest."""
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"

        monkeypatch.setattr(
            "hfutils.cli_support.verify_output",
            lambda dest, manifest: (False, "forced mismatch"),
        )

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--verify",
        ])

        assert result.exit_code == 2
        assert result.output.count("forced mismatch") >= 2

    def test_incomplete_pipeline_component_refuses_to_write(self, tmp_path):
        """The most severe finding: converting a pipeline with an
        interrupted download (one shard missing, index.json present) must
        refuse cleanly, not silently merge what's present into a
        syntactically valid but incomplete output."""
        _make_pipeline(tmp_path)
        shard = tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
        shard.unlink()
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X",
        ])

        assert result.exit_code == 1
        assert "incomplete" in result.output.lower()
        assert not comfy.exists()

    def test_dry_run_surfaces_incomplete_component(self, tmp_path):
        """--dry-run returns before PlanRunner.run() is ever called, so it
        never used to reach the hard-stop check -- giving a false 'looks
        fine' signal for a pipeline the real run refuses."""
        _make_pipeline(tmp_path)
        shard = tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
        shard.unlink()
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--dry-run",
        ])

        assert result.exit_code == 0, result.output
        assert "incomplete" in result.output.lower()
        assert not comfy.exists()

    def test_dry_run_surfaces_missing_component(self, tmp_path):
        import json

        (tmp_path / "model_index.json").write_text(json.dumps({
            "_class_name": "P",
            "transformer": ["diffusers", "T"],
            "vae": ["diffusers", "AutoencoderKL"],
        }), encoding="utf-8")
        (tmp_path / "transformer").mkdir()
        save_file({"w": torch.randn(2, 2)}, tmp_path / "transformer" / "model.safetensors")
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--dry-run",
        ])

        assert result.exit_code == 0, result.output
        assert "vae" in result.output.lower()
        assert "missing" in result.output.lower()

    def test_incomplete_pipeline_component_force_writes_with_warning(self, tmp_path):
        """--force is an explicit opt-in to convert a known-incomplete
        source anyway -- it must still write, and still warn, not proceed
        silently."""
        _make_pipeline(tmp_path)
        shard = tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
        shard.unlink()
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--force",
        ])

        assert result.exit_code == 0, result.output
        assert "incomplete" in result.output.lower()
        assert (comfy / "diffusion_models/X.safetensors").exists()

    def test_verify_after_force_carries_a_caveat(self, tmp_path):
        """verify_output can only compare the output against a Manifest
        derived from what was actually written -- after a --force write of a
        known-incomplete component it always reports a tensor-level match,
        since there's nothing to compare against but itself. --verify must
        not print an unqualified 'Verified' for an op that was forced
        through despite being broken."""
        _make_pipeline(tmp_path)
        shard = tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
        shard.unlink()
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--force", "--verify",
        ])

        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/X.safetensors").exists()
        # transformer -> diffusion_models/X.safetensors (no suffix, unlike
        # vae/text_encoder's _vae/_te), so this is unambiguous.
        assert "Verified X.safetensors" in result.output
        assert "--force" in result.output and "note:" in result.output.lower()

    def test_pipeline_missing_entire_component_refuses_to_write(self, tmp_path):
        """A component whose entire shard set failed to download (declared
        in model_index.json, zero weight files on disk) is a worse case
        than a partial shard loss and must also be refused."""
        import json

        (tmp_path / "model_index.json").write_text(json.dumps({
            "_class_name": "P",
            "transformer": ["diffusers", "T"],
            "vae": ["diffusers", "AutoencoderKL"],
        }), encoding="utf-8")
        (tmp_path / "transformer").mkdir()
        save_file({"w": torch.randn(2, 2)}, tmp_path / "transformer" / "model.safetensors")
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X",
        ])

        assert result.exit_code == 1
        assert "vae" in result.output.lower()
        assert "missing" in result.output.lower()
        assert not comfy.exists()

    def test_pipeline_missing_entire_component_force_writes_with_warning(self, tmp_path):
        import json

        (tmp_path / "model_index.json").write_text(json.dumps({
            "_class_name": "P",
            "transformer": ["diffusers", "T"],
            "vae": ["diffusers", "AutoencoderKL"],
        }), encoding="utf-8")
        (tmp_path / "transformer").mkdir()
        save_file({"w": torch.randn(2, 2)}, tmp_path / "transformer" / "model.safetensors")
        comfy = tmp_path / "comfy"

        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui",
            "--root", str(comfy), "--name", "X", "--force",
        ])

        assert result.exit_code == 0, result.output
        assert "vae" in result.output.lower()
        assert (comfy / "diffusion_models/X.safetensors").exists()


class TestConvertValidation:
    def test_unrecognized_source(self, tmp_path):
        result = runner.invoke(app, [
            "convert", str(tmp_path / "nope"),
            "--to", "single", "--out", str(tmp_path / "out.safetensors"),
        ])
        assert result.exit_code != 0
        assert "unrecognized" in result.output

    def test_missing_to_flag(self, tmp_path):
        """--to is required."""
        result = runner.invoke(app, ["convert", str(tmp_path)])
        assert result.exit_code != 0

    def test_invalid_to_value_rejected_by_enum(self, tmp_path):
        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "bogus",
        ])
        assert result.exit_code != 0
