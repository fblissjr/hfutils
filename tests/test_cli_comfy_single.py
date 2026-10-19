"""CLI tests for `hfutils comfy`, `hfutils single`, `hfutils config`, root resolution."""

import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from hfutils.cli import app
from hfutils.config import ENV_COMFYUI_ROOT, resolve_comfyui_root
from hfutils.errors import PlanError
from hfutils.layouts.comfyui import normalize_components
from tests.conftest import make_diffusers_pipeline as _make_pipeline

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv(ENV_COMFYUI_ROOT, raising=False)


class TestNormalizeComponents:
    AVAIL = ["transformer", "vae", "text_encoder"]

    def test_aliases_and_commas(self):
        assert normalize_components(["dit,te"], self.AVAIL) == ["transformer", "text_encoder"]

    def test_all_means_everything(self):
        assert normalize_components(["vae", "all"], self.AVAIL) == []

    def test_unknown_lists_available(self):
        with pytest.raises(PlanError, match="Available: transformer, vae, text_encoder"):
            normalize_components(["bogus"], self.AVAIL)


class TestRootResolution:
    def test_precedence(self, tmp_path, monkeypatch):
        assert resolve_comfyui_root(None) is None
        runner.invoke(app, ["config", "set", "comfyui_root", str(tmp_path / "cfgroot")])
        assert resolve_comfyui_root(None) == (tmp_path / "cfgroot").resolve()
        monkeypatch.setenv(ENV_COMFYUI_ROOT, str(tmp_path / "env"))
        assert resolve_comfyui_root(None) == tmp_path / "env"
        assert resolve_comfyui_root(tmp_path / "flag") == tmp_path / "flag"


class TestComfy:
    def test_all_parts_with_env_root(self, tmp_path, monkeypatch):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"
        monkeypatch.setenv(ENV_COMFYUI_ROOT, str(comfy))
        result = runner.invoke(app, ["comfy", str(tmp_path), "--name", "X"])
        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/X.safetensors").exists()
        assert (comfy / "vae/X_vae.safetensors").exists()
        assert (comfy / "text_encoders/X_te.safetensors").exists()

    def test_positional_parts_with_aliases(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"
        result = runner.invoke(app, [
            "comfy", str(tmp_path), "dit", "vae", "--root", str(comfy), "--name", "X",
        ])
        assert result.exit_code == 0, result.output
        assert (comfy / "diffusion_models/X.safetensors").exists()
        assert (comfy / "vae/X_vae.safetensors").exists()
        assert not (comfy / "text_encoders").exists()

    def test_skip_alias(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"
        result = runner.invoke(app, [
            "comfy", str(tmp_path), "--skip", "te", "--root", str(comfy), "--name", "X",
        ])
        assert result.exit_code == 0, result.output
        assert not (comfy / "text_encoders").exists()
        assert (comfy / "vae/X_vae.safetensors").exists()

    def test_missing_root_explains_fix(self, tmp_path):
        _make_pipeline(tmp_path)
        result = runner.invoke(app, ["comfy", str(tmp_path)])
        assert result.exit_code != 0
        assert "config set comfyui_root" in result.output

    def test_unknown_part_lists_available(self, tmp_path):
        _make_pipeline(tmp_path)
        result = runner.invoke(app, ["comfy", str(tmp_path), "nope", "--root", str(tmp_path / "c")])
        assert result.exit_code != 0
        assert "Available:" in result.output

    def test_type_guessed_from_filename(self, tmp_path):
        f = tmp_path / "my_vae.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)
        comfy = tmp_path / "comfy"
        result = runner.invoke(app, ["comfy", str(f), "--root", str(comfy)])
        assert result.exit_code == 0, result.output
        assert (comfy / "vae/my_vae.safetensors").exists()

    def test_unguessable_file_asks_for_type(self, tmp_path):
        f = tmp_path / "m.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)
        result = runner.invoke(app, ["comfy", str(f), "--root", str(tmp_path / "c")])
        assert result.exit_code != 0
        assert "--as" in result.output or "--type" in result.output

    def test_parts_rejected_for_non_pipeline(self, tmp_path):
        f = tmp_path / "m_vae.safetensors"
        save_file({"w": torch.randn(2, 2)}, f)
        result = runner.invoke(app, ["comfy", str(f), "vae", "--root", str(tmp_path / "c")])
        assert result.exit_code != 0


class TestSingle:
    def test_no_parts_writes_all_to_dir(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        result = runner.invoke(app, ["single", str(tmp_path), "-o", str(out), "--name", "X"])
        assert result.exit_code == 0, result.output
        assert (out / "X.safetensors").exists()
        assert (out / "X_vae.safetensors").exists()

    def test_one_part_to_file(self, tmp_path):
        _make_pipeline(tmp_path)
        out = tmp_path / "flux.safetensors"
        result = runner.invoke(app, ["single", str(tmp_path), "dit", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists()


class TestDeprecatedConvert:
    def test_hidden_but_working_with_hint(self, tmp_path):
        _make_pipeline(tmp_path)
        comfy = tmp_path / "comfy"
        result = runner.invoke(app, [
            "convert", str(tmp_path), "--to", "comfyui", "--root", str(comfy), "--name", "X",
        ])
        assert result.exit_code == 0, result.output
        assert "deprecated" in result.output
        assert "convert" not in runner.invoke(app, ["--help"]).output.split("Common tasks")[0].split("Commands")[1]
