"""Tests for CivitAI provider."""

from unittest.mock import patch, MagicMock

import orjson
import pytest
from typer.testing import CliRunner

from hfutils.cli import app
from hfutils.providers.civitai import CivitaiClient, parse_model_ref, DownloadInfo


def _mock_response(data: dict) -> MagicMock:
    """Create a mock urllib response returning JSON."""
    body = orjson.dumps(data)
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _ref(target: str):
    ref = parse_model_ref(target)
    assert ref is not None, f"expected parse to succeed for {target!r}"
    return ref


class TestParseModelRef:
    def test_numeric_id(self):
        ref = _ref("12345")
        assert ref.model_id == 12345
        assert ref.version_id is None
        assert ref.host == "civitai.com"

    def test_air_urn(self):
        ref = _ref("civitai:67890")
        assert ref.model_id == 67890
        assert ref.version_id is None

    def test_air_urn_with_version(self):
        ref = _ref("civitai:67890@1234")
        assert ref.model_id == 67890
        assert ref.version_id == 1234

    def test_air_urn_full_form_with_version(self):
        ref = _ref("urn:air:flux:lora:civitai:67890@1234")
        assert ref.model_id == 67890
        assert ref.version_id == 1234

    def test_civitai_url(self):
        ref = _ref("https://civitai.com/models/12345/some-model-name")
        assert ref.model_id == 12345
        assert ref.version_id is None
        assert ref.host == "civitai.com"

    def test_civitai_url_with_version(self):
        ref = _ref("https://civitai.com/models/12345?modelVersionId=99")
        assert ref.model_id == 12345
        assert ref.version_id == 99

    def test_civitai_url_with_slug_and_version(self):
        ref = _ref("https://civitai.com/models/12345/my-lora?modelVersionId=99")
        assert ref.model_id == 12345
        assert ref.version_id == 99

    def test_civitai_red_url(self):
        ref = _ref("https://civitai.red/models/12345/some-name")
        assert ref.model_id == 12345
        assert ref.host == "civitai.red"

    def test_civitai_red_url_with_version(self):
        ref = _ref("https://civitai.red/models/12345?modelVersionId=99")
        assert ref.model_id == 12345
        assert ref.version_id == 99
        assert ref.host == "civitai.red"

    def test_invalid_returns_none(self):
        assert parse_model_ref("not-a-model") is None

    def test_empty_returns_none(self):
        assert parse_model_ref("") is None


class TestCivitaiClient:
    def test_search(self):
        api_response = {
            "items": [
                {"id": 1, "name": "Test LoRA", "creator": {"username": "user1"}},
                {"id": 2, "name": "Another Model", "creator": {"username": "user2"}},
            ]
        }
        client = CivitaiClient(api_key="test-key")

        with patch("urllib.request.urlopen", return_value=_mock_response(api_response)):
            results = client.search("test", limit=5)

        assert len(results) == 2
        assert results[0]["name"] == "Test LoRA"

    def test_get_model(self):
        model_data = {
            "id": 12345,
            "name": "Flux LoRA",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [
                        {"name": "model.safetensors", "sizeKB": 1024, "primary": True}
                    ],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                }
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            model = client.get_model(12345)

        assert model["name"] == "Flux LoRA"
        assert len(model["modelVersions"]) == 1

    def test_resolve_download(self):
        model_data = {
            "id": 12345,
            "name": "Flux LoRA",
            "description": "A test model.",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "baseModel": "Flux.1 D",
                    "trainedWords": ["mychar", "1girl"],
                    "files": [
                        {"name": "model.safetensors", "sizeKB": 2048, "primary": True}
                    ],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                }
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            info = client.resolve_download(12345)

        assert isinstance(info, DownloadInfo)
        assert info.filename == "model.safetensors"
        assert info.size_bytes == 2048 * 1024
        assert "download" in info.url
        assert info.model_id == 12345
        assert info.version_id == 100
        assert info.base_model == "Flux.1 D"
        assert info.trained_words == ["mychar", "1girl"]
        assert info.description == "A test model."

    def test_resolve_download_missing_optional_fields(self):
        model_data = {
            "id": 12345,
            "name": "Bare LoRA",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [{"name": "m.safetensors", "sizeKB": 1, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                }
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            info = client.resolve_download(12345)

        assert info.trained_words == []
        assert info.base_model is None
        assert info.description is None

    def test_resolve_download_specific_version_by_id(self):
        model_data = {
            "id": 12345,
            "name": "Multi Version",
            "modelVersions": [
                {
                    "id": 200,
                    "name": "v2.0",
                    "files": [{"name": "v2.safetensors", "sizeKB": 4096, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/200",
                },
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [{"name": "v1.safetensors", "sizeKB": 2048, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                },
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            info = client.resolve_download(12345, version_id=100)

        assert info.filename == "v1.safetensors"
        assert info.version_id == 100

    def test_resolve_download_missing_expected_key_raises_valueerror(self):
        """A CivitAI API response missing an expected key (e.g. downloadUrl)
        must raise ValueError, not a raw KeyError -- _api_call only catches
        (OSError, ValueError), so an uncaught KeyError would crash the CLI
        with a traceback instead of a clean message."""
        model_data = {
            "id": 12345,
            "name": "Malformed",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [{"name": "m.safetensors", "sizeKB": 1, "primary": True}],
                    # downloadUrl missing
                }
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            with pytest.raises(ValueError, match="downloadUrl"):
                client.resolve_download(12345)

    def test_resolve_download_explicit_null_sizekb_raises_valueerror(self):
        """dict.get(key, default) only substitutes the default for a
        *missing* key, not a present key whose value is explicit JSON null.
        `int(primary.get("sizeKB", 0))` -> int(None) raises TypeError, which
        the except KeyError block didn't catch."""
        model_data = {
            "id": 12345,
            "name": "Malformed",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [{"name": "m.safetensors", "sizeKB": None, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                }
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            with pytest.raises(ValueError):
                client.resolve_download(12345)

    def test_resolve_download_unknown_version_id_raises(self):
        model_data = {
            "id": 12345,
            "name": "Multi Version",
            "modelVersions": [
                {
                    "id": 200,
                    "name": "v2.0",
                    "files": [{"name": "v2.safetensors", "sizeKB": 4096, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/200",
                },
            ],
        }
        client = CivitaiClient()

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            with pytest.raises(ValueError, match="Version 999 not found"):
                client.resolve_download(12345, version_id=999)

    def test_auth_header_sent(self):
        client = CivitaiClient(api_key="my-secret-key")

        with patch("urllib.request.urlopen", return_value=_mock_response({"items": []})) as mock_open:
            client.search("test")

        req = mock_open.call_args[0][0]
        assert req.get_header("Authorization") == "Bearer my-secret-key"

    def test_api_key_from_env(self):
        with patch.dict("os.environ", {"CIVITAI_API_KEY": "env-key"}):
            client = CivitaiClient()
            assert client.api_key == "env-key"

    def test_default_host_is_civitai_com(self):
        client = CivitaiClient()
        assert client.host == "civitai.com"
        assert client.base_url == "https://civitai.com/api/v1"

    def test_custom_host_civitai_red(self):
        client = CivitaiClient(host="civitai.red")
        assert client.host == "civitai.red"
        assert client.base_url == "https://civitai.red/api/v1"

    def test_red_host_used_in_request(self):
        client = CivitaiClient(host="civitai.red")
        with patch("urllib.request.urlopen", return_value=_mock_response({"items": []})) as mock_open:
            client.search("test")
        req = mock_open.call_args[0][0]
        assert "civitai.red" in req.full_url


class TestSearchCli:
    """`civitai search` had its own bare `except Exception`, inconsistent
    with `info`/`dl` routing through `_api_call`'s narrower
    (OSError, ValueError) catch -- now it shares the same path."""

    def test_network_error_reported_cleanly(self):
        runner = CliRunner()
        import urllib.error

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            result = runner.invoke(app, ["civitai", "search", "some query"])

        assert result.exit_code != 0
        assert not isinstance(result.exception, urllib.error.URLError)
        assert "Error" in result.output

    def test_no_results_message(self):
        runner = CliRunner()
        with patch("urllib.request.urlopen", return_value=_mock_response({"items": []})):
            result = runner.invoke(app, ["civitai", "search", "some query"])

        assert result.exit_code == 0, result.output
        assert "No results found" in result.output

    def test_malformed_result_item_reported_cleanly(self):
        """A search result missing 'id' or 'name' must not crash with a raw
        KeyError -- cli_guard doesn't catch bare KeyError, and this loop had
        no guard of its own, unlike info()'s identical-shape risk."""
        runner = CliRunner()
        results = {"items": [{"type": "LORA"}]}  # no "id", no "name"

        with patch("urllib.request.urlopen", return_value=_mock_response(results)):
            result = runner.invoke(app, ["civitai", "search", "some query"])

        assert result.exit_code != 0
        assert not isinstance(result.exception, KeyError)
        assert "Error" in result.output


class TestInfoCli:
    def test_malformed_response_reported_cleanly(self):
        """A model response missing an expected key (e.g. 'name') must exit
        cleanly, not crash with a raw KeyError traceback."""
        runner = CliRunner()
        model_data = {"id": 12345}  # no "name"

        with patch("urllib.request.urlopen", return_value=_mock_response(model_data)):
            result = runner.invoke(app, ["civitai", "info", "12345"])

        assert result.exit_code != 0
        assert not isinstance(result.exception, KeyError)
        assert "Error" in result.output


class TestDlSidecar:
    """`civitai dl` writes a <file>.civitai.json sidecar after downloading."""

    def _model_data(self) -> dict:
        return {
            "id": 12345,
            "name": "Flux LoRA",
            "description": "<p>Use mychar to trigger.</p>",
            "modelVersions": [
                {
                    "id": 100,
                    "name": "v1.0",
                    "baseModel": "Flux.1 D",
                    "trainedWords": ["mychar", "1girl"],
                    "files": [
                        {"name": "model.safetensors", "sizeKB": 1, "primary": True}
                    ],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                }
            ],
        }

    def test_writes_sidecar_with_metadata(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._model_data()),
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            def _fake_dl(url, dest, total_size, headers):
                dest.write_bytes(b"x")
                return True
            mock_dl.side_effect = _fake_dl

            result = runner.invoke(
                app,
                ["civitai", "dl", "12345", "--output", str(tmp_path)],
                input="y\n",
            )

        assert result.exit_code == 0, result.output
        sidecar = tmp_path / "model.safetensors.civitai.json"
        assert sidecar.exists()

        data = orjson.loads(sidecar.read_bytes())
        assert data["model_id"] == 12345
        assert data["version_id"] == 100
        assert data["model_name"] == "Flux LoRA"
        assert data["version_name"] == "v1.0"
        assert data["base_model"] == "Flux.1 D"
        assert data["trained_words"] == ["mychar", "1girl"]
        assert "mychar" in data["description"]

    def _multi_version_data(self) -> dict:
        return {
            "id": 12345,
            "name": "Multi LoRA",
            "modelVersions": [
                {
                    "id": 200,
                    "name": "v2.0",
                    "files": [{"name": "v2.safetensors", "sizeKB": 1, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/200",
                },
                {
                    "id": 100,
                    "name": "v1.0",
                    "files": [{"name": "v1.safetensors", "sizeKB": 1, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                },
            ],
        }

    def test_dl_version_flag_picks_specific_version(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._multi_version_data()),
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, dest, total_size, headers: dest.write_bytes(b"x")

            result = runner.invoke(
                app,
                ["civitai", "dl", "12345", "--version", "100", "--output", str(tmp_path)],
                input="y\n",
            )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "v1.safetensors").exists()
        sidecar = tmp_path / "v1.safetensors.civitai.json"
        assert orjson.loads(sidecar.read_bytes())["version_id"] == 100

    def test_dl_uses_url_embedded_version(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._multi_version_data()),
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, dest, total_size, headers: dest.write_bytes(b"x")

            result = runner.invoke(
                app,
                [
                    "civitai", "dl",
                    "https://civitai.com/models/12345?modelVersionId=100",
                    "--output", str(tmp_path),
                ],
                input="y\n",
            )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "v1.safetensors").exists()

    def test_dl_red_url_uses_red_host(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._model_data()),
        ) as mock_open, patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, dest, total_size, headers: dest.write_bytes(b"x")

            result = runner.invoke(
                app,
                [
                    "civitai", "dl",
                    "https://civitai.red/models/12345/x",
                    "--output", str(tmp_path),
                ],
                input="y\n",
            )

        assert result.exit_code == 0, result.output
        api_call = mock_open.call_args_list[0][0][0]
        assert "civitai.red" in api_call.full_url

    def test_no_sidecar_when_download_fails(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._model_data()),
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = RuntimeError("network exploded")

            result = runner.invoke(
                app,
                ["civitai", "dl", "12345", "--output", str(tmp_path)],
                input="y\n",
            )

        assert result.exit_code != 0
        assert not (tmp_path / "model.safetensors.civitai.json").exists()

    def test_no_sidecar_when_download_returns_false(self, tmp_path):
        """download_file reports failure via a `False` return, not always an
        exception (it internally catches HTTPError/OSError and returns
        False) -- dl() must check that return value before writing the
        sidecar, not just rely on exceptions propagating."""
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen",
            return_value=_mock_response(self._model_data()),
        ), patch("hfutils.commands.civitai.download_file", return_value=False):
            result = runner.invoke(
                app,
                ["civitai", "dl", "12345", "--output", str(tmp_path)],
                input="y\n",
            )

        assert result.exit_code != 0
        assert not (tmp_path / "model.safetensors.civitai.json").exists()


class TestAirFileId:
    """AIR's optional `+{fileId}` segment pins one ModelFile on a version:
    urn:air:{ecosystem}:{type}:civitai:{id}[@{version}][+{fileId}][.{format}]."""

    def test_full_urn_with_version_and_file(self):
        ref = _ref("urn:air:minimaxh3:lora:civitai:123456@3416478+1234566")
        assert (ref.model_id, ref.version_id, ref.file_id) == (123456, 3416478, 1234566)

    def test_file_without_version(self):
        ref = _ref("urn:air:sdxl:checkpoint:civitai:827184+2402203")
        assert (ref.model_id, ref.version_id, ref.file_id) == (827184, None, 2402203)

    def test_file_with_format_suffix(self):
        ref = _ref("civitai:827184@2514310+2402203.safetensor")
        assert (ref.model_id, ref.version_id, ref.file_id) == (827184, 2514310, 2402203)

    def test_no_file_id_by_default(self):
        assert _ref("urn:air:sdxl:lora:civitai:1@2").file_id is None
        assert _ref("12345").file_id is None

    def _two_file_model(self) -> dict:
        return {
            "id": 12345,
            "name": "Multi File",
            "modelVersions": [
                {
                    "id": 200,
                    "name": "v2",
                    "files": [
                        {
                            "id": 901, "name": "v2-bf16.safetensors", "sizeKB": 4, "primary": True,
                            "downloadUrl": "https://civitai.com/api/download/models/200?fileId=901",
                        },
                    ],
                    "downloadUrl": "https://civitai.com/api/download/models/200",
                },
                {
                    "id": 100,
                    "name": "v1",
                    "files": [
                        {
                            "id": 801, "name": "v1-bf16.safetensors", "sizeKB": 4, "primary": True,
                            "downloadUrl": "https://civitai.com/api/download/models/100?fileId=801",
                        },
                        {
                            "id": 802, "name": "v1-fp8.safetensors", "sizeKB": 2,
                            "downloadUrl": "https://civitai.com/api/download/models/100?fileId=802",
                        },
                    ],
                    "downloadUrl": "https://civitai.com/api/download/models/100",
                },
            ],
        }

    def test_resolve_pinned_non_primary_file(self):
        with patch("urllib.request.urlopen", return_value=_mock_response(self._two_file_model())):
            info = CivitaiClient().resolve_download(12345, version_id=100, file_id=802)

        assert info.filename == "v1-fp8.safetensors"
        assert info.size_bytes == 2 * 1024
        assert info.url == "https://civitai.com/api/download/models/100?fileId=802"
        assert info.version_id == 100

    def test_resolve_file_without_version_finds_its_version(self):
        with patch("urllib.request.urlopen", return_value=_mock_response(self._two_file_model())):
            info = CivitaiClient().resolve_download(12345, file_id=802)

        assert info.version_id == 100
        assert info.filename == "v1-fp8.safetensors"

    def test_resolve_unknown_file_id_raises(self):
        with patch("urllib.request.urlopen", return_value=_mock_response(self._two_file_model())):
            with pytest.raises(ValueError, match="File 999 not found"):
                CivitaiClient().resolve_download(12345, version_id=100, file_id=999)

    def test_dl_air_with_file_id_downloads_that_file(self, tmp_path):
        runner = CliRunner()
        with patch(
            "urllib.request.urlopen", return_value=_mock_response(self._two_file_model())
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, dest, total_size, headers: dest.write_bytes(b"x") or True

            result = runner.invoke(
                app,
                ["civitai", "dl", "urn:air:flux1:lora:civitai:12345@100+802", "--output", str(tmp_path)],
                input="y\n",
            )

        assert result.exit_code == 0, result.output
        assert mock_dl.call_args[0][0] == "https://civitai.com/api/download/models/100?fileId=802"
        assert (tmp_path / "v1-fp8.safetensors").exists()


class TestDlApiKeyGuidance:
    """The key comes only from CIVITAI_API_KEY; --help and the failure
    message have to say so, or a login-gated download is a dead end."""

    def test_dl_help_names_the_env_var(self):
        result = CliRunner().invoke(app, ["civitai", "dl", "--help"])
        assert result.exit_code == 0
        assert "CIVITAI_API_KEY" in result.output

    def test_failed_download_without_key_points_at_env_var(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CIVITAI_API_KEY", raising=False)
        model = TestDlSidecar()._model_data()
        with patch("urllib.request.urlopen", return_value=_mock_response(model)), patch(
            "hfutils.commands.civitai.download_file", return_value=False
        ):
            result = CliRunner().invoke(
                app, ["civitai", "dl", "12345", "--output", str(tmp_path)], input="y\n"
            )

        assert result.exit_code != 0
        assert "CIVITAI_API_KEY" in result.output


class TestDownloadFilenameIsConfined:
    """files[].name is uploader-controlled. `output / name` with a name
    holding `..` or an absolute path writes outside --output (an absolute
    right-hand side replaces the left side of a Path join entirely)."""

    def _model_with_file_name(self, name: str) -> dict:
        return {
            "id": 1,
            "name": "M",
            "modelVersions": [
                {
                    "id": 2,
                    "name": "v",
                    "files": [{"id": 3, "name": name, "sizeKB": 1, "primary": True}],
                    "downloadUrl": "https://civitai.com/api/download/models/2",
                }
            ],
        }

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("../../.bashrc", ".bashrc"),
            ("/home/someone/.bashrc", ".bashrc"),
            ("sub/dir/model.safetensors", "model.safetensors"),
            ("..\\..\\model.safetensors", "model.safetensors"),
            ("model.safetensors", "model.safetensors"),
        ],
    )
    def test_filename_reduced_to_basename(self, name, expected):
        with patch("urllib.request.urlopen", return_value=_mock_response(self._model_with_file_name(name))):
            info = CivitaiClient().resolve_download(1)
        assert info.filename == expected

    @pytest.mark.parametrize("name", ["", ".", "..", "../", "a/..", "bad\x00name.safetensors"])
    def test_unusable_filename_raises(self, name):
        with patch("urllib.request.urlopen", return_value=_mock_response(self._model_with_file_name(name))):
            with pytest.raises(ValueError, match="unsafe file name"):
                CivitaiClient().resolve_download(1)

    def test_dl_writes_inside_output_dir(self, tmp_path):
        out = tmp_path / "out"
        with patch(
            "urllib.request.urlopen", return_value=_mock_response(self._model_with_file_name("../escaped.safetensors"))
        ), patch("hfutils.commands.civitai.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, dest, total_size, headers: dest.write_bytes(b"x") or True
            result = CliRunner().invoke(app, ["civitai", "dl", "1", "--output", str(out)], input="y\n")

        assert result.exit_code == 0, result.output
        assert (out / "escaped.safetensors").exists()
        assert not (tmp_path / "escaped.safetensors").exists()
