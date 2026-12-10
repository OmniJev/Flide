"""On a system with no GPU path for the device asked (CUDA on macOS, Windows outside WSL2) the command line says so before it
downloads or reads a model, and the message names what runs; a Mac with Apple silicon defaults to MLX (no GPU needed)."""
import sys

import pytest

from flide.runtime import engine, env


def test_macos_is_told_apart(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="macOS has no CUDA"):
        env.check_platform()
    with pytest.raises(RuntimeError, match="--device mlx"):
        env.check_cuda()


def test_windows_is_sent_to_wsl2(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="inside WSL2"):
        env.check_platform()


def test_linux_passes_the_platform_check(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    env.check_platform()


@pytest.mark.parametrize("command", [["serve", "--model", "Org/Model", "--device", "cuda:0"],
                                     ["run", "--model", "Org/Model", "--rows", "rows.jsonl", "--out", "out.jsonl",
                                      "--device", "cuda:0"]])
def test_the_cli_stops_before_the_model_is_fetched(monkeypatch, capsys, command):
    """CUDA asked for on macOS (on a Mac with Apple silicon the default device is MLX, which runs)."""
    from flide import cli

    monkeypatch.setattr(sys, "platform", "darwin")

    def fetch(name):
        raise AssertionError(f"{name} fetched before the platform check")

    monkeypatch.setattr(engine, "resolve_model", fetch)
    with pytest.raises(SystemExit) as e:
        cli.main(command)
    assert e.value.code == 1
    assert "macOS has no CUDA" in capsys.readouterr().err


def test_a_mac_with_apple_silicon_defaults_to_mlx(monkeypatch):
    import platform

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert env.default_device() == "mlx"
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert env.default_device() == "cuda:0"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert env.default_device() == "cuda:0"


def test_an_intel_mac_is_told_on_mlx(monkeypatch):
    import platform

    from flide import apple

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="Apple silicon"):
        apple.check()


@pytest.mark.parametrize("hip", [None, "rocm"])
def test_device_masks_follow_the_variable_the_runtime_reads(monkeypatch, hip):
    """On ROCm a set HIP_VISIBLE_DEVICES is the list the runtime takes (in place of CUDA_VISIBLE_DEVICES), so the GPUs
    `--gpus` and `--replicas` count come from it and each child gets both set to its own GPUs; on CUDA it is not read."""
    import torch

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    if hip:
        assert env.visible_devices() == ["2", "3"]
        assert env.device_mask("3") == {"CUDA_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "3"}
    else:
        assert env.visible_devices() == ["0", "1", "2", "3"]
        assert env.device_mask("3") == {"CUDA_VISIBLE_DEVICES": "3"}
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert env.visible_devices() == ["0", "1", "2", "3"]
    assert env.device_mask("1") == {"CUDA_VISIBLE_DEVICES": "1"}
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert env.visible_devices() is None

# SPDX-License-Identifier: Apache-2.0
