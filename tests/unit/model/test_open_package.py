# This file is a part of the `nequip` package. Please see LICENSE and README at the root for information on using it.
import torch

from nequip.model.saved_models import package


def test_open_package_without_torchscript(tmp_path, monkeypatch):
    """Packages with older e3nn versions can be opened without `torch.jit.script`, which PyTorch 2.16 removed."""
    path = tmp_path / "model.nequip.zip"
    with torch.package.PackageExporter(path) as exp:
        exp.save_source_string(
            "e3nn",
            "defaults = {}\nset_optimization_defaults = defaults.update\n",
            is_package=True,
        )
        exp.save_source_string(
            "e3nn.math",
            "import torch\n\n@torch.jit.script\ndef double(x):\n    return 2 * x\n",
        )
    monkeypatch.setattr(package, "_TORCH_GE_2_16", True)
    monkeypatch.delattr(torch.jit, "script", raising=False)

    imp = package._open_package(path)
    assert imp.import_module("e3nn.math").double(2) == 4
    # modules created after loading must not use TorchScript either
    assert imp.import_module("e3nn").defaults == {"jit_script_fx": False}
    assert not hasattr(torch.jit, "script")
