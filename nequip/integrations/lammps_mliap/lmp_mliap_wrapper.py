# This file is a part of the `nequip` package. Please see LICENSE and README at the root for information on using it.

import torch
import tempfile
import os
from pathlib import Path

from nequip.data import AtomicDataDict
from nequip.data.transforms.neighborlist import NeighborListPruneTransform
from nequip.nn import graph_model
from nequip.model.saved_models.load_utils import load_saved_model
from nequip.model.modify_utils import get_all_modifiers, modify
from nequip.model.utils import _EAGER_MODEL_KEY
from nequip.utils.global_state import set_global_state
from nequip.utils.compile import prepare_model_for_compile
from nequip.utils.versions import _TORCH_GE_2_6

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except ModuleNotFoundError:
    raise ImportError(
        "LAMMPS ML-IAP has to be installed in the Python environment for NequIP's ML-IAP integration. "
        "See https://nequip.readthedocs.io/en/latest/integrations/lammps/mliap.html for installation instructions."
    )

from typing import List, Optional


class NequIPLAMMPSMLIAPWrapper(MLIAPUnified):
    """LAMMPS-MLIAP interface for NequIP framework models."""

    model_bytes: bytes
    model_filename: str

    def __init__(
        self,
        model_path: str,
        model_key: str,
        modifiers: Optional[List[str]] = None,
        compile: bool = True,
        tf32: bool = False,
        **kwargs,
    ):
        # this is a white lie, unsure if strictly necessary, but just in case
        assert _TORCH_GE_2_6, (
            "PyTorch >= 2.6 required for NequIP's LAMMPS ML-IAP interface"
        )
        super().__init__()

        # read model file and store as bytes
        with open(model_path, "rb") as f:
            self.model_bytes = f.read()

        # store the original filename to preserve extension (just the filename, not full path)
        self.model_filename = Path(model_path).name

        self.model_key = model_key
        self.modifiers = [] if modifiers is None else modifiers
        self.compile = compile
        self.tf32 = tf32
        self.model = None
        self.eager_model = None
        self.has_ghost_exchange = False
        self.device = None
        self.nl_pruner = None

        # to placate the interface
        self.nparams = 1
        self.ndescriptors = 1

        # === set model-depnedent params ===
        set_global_state()
        model = self._load_model_from_bytes()
        self.rcutfac = 0.5 * float(model.metadata[graph_model.R_MAX_KEY])
        # TODO: we are assuming model type names are element names here
        # but this might not be true
        # but a fundamental change is required to be more flexible
        self.element_types = model.type_names.copy()

        # === sanity checks for UX ===
        available_modifiers = list(get_all_modifiers(model).keys())
        for modifier in self.modifiers:
            if modifier not in available_modifiers:
                raise ValueError(
                    f"Provided modifier `{modifier}` is not available in the model; only the following are available for the provided model: {available_modifiers}"
                )

    def _load_model_from_bytes(self):
        # load model from bytes by creating a temporary file.
        with tempfile.TemporaryDirectory() as tmpdir:
            # preserve the original filename and extension
            model_path = os.path.join(tmpdir, self.model_filename)
            with open(model_path, "wb") as f:
                f.write(self.model_bytes)

            model = load_saved_model(
                model_path,
                compile_mode=_EAGER_MODEL_KEY,
                model_key=self.model_key,
            )
        return model

    def _initialize_model(self, lmp_data) -> None:
        # initialize global state
        set_global_state(allow_tf32=self.tf32)
        # load eager model
        model = self._load_model_from_bytes()

        # apply LAMMPS MLIAP ghost exchange modifier if present
        available_modifiers = get_all_modifiers(model)
        _HAS_MLIAP_GHOST_EXCHANGE = (
            "enable_LAMMPSMLIAPGhostExchange" in available_modifiers
        )
        if _HAS_MLIAP_GHOST_EXCHANGE:
            model = modify(model, [{"modifier": "enable_LAMMPSMLIAPGhostExchange"}])
        self.has_ghost_exchange = _HAS_MLIAP_GHOST_EXCHANGE

        # make sure that derivative computation for forces, stresses is disabled
        # such that the model is an energy model so that we can rely on AOT Autograd for inference
        # since `torch.compile` can't handle `x.requires_grad_(True)`
        # we avoid using the `CompileGraphModel` because of potential batch dim issues, potential make_fx issues with the ghost exchange module, and because it was written specifically for train-time compile
        if "disable_ForceStressOutput" in available_modifiers:
            model = modify(model, [{"modifier": "disable_ForceStressOutput"}])
        else:
            if not hasattr(model, "model") or not hasattr(model.model, "func"):
                raise RuntimeError(
                    "LAMMPS MLIAP requires `disable_ForceStressOutput` or a model with `model.func` fallback."
                )
            model.model = model.model.func

        # NOTE: this is a hack/workaround because modifiers like NequIP-OEQ condition modification logic around whether `torch.compile` will be called
        # even though we load an eager model, we just set this attribute to True for the acceleration modifiers
        # and reset to False after modification
        model.is_compile_graph_model = True

        # apply other modifiers
        if self.modifiers:
            model = modify(
                model, [{"modifier": modifier} for modifier in self.modifiers]
            )

        model.is_compile_graph_model = False

        # set device and "compile" model
        # With non-kk mliap pair style, use this variable to send model evaluation to device.
        self.device = os.environ.get("NEQUIP_MLIAP_DEVICE") or (
            "cuda" if "kokkos" in lmp_data.__class__.__module__.lower() else "cpu"
        )
        model = prepare_model_for_compile(model, self.device)
        # the uncompiled model, for the tiny inputs of small processes (see `compute_forces`); it shares its parameters
        # with the compiled one
        self.eager_model = model

        if self.compile:
            # NOTE: it seems that we have to set `freezing` this way for constant folding
            # passing it through `torch.compile(... options={"freezing": True})` doesn't seem to work
            torch._inductor.config.freezing = 1
            self.model = torch.compile(
                model, dynamic=True, fullgraph=not _HAS_MLIAP_GHOST_EXCHANGE
            )
        else:
            self.model = model

        # instantiate pruning transform for per-edge-type cutoff pruning
        per_edge_type_cutoff = model.metadata.get("per_edge_type_cutoff", None)
        if per_edge_type_cutoff is not None:
            self.nl_pruner = NeighborListPruneTransform(
                r_max=float(model.metadata[graph_model.R_MAX_KEY]),
                per_edge_type_cutoff=per_edge_type_cutoff,
                type_names=model.type_names,
            )
            self.nl_pruner.to(self.device)
            # important to set to correct device (typically not needed for training context since data transforms are on CPU)

    def compute_forces(self, lmp_data):
        # === lazily load model ===
        if self.model is None:
            self._initialize_model(lmp_data)

        if lmp_data.nlocal == 0 and not self.has_ghost_exchange:
            # no owned atoms, nothing to compute; must set here or risk undefined values.
            lmp_data.energy = 0.0
            return

        # The LAMMPS arrays read below (rij, pair_i/pair_j) are produced by Kokkos
        # kernels on a different GPU stream than PyTorch. Without a sync here, the
        # `torch.as_tensor(...)` reads can race those Kokkos writes, giving stale
        # indices and an out-of-bounds GPU write during dynamics (non-deterministic;
        # `run 0` is fine; hidden by HIP/CUDA_LAUNCH_BLOCKING=1). The input-side sync
        # is sufficient. ~0.8% overhead on a GPU-bound workload.
        if self.device != "cpu":
            torch.cuda.synchronize()

        # === create input data ===

        # NOTE
        # This LAMMPS ML-IAP integration introduces a new dimension of having `num_local` vs `num_local + num_ghost` number of nodes.
        # There are three crucial dimensions to be aware of `num_edges`, `num_local`, `num_local + num_ghost`.
        # The following input tensors have the following shapes.
        # - `edge_vectors`: (num_edges, 3)
        # - `edge_idxs`: (2, num_edges)
        # - `atom_types`: (num_local + num_ghost)

        # This LAMMPS ML-IAP wrapper can handle output `atomic_energy` having either shape `num_local` or `num_local + num_ghost` based on the (uncompiled) size check.

        # Models can perform optimizations based on an understanding of when ghost atoms matter or not and are responsible for carefully handling internal shape logic.
        # Examples include:
        # - edge -> node scatter operations / nodewise operations (e.g. in `nequip/nn/interaction_block.py`)
        # - nodewise operations that involve `atom_types` (since `atom_types` is `num_local + num_ghost`), e.g. in `PerTypeScaleShift` and `ZBL`.

        npairs, ntotal = lmp_data.npairs, lmp_data.ntotal
        nequip_data_in = {
            AtomicDataDict.EDGE_VECTORS_KEY: self._lmp_array(
                lmp_data, "rij", torch.float64, (npairs, 3)
            ),
            AtomicDataDict.EDGE_INDEX_KEY: torch.vstack(
                [
                    self._lmp_array(lmp_data, "pair_i", torch.int64, (npairs,)),
                    self._lmp_array(lmp_data, "pair_j", torch.int64, (npairs,)),
                ],
            ),
            AtomicDataDict.ATOM_TYPE_KEY: self._lmp_array(
                lmp_data, "elems", torch.int64, (ntotal,)
            ),
            AtomicDataDict.LMP_MLIAP_DATA_KEY: lmp_data,
            AtomicDataDict.NUM_LOCAL_GHOST_NODES_KEY: torch.tensor(
                [lmp_data.nlocal, lmp_data.ntotal - lmp_data.nlocal], dtype=torch.int64
            ).to(self.device),
        }

        # === apply per-edge-type cutoff pruning if available ===
        if self.nl_pruner is not None:
            nequip_data_in = self.nl_pruner(nequip_data_in)

        # === run model ===
        # A process that owns atoms is always evaluated, whatever its pair count: under domain decomposition a process
        # may own a single atom, and its atoms may have one pair or none (a gas, a surface, many processes). With one
        # pair the model gives that pair's force, and with none the owned atoms' energies (an isolated atom's energy is
        # the model's, not zero); skipping them dropped both. `torch.compile(dynamic=True)` specializes sizes 0 and 1,
        # so the first such input would compile another graph (one per specialized size) in the middle of a run; these
        # inputs, which cost nothing to evaluate, run on the uncompiled model.
        num_edges = nequip_data_in[AtomicDataDict.EDGE_INDEX_KEY].size(1)
        tiny = lmp_data.nlocal <= 1 or num_edges <= 1
        if lmp_data.nlocal == 0:
            # Message passing (the only way here with no owned atoms): every ghost exchange in the model is a LAMMPS
            # forward communication with the neighboring processes, and its derivative in the force backward a reverse
            # one, so they wait for this process to take part. Evaluating the empty input posts the same exchanges in
            # the same order (the backward runs through the same graph, whatever the sizes); its outputs are empty.
            self._energy_and_edge_forces(self.eager_model, nequip_data_in)
            lmp_data.energy = 0.0
            return
        nequip_data_out, edge_forces = self._energy_and_edge_forces(
            self.eager_model if tiny else self.model, nequip_data_in
        )

        # === pass outputs to LAMMPS ===
        # handle ghosts
        nequip_atomic_energies = nequip_data_out[
            AtomicDataDict.PER_ATOM_ENERGY_KEY
        ].view(-1)

        # shape-dependent control flow, but should be outside of compiled model
        if nequip_atomic_energies.size(0) != lmp_data.nlocal:
            # per-atom quantities that come out of the model would be on `num_local + num_ghost`
            nequip_atomic_energies = torch.narrow(
                nequip_atomic_energies, 0, 0, lmp_data.nlocal
            )
            nequip_total_energy = torch.sum(nequip_atomic_energies)
        else:
            nequip_total_energy = nequip_data_out[AtomicDataDict.TOTAL_ENERGY_KEY]

        # update LAMMPS variables, both mliap and mliap/kk variants
        if hasattr(lmp_data, "update_pair_forces_gpu"):
            # Kokkos bridge: `eatoms` is a view to write in place, forces go in by data pointer
            # both handoffs cross the torch/Kokkos stream boundary by raw pointer: fence on each side, and once more
            # so the Kokkos force kernel is done before Python releases edge_forces to torch's allocator
            # (26_08_31_NequIPComm stream-race fix)
            if self.device != "cpu":
                torch.cuda.synchronize()
            lmp_eatoms = torch.as_tensor(lmp_data.eatoms)
            lmp_eatoms.copy_(nequip_atomic_energies.detach())
            lmp_data.energy = nequip_total_energy.detach()
            if self.device != "cpu":
                torch.cuda.synchronize()
            lmp_data.update_pair_forces_gpu(edge_forces.detach())
            if self.device != "cpu":
                torch.cuda.synchronize()
        else:
            # plain ML-IAP bridge: host float64 numpy in; `eatoms` is a write-only property that
            # raises when LAMMPS did not request per-atom energies this step
            try:
                lmp_data.eatoms = (
                    nequip_atomic_energies.detach().to("cpu", torch.float64).numpy()
                )
            except ValueError:
                pass
            lmp_data.energy = float(nequip_total_energy.detach())
            lmp_data.update_pair_forces(
                edge_forces.detach().to("cpu", torch.float64).contiguous().numpy()
            )

    def _lmp_array(self, lmp_data, name, dtype, shape):
        """The LAMMPS ML-IAP array `name` as a tensor of `shape` on the model's device. An array with no entries (the
        pair arrays of a process without pairs, the types of a process without atoms) is not read: Kokkos ML-IAP gives
        `None` for it when it was never allocated and raises (a zero-length Cython memory view) when it was."""
        if shape[0] == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        return torch.as_tensor(getattr(lmp_data, name), dtype=dtype).to(self.device)

    @staticmethod
    def _energy_and_edge_forces(model, nequip_data_in):
        """Run the model and the backward for the forces on the pair vectors."""
        # make sure edge vectors `requires_grad`
        edge_vectors = nequip_data_in[AtomicDataDict.EDGE_VECTORS_KEY]
        edge_vectors.requires_grad_(True)
        # run model and backwards for edge forces
        nequip_data_out = model(nequip_data_in)
        # correct sign convention for consistency with LAMMPS
        edge_forces = torch.autograd.grad(
            [nequip_data_out[AtomicDataDict.TOTAL_ENERGY_KEY].sum()],
            [edge_vectors],
            # with no pairs, nothing may connect the (empty) edge vectors to the energy; with pairs, an energy that does
            # not depend on them is an error, not zero forces
            allow_unused=edge_vectors.size(0) == 0,
        )[0]
        if edge_forces is None:
            edge_forces = torch.zeros_like(edge_vectors)
        return nequip_data_out, edge_forces

    def compute_descriptors(self, lmp_data):
        pass

    def compute_gradients(self, lmp_data):
        pass
