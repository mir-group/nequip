import math

import torch

from nequip.data import AtomicDataDict
from ._ghost_exchange_base import GhostExchangeModule


# NOTE: can't use custom ops https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html#python-custom-ops-tutorial
# because of complications with `lmp_data` type and PyTorch custom ops registration system


def _fence_device(t: torch.Tensor) -> None:
    """Full-device fence around a raw-pointer handoff to/from LAMMPS-KOKKOS.

    Kokkos launches its kernels on its own HIP/CUDA stream while torch enqueues on the torch current stream, and the
    ML-IAP coupling passes bare data pointers across that boundary with no event or stream ordering. Unfenced, the
    exchange kernel can read the feature/gradient tensor before torch has written it, and torch can read the exchanged
    output before Kokkos has written it: nondeterministically corrupt forces once torch's caching allocator is warm.
    ``torch.cuda.synchronize`` is a whole-device sync, so it drains both runtimes' streams. A few microseconds per call.
    (Ported from the 26_08_31_NequIPComm fix, without its packed-comm paths.)
    """
    if t.is_cuda:
        torch.cuda.synchronize(t.device)


class LAMMPSMLIAPGhostExchangeOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        node_features, lmp_data = args
        original_shape = node_features.shape
        # the width per atom from the feature shape, not `-1`: a process with no atoms (no owned atoms, no ghosts) still
        # takes part in the exchange (its neighbors wait for it), with zero rows, where `-1` is ambiguous
        width = math.prod(node_features.shape[1:])
        node_features_flat = node_features.view(node_features.size(0), width)
        out_flat = torch.empty_like(node_features_flat)
        _fence_device(node_features_flat)  # torch writes visible to Kokkos
        lmp_data.forward_exchange(node_features_flat, out_flat, out_flat.size(-1))
        _fence_device(out_flat)  # Kokkos writes visible to torch

        # save for backward
        ctx.original_shape = original_shape
        ctx.lmp_data = lmp_data

        return out_flat.view(original_shape)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output_flat = grad_output.view(
            grad_output.size(0), math.prod(grad_output.shape[1:])
        )
        gout_flat = torch.empty_like(grad_output_flat)
        _fence_device(grad_output_flat)  # autograd-engine writes visible to Kokkos
        ctx.lmp_data.reverse_exchange(grad_output_flat, gout_flat, gout_flat.size(-1))
        _fence_device(gout_flat)  # Kokkos writes visible to torch
        return gout_flat.view(ctx.original_shape), None


class LAMMPSMLIAPGhostExchangeModule(GhostExchangeModule):
    """LAMMPS ML-IAP ghost atom exchange module."""

    # Opaque to torch.compile: dynamo traces through the autograd.Function and drops or reorders the
    # torch.cuda.synchronize() fences (not tensor ops), which brings the torch/Kokkos stream race back under
    # compilation (26_08_31_NequIPComm: nondeterministic max |dF| up to 47 eV/A compiled). The exchange is already a
    # whole-device sync point, so the graph break costs no fusion; the ML-IAP wrapper compiles with fullgraph=False
    # whenever this module is present.
    @torch.compiler.disable
    def forward(
        self, data: AtomicDataDict.Type, ghost_included=False
    ) -> AtomicDataDict.Type:
        assert AtomicDataDict.LMP_MLIAP_DATA_KEY in data, (
            "`LAMMPSMLIAPGhostExchangeModule` shouldn't be used if LAMMPS ML-IAP data is not provided as input."
        )

        node_features = data[self.field]
        lmp_data = data[AtomicDataDict.LMP_MLIAP_DATA_KEY]

        if ghost_included:
            local_node_features = torch.narrow(node_features, 0, 0, lmp_data.nlocal)
        else:
            local_node_features = node_features
        num_ghost_atoms = lmp_data.ntotal - lmp_data.nlocal
        ghost_zeros = torch.zeros(
            (num_ghost_atoms,) + node_features.shape[1:],
            dtype=node_features.dtype,
            device=node_features.device,
        )

        prepared_node_features = torch.cat((local_node_features, ghost_zeros), dim=0)

        # perform LAMMPS exchange
        data[self.field] = LAMMPSMLIAPGhostExchangeOp.apply(
            prepared_node_features, lmp_data
        )
        return data
