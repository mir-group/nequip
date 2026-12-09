# This file is a part of the `nequip` package. Please see LICENSE and README at the root for information on using it.
import torch
import io
import json
import os
import zipfile

from .. import AtomicDataDict
from .base_datasets import AtomicDataset
import lmdb
import pickle
import copy
import numpy as np
from dataclasses import dataclass

from functools import cached_property
from typing import (
    Iterable,
    List,
    Callable,
    Union,
    Dict,
    Any,
    Optional,
    Final,
)


NUM_ATOMS_METADATA_KEY: Final[str] = "num_atoms_per_entry"
NUM_EDGES_METADATA_KEY: Final[str] = "num_edges_per_entry"
NUM_FRAMES_METADATA_KEY: Final[str] = "num_frames"
_MIGRATION_HINT: Final[str] = (
    "If this is a trusted legacy pickle-serialized LMDB dataset, convert it first "
    "with `NequIPLMDBDataset.migrate_from_pickle(...)`."
)


def _json_default(obj: Any) -> Any:
    """Convert numpy and PyTorch objects in LMDB metadata to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _serialize_metadata(metadata: Dict[str, Any]) -> bytes:
    """Serialize LMDB metadata dictionary as compact UTF-8 JSON bytes."""
    return json.dumps(
        metadata,
        default=_json_default,
        separators=(",", ":"),
    ).encode("utf-8")


def _deserialize_metadata(raw: bytes) -> Dict[str, Any]:
    """Safely deserialize LMDB metadata from UTF-8 JSON bytes."""
    try:
        metadata = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(
            "Failed to decode LMDB __metadata__ as JSON. "
            "Pickle-serialized LMDB metadata is rejected for security reasons (CWE-502). "
            + _MIGRATION_HINT
        ) from e
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Expected LMDB __metadata__ to be a JSON object (dict), got {type(metadata).__name__}."
        )
    return metadata


def _maybe_asarray(value: Any) -> Any:
    """Convert JSON list metadata entries back to NumPy arrays when rectangular."""
    if isinstance(value, list):
        try:
            return np.asarray(value)
        except ValueError:
            return value
    return value


def _serialize_entry(
    data: AtomicDataDict.Type, buf: Optional[io.BytesIO] = None
) -> bytes:
    """Serialize a single LMDB AtomicDataDict entry using ``torch.save``."""
    if buf is None:
        buf = io.BytesIO()
    else:
        buf.seek(0)
        buf.truncate(0)
    torch.save(data, buf)
    return buf.getvalue()


def _deserialize_entry(raw: bytes) -> AtomicDataDict.Type:
    """Safely deserialize a single LMDB entry using ``torch.load(..., weights_only=True)``."""
    try:
        loaded_data = torch.load(
            io.BytesIO(raw),
            map_location="cpu",
            weights_only=True,
        )
    except (
        pickle.UnpicklingError,
        RuntimeError,
        EOFError,
        ValueError,
        zipfile.BadZipFile,
    ) as e:
        raise RuntimeError(
            "Failed to safely load LMDB entry with `weights_only=True`. "
            + _MIGRATION_HINT
        ) from e
    if not isinstance(loaded_data, dict):
        raise ValueError(
            f"Expected LMDB entry to be a dict, got {type(loaded_data).__name__}."
        )
    return loaded_data


@dataclass(frozen=True)
class LMDBMetadataSpec:
    """
    Describes one metadata column in the LMDB database.

    - name: Key metadata is stored under in LMDB
    - extractor: Function that extracts metadata from AtomicDataDict
    - reducer: Function to combine metadata from each datapoint file
    - initial: Initial value passed to the reducer function
    """

    name: str
    extractor: Callable[[AtomicDataDict.Type], Any]
    reducer: Callable[[Any, Any], Any]
    initial: Any


# Default metadata specifications for LMDB datasets.
_BASE_METADATA: Final[List[LMDBMetadataSpec]] = [
    LMDBMetadataSpec(
        name=NUM_ATOMS_METADATA_KEY,
        extractor=AtomicDataDict.num_nodes,
        reducer=lambda acc, x: (
            acc.append(x) or acc
        ),  # Quicker than lambda acc, x: acc + [x]
        initial=[],
    ),
    LMDBMetadataSpec(
        name=NUM_EDGES_METADATA_KEY,
        extractor=lambda x: (
            AtomicDataDict.num_edges(x) if AtomicDataDict.EDGE_INDEX_KEY in x else None
        ),
        reducer=lambda acc, x: (
            acc.append(x) or acc
        ),  # Quicker than lambda acc, x: acc + [x]
        initial=[],
    ),
    LMDBMetadataSpec(
        name=NUM_FRAMES_METADATA_KEY,
        extractor=AtomicDataDict.num_frames,
        reducer=lambda acc, x: acc + x,
        initial=0,
    ),
]


class NequIPLMDBDataset(AtomicDataset):
    """:class:`~nequip.data.dataset.AtomicDataset` for `LMDB <https://lmdb.readthedocs.io/en/release/>`_ data.

    The ``NequIPLMDBDataset`` is the recommended solution for managing large datasets within the NequIP software ecosystem. One can convert existing datasets into LMDB formated data with helper functions from this class.

    As a ``Dataset`` object, this class assumes each entry in the LMDB data is a NequIP ``AtomicDataDict``.

    Args:
        file_path (str): path to LMDB file
        transforms (List[Callable]): list of data transforms
        exclude_keys (List[str]): list of data keys to ignore
    """

    def __init__(
        self,
        file_path: str,
        transforms: List[Callable] = [],
        exclude_keys: List[str] = [],
    ):
        super().__init__(transforms=transforms)
        self.file_path = file_path
        self.exclude_keys = exclude_keys

        # lazy initialization: don't open LMDB environment until needed
        # this prevents sharing file descriptors/memory maps across forked processes
        self._env = None
        self._owner_pid = None

        # compute length with temporary environment that's immediately closed
        # this must happen before DataLoader fork to provide __len__()
        self._length = self._get_length()

    def __len__(self):
        return self._length

    def __getstate__(self):
        # clear environment and pid during pickling
        # forces re-initialization in unpickled/forked processes
        state = self.__dict__.copy()
        state["_env"] = None
        state["_owner_pid"] = None
        return state

    def __del__(self):
        # close LMDB environment if owned by current process
        if self._env is not None and self._owner_pid == os.getpid():
            self._env.close()

    def _get_env(self):
        # lazily open LMDB environment, reopening if process changed (after fork)
        current_pid = os.getpid()

        if self._env is None or self._owner_pid != current_pid:
            if self._env is not None:
                self._env.close()

            self._env = lmdb.open(
                self.file_path,
                readonly=True,  # dataset is read-only
                lock=False,  # no write contention, faster for read-only
                readahead=False,  # better performance for random access patterns
                subdir=False,  # file_path is a file, not a directory
                max_readers=2048,  # default 126 exhausted with multiple workers
            )
            self._owner_pid = current_pid

        return self._env

    def _get_length(self):
        # open temporary environment to get dataset length, then close immediately
        # must close before DataLoader fork to avoid sharing file descriptors
        env = lmdb.open(
            self.file_path,
            readonly=True,
            lock=False,
            readahead=False,
            subdir=False,
            max_readers=2048,
        )
        try:
            with env.begin() as txn:
                # try to get length from metadata
                raw = txn.get(b"__metadata__")
                if raw is not None:
                    metadata = _deserialize_metadata(raw)
                    length = metadata.get(NUM_FRAMES_METADATA_KEY)
                    if length is not None:
                        if (
                            isinstance(length, bool)
                            or not isinstance(length, int)
                            or length < 0
                        ):
                            raise ValueError(
                                f"Invalid `{NUM_FRAMES_METADATA_KEY}` in LMDB metadata: {length!r}"
                            )
                        return length
                # fallback to stat()['entries'] for backwards compatibility
                return txn.stat()["entries"]
        finally:
            env.close()

    def _get_data_list(
        self,
        indices: Union[List[int], torch.Tensor, slice],
    ) -> List[AtomicDataDict.Type]:
        if isinstance(indices, slice):
            indices = list(range(*indices.indices(self.num_frames)))

        data_list = []
        with self._get_env().begin() as txn:
            for idx in indices:
                data = txn.get(f"{idx}".encode("ascii"))
                if data is None:
                    raise IndexError(f"Index {idx} is out of bounds for LMDB dataset.")
                loaded_data = _deserialize_entry(data)
                data_list.append(
                    loaded_data
                    if not self.exclude_keys
                    else {
                        k: v
                        for k, v in loaded_data.items()
                        if k not in self.exclude_keys
                    }
                )
        return data_list

    @classmethod
    def save_from_iterator(
        cls,
        file_path: str,
        iterator: Iterable[AtomicDataDict.Type],
        map_size: int = 53687091200,  # 50 Gb
        write_frequency: int = 1000,
        extra_metadata: List[LMDBMetadataSpec] = [],
    ) -> None:
        """Uses an iterator of ``AtomicDataDict`` objects to construct an LMDB dataset.

        Args:
            file_path (str): path to save the LMDB data
            iterator (Iterable): iterator of atomic data dicts
            map_size (int): maximum size the database may grow to in bytes (defaults to 50 Gb); note that an exception will be raised if database grows larger than map_size
            write_frequency (int): frequency of writing (defaults to 1000). Larger is faster.
            extra_metadata (List[LMDBMetadataSpec]): optional list of extra metadata specifications - beyond _BASE_METADATA - to be written to the database. Defaults to an empty list.
        """
        db = lmdb.open(
            file_path,
            map_size=map_size,
            # not subdirectory but filename prefix
            subdir=False,
            # no zero-initialization of buffers prior to writing them to disk
            meminit=False,
            writemap=True,
            sync=True,
            lock=True,
        )

        def _write_metadata(metadata_acc, txn):
            txn.put(b"__metadata__", _serialize_metadata(metadata_acc))

        # Always write base metadata
        metadata_to_write = _BASE_METADATA + copy.deepcopy(extra_metadata)

        metadata_acc = {
            spec.name: copy.deepcopy(spec.initial) for spec in metadata_to_write
        }
        buf = io.BytesIO()
        try:
            txn = db.begin(write=True)
            for idx, data in enumerate(iterator):
                txn.put(f"{idx}".encode("ascii"), _serialize_entry(data, buf))
                # Extract metadata and accumulate it
                for spec in metadata_to_write:
                    extracted = spec.extractor(data)
                    metadata_acc[spec.name] = spec.reducer(
                        metadata_acc[spec.name], extracted
                    )
                # commit at each interval
                if idx % write_frequency == 0:
                    _write_metadata(metadata_acc, txn)
                    txn.commit()
                    txn = db.begin(write=True)
            _write_metadata(metadata_acc, txn)
            txn.commit()
        except BaseException:
            txn.abort()
            raise
        finally:
            db.sync()
            db.close()

    @classmethod
    def migrate_from_pickle(
        cls,
        source_path: str,
        target_path: str,
        map_size: int = 53687091200,  # 50 Gb
        write_frequency: int = 1000,
        overwrite: bool = False,
    ) -> None:
        """Convert a trusted legacy pickle-serialized LMDB dataset to the safe format.

        .. warning::
            This method calls ``pickle.loads`` on records in ``source_path`` and can
            execute arbitrary code if ``source_path`` is untrusted. Only run it on
            LMDB datasets that you created or explicitly trust.

        Args:
            source_path (str): path to the legacy pickle-serialized LMDB file
            target_path (str): path to save the migrated LMDB file
            map_size (int): maximum size the target database may grow to in bytes (defaults to 50 Gb)
            write_frequency (int): frequency of committing transactions during migration (defaults to 1000)
            overwrite (bool): whether to overwrite ``target_path`` if it already exists
        """
        if os.path.abspath(source_path) == os.path.abspath(target_path):
            raise ValueError("source_path and target_path must be different.")
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source LMDB file not found: {source_path}")
        if os.path.exists(target_path):
            if not overwrite:
                raise FileExistsError(
                    f"Target LMDB file already exists: {target_path}. Pass overwrite=True to replace it."
                )
            os.remove(target_path)
            lock_path = f"{target_path}-lock"
            if os.path.exists(lock_path):
                os.remove(lock_path)

        src_env = lmdb.open(
            source_path,
            readonly=True,
            lock=False,
            readahead=False,
            subdir=False,
            max_readers=2048,
        )
        dst_env = None
        buf = io.BytesIO()
        dst_txn = None
        try:
            dst_env = lmdb.open(
                target_path,
                map_size=map_size,
                subdir=False,
                meminit=False,
                writemap=True,
                sync=True,
                lock=True,
            )
            with src_env.begin() as src_txn:
                dst_txn = dst_env.begin(write=True)
                for idx, (key, value) in enumerate(src_txn.cursor(), start=1):
                    if key == b"__metadata__":
                        metadata = pickle.loads(value)
                        if not isinstance(metadata, dict):
                            raise ValueError(
                                f"Expected legacy LMDB __metadata__ to be a dict, got {type(metadata).__name__}."
                            )
                        dst_txn.put(key, _serialize_metadata(metadata))
                    else:
                        entry = pickle.loads(value)
                        if not isinstance(entry, dict):
                            raise ValueError(
                                f"Expected legacy LMDB entry {key!r} to be a dict, got {type(entry).__name__}."
                            )
                        dst_txn.put(key, _serialize_entry(entry, buf))
                    if idx % write_frequency == 0:
                        txn_to_commit = dst_txn
                        dst_txn = None
                        txn_to_commit.commit()
                        dst_txn = dst_env.begin(write=True)
                txn_to_commit = dst_txn
                dst_txn = None
                txn_to_commit.commit()
        except BaseException:
            if dst_txn is not None:
                dst_txn.abort()
            raise
        finally:
            src_env.close()
            if dst_env is not None:
                dst_env.sync()
                dst_env.close()

    @cached_property
    def _metadata(self) -> Dict[str, Any]:
        """
        Load dataset's "__metadata__" key.
        """
        with self._get_env().begin() as txn:
            raw = txn.get(b"__metadata__")
        if raw is None:
            return {}  # no metadata

        metadata = _deserialize_metadata(raw)
        return {k: _maybe_asarray(v) for k, v in metadata.items()}

    def get_metadata(self, attr: str, idx: Optional[Union[int, List[int]]] = None):
        if attr in self._metadata:
            metadata_attr = self._metadata[attr]
            if idx is None:
                return metadata_attr
            if isinstance(idx, list):
                return [metadata_attr[_idx] for _idx in idx]
            return metadata_attr[idx]
        return None
