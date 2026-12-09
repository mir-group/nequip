import io
import json
import lmdb
import torch
import pickle
import pytest
import numpy as np
from nequip.data.dataset import NequIPLMDBDataset
from nequip.data.dataset.lmdb_dataset import LMDBMetadataSpec


def make_atomic_data(i: int) -> dict:
    # Minimal AtomicDataDict with only 'pos' field
    return {"pos": torch.tensor([[float(i), float(i), float(i)]], dtype=torch.float)}


def test_save_load_and_metadata(tmp_path):
    # Number of entries
    n = 10
    # Create an iterator of AtomicDataDicts
    iterator = (make_atomic_data(i) for i in range(n))

    # Define LMDB file path
    lmdb_path = str(tmp_path / "test_data.lmdb")

    # Save the iterator to LMDB (with metadata support)
    NequIPLMDBDataset.save_from_iterator(
        file_path=lmdb_path,
        iterator=iterator,
        map_size=10_000_000,  # 10 MB
        write_frequency=2,  # commit every 2 items
    )

    # Load the dataset
    ds = NequIPLMDBDataset(file_path=lmdb_path)

    # Basic data checks
    assert len(ds) == n
    for i in range(n):
        data = ds[i]
        assert "pos" in data
        expected = torch.tensor([[float(i), float(i), float(i)]], dtype=torch.float)
        assert torch.equal(data["pos"], expected)

    # Metadata checks
    # num_frames should equal total number of entries
    assert ds.get_metadata("num_frames") == n

    # num_atoms_per_entry should be a list of length n, each entry = 1
    num_atoms_list = ds.get_metadata("num_atoms_per_entry")
    assert isinstance(num_atoms_list, np.ndarray)
    assert len(num_atoms_list) == n
    assert all(x == 1 for x in num_atoms_list)

    # Individual metadata element access
    assert ds.get_metadata("num_atoms_per_entry", 0) == 1
    assert ds.get_metadata("num_atoms_per_entry", [2, 4, 6]) == [1, 1, 1]

    # Non-existent metadata returns None
    assert ds.get_metadata("does_not_exist") is None
    assert ds.get_metadata("does_not_exist", 0) is None

    # Out-of-bounds indexing should raise IndexError
    with pytest.raises(IndexError):
        _ = ds[n]
    with pytest.raises(IndexError):
        ds._get_data_list([n])


# To ensure old LMDB files without metadata still work
def test_lmdb_without_metadata(tmp_path):
    # Define LMDB file path
    lmdb_path = str(tmp_path / "test_data.lmdb")

    # Number of entries
    n = 5

    # Manually create an LMDB with no "__metadata__" key
    db = lmdb.open(
        lmdb_path, map_size=1_000_000, subdir=False, meminit=False, writemap=True
    )
    txn = db.begin(write=True)
    for i in range(n):
        # reuse the same minimal AtomicDataDict
        data = make_atomic_data(i)
        buf = io.BytesIO()
        torch.save(data, buf)
        txn.put(f"{i}".encode("ascii"), buf.getvalue())
    txn.commit()
    db.sync()
    db.close()

    # Load with our dataset class
    ds = NequIPLMDBDataset(file_path=lmdb_path)

    # It should fall back to stat()['entries'] and ignore metadata
    assert len(ds) == n

    # Metadata queries must return None
    assert ds.get_metadata("num_frames") is None
    assert ds.get_metadata("num_atoms_per_entry") is None

    # Data still loads correctly
    for i in range(n):
        pos = ds[i]["pos"]
        expected = torch.tensor([[float(i), float(i), float(i)]])
        assert torch.equal(pos, expected)

    # Out‐of‐bounds still raises
    with pytest.raises(IndexError):
        _ = ds[n]


class _ExploitGadget:
    """Pickle gadget that creates a marker file if deserialized unsafely."""

    def __init__(self, marker_path: str):
        self.marker_path = marker_path

    def __reduce__(self):
        return (
            exec,
            (f"open({self.marker_path!r}, 'w').write('pwned')",),
        )


def test_lmdb_rejects_pickled_metadata_gadget(tmp_path):
    lmdb_path = str(tmp_path / "evil_meta.lmdb")
    marker_path = tmp_path / "pwned_meta.txt"

    env = lmdb.open(lmdb_path, subdir=False, map_size=1_000_000)
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", pickle.dumps(_ExploitGadget(str(marker_path))))
    env.close()

    with pytest.raises(ValueError, match="JSON"):
        NequIPLMDBDataset(file_path=lmdb_path)
    assert not marker_path.exists()


@pytest.mark.parametrize("use_torch_save", [False, True])
def test_lmdb_rejects_pickled_entry_gadget(tmp_path, use_torch_save):
    lmdb_path = str(tmp_path / "evil_entry.lmdb")
    marker_path = tmp_path / "pwned_entry.txt"
    gadget = _ExploitGadget(str(marker_path))

    if use_torch_save:
        buf = io.BytesIO()
        torch.save(gadget, buf)
        entry_bytes = buf.getvalue()
    else:
        entry_bytes = pickle.dumps(gadget, protocol=-1)

    env = lmdb.open(lmdb_path, subdir=False, map_size=1_000_000)
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", json.dumps({"num_frames": 1}).encode("utf-8"))
        txn.put(b"0", entry_bytes)
    env.close()

    ds = NequIPLMDBDataset(file_path=lmdb_path)
    assert len(ds) == 1
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _ = ds[0]
    assert not marker_path.exists()


def test_lmdb_rejects_invalid_metadata_and_entry_types(tmp_path):
    bad_meta_path = str(tmp_path / "bad_meta.lmdb")
    env = lmdb.open(bad_meta_path, subdir=False, map_size=1_000_000)
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", json.dumps([1, 2, 3]).encode("utf-8"))
    env.close()
    with pytest.raises(ValueError, match="dict"):
        NequIPLMDBDataset(file_path=bad_meta_path)

    for bad_num_frames in ["1", -1, True]:
        bad_len_path = str(tmp_path / f"bad_len_{type(bad_num_frames).__name__}.lmdb")
        env = lmdb.open(bad_len_path, subdir=False, map_size=1_000_000)
        with env.begin(write=True) as txn:
            txn.put(
                b"__metadata__",
                json.dumps({"num_frames": bad_num_frames}).encode("utf-8"),
            )
        env.close()
        with pytest.raises(ValueError, match="num_frames"):
            NequIPLMDBDataset(file_path=bad_len_path)

    bad_entry_path = str(tmp_path / "bad_entry.lmdb")
    env = lmdb.open(bad_entry_path, subdir=False, map_size=1_000_000)
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", json.dumps({"num_frames": 1}).encode("utf-8"))
        buf = io.BytesIO()
        torch.save([1, 2, 3], buf)
        txn.put(b"0", buf.getvalue())
    env.close()
    ds = NequIPLMDBDataset(file_path=bad_entry_path)
    with pytest.raises(ValueError, match="dict"):
        _ = ds[0]


def test_lmdb_extra_metadata(tmp_path):
    lmdb_path = str(tmp_path / "extra_meta.lmdb")
    n = 4
    extra_spec = LMDBMetadataSpec(
        name="first_x_coords",
        extractor=lambda d: float(d["pos"][0, 0].item()),
        reducer=lambda acc, x: acc.append(x) or acc,
        initial=[],
    )
    NequIPLMDBDataset.save_from_iterator(
        file_path=lmdb_path,
        iterator=(make_atomic_data(i) for i in range(n)),
        map_size=10_000_000,
        extra_metadata=[extra_spec],
    )
    ds = NequIPLMDBDataset(file_path=lmdb_path)
    coords = ds.get_metadata("first_x_coords")
    assert isinstance(coords, np.ndarray)
    assert np.allclose(coords, np.arange(n, dtype=float))


@pytest.mark.parametrize("with_metadata", [True, False])
def test_lmdb_migrate_from_pickle(tmp_path, with_metadata):
    legacy_path = str(tmp_path / "legacy.lmdb")
    migrated_path = str(tmp_path / "migrated.lmdb")
    n = 5

    db = lmdb.open(
        legacy_path, map_size=1_000_000, subdir=False, meminit=False, writemap=True
    )
    with db.begin(write=True) as txn:
        for i in range(n):
            txn.put(
                f"{i}".encode("ascii"),
                pickle.dumps(make_atomic_data(i), protocol=-1),
            )
        if with_metadata:
            legacy_meta = {
                "num_frames": n,
                "num_atoms_per_entry": np.ones(n, dtype=np.int64),
                "num_edges_per_entry": np.array([None] * n, dtype=object),
                "custom_label": "legacy_dataset",
            }
            txn.put(b"__metadata__", pickle.dumps(legacy_meta, protocol=-1))
    db.sync()
    db.close()

    if with_metadata:
        with pytest.raises(ValueError, match="migrate_from_pickle"):
            NequIPLMDBDataset(file_path=legacy_path)
    else:
        legacy_ds = NequIPLMDBDataset(file_path=legacy_path)
        with pytest.raises(RuntimeError, match="migrate_from_pickle"):
            _ = legacy_ds[0]
        del legacy_ds

    NequIPLMDBDataset.migrate_from_pickle(
        source_path=legacy_path,
        target_path=migrated_path,
        map_size=10_000_000,
        write_frequency=2,
    )

    with pytest.raises(ValueError, match="different"):
        NequIPLMDBDataset.migrate_from_pickle(legacy_path, legacy_path)
    with pytest.raises(FileExistsError):
        NequIPLMDBDataset.migrate_from_pickle(legacy_path, migrated_path)
    NequIPLMDBDataset.migrate_from_pickle(
        legacy_path, migrated_path, map_size=10_000_000, overwrite=True
    )

    ds = NequIPLMDBDataset(file_path=migrated_path)
    assert len(ds) == n
    for i in range(n):
        assert torch.equal(ds[i]["pos"], make_atomic_data(i)["pos"])

    if with_metadata:
        assert ds.get_metadata("num_frames") == n
        assert np.array_equal(
            ds.get_metadata("num_atoms_per_entry"), np.ones(n, dtype=np.int64)
        )
        assert ds.get_metadata("custom_label") == "legacy_dataset"
    else:
        assert ds.get_metadata("num_frames") is None
