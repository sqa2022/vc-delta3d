"""Compare both copy paths on public PHercParis4 data. Pass --full for all of level 5."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import zarr
from zarr.storage import FsspecStore, LocalStore, WrapperStore
from vc_delta3d import Delta3D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from recompress_zarr import SOURCE_URL, copy_blocks


class CountReads(WrapperStore):
    def __init__(self, store):
        super().__init__(store)
        self.chunk_reads = 0
        self.prefix_listings = 0

    async def get(self, key, prototype, byte_range=None):
        if re.fullmatch(r"5/[0-9]+/[0-9]+/[0-9]+", key):
            self.chunk_reads += 1
        return await self._store.get(key, prototype, byte_range)

    async def list_prefix(self, prefix):
        self.prefix_listings += 1
        async for key in self._store.list_prefix(prefix):
            yield key


def run(output, sparse, full):
    remote = FsspecStore.from_url(SOURCE_URL, read_only=True, storage_options={"anon": True, "skip_instance_cache": True})
    counted = CountReads(remote)
    source = zarr.open_array(store=counted, path="5", mode="r", zarr_format=2)
    if not full:
        shape = (source.chunks[0], *source.shape[1:])
        source = zarr.Array(zarr.AsyncArray(replace(source.metadata, shape=shape), source.store_path))
    target = zarr.create_array(store=LocalStore(output), shape=source.shape, chunks=source.chunks,
                               dtype=source.dtype, fill_value=source.fill_value, zarr_format=2, compressors=Delta3D())
    seconds = copy_blocks(source, target, workers=6, fresh_target=sparse)
    # Read each local slab in C order to hash the full volume, including implicit fill.
    decoded = hashlib.sha256()
    for z in range(0, target.shape[0], target.chunks[0]):
        decoded.update(target[z:z + target.chunks[0], :, :].tobytes())
    objects = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in output.rglob("*") if p.is_file()}
    print(f"sparse={sparse} chunk reads={counted.chunk_reads} listings={counted.prefix_listings} "
          f"seconds={seconds:.2f} files={len(objects)} decoded SHA-256={decoded.hexdigest()}", flush=True)
    # The asynchronous S3 store owns the session on Zarr's event loop.
    from zarr.core.sync import sync
    sync(remote.fs._s3creator.__aexit__(None, None, None))
    return decoded.hexdigest(), objects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        sparse = run(Path(folder) / "sparse", True, args.full)
        dense = run(Path(folder) / "dense", False, args.full)
        if sparse != dense:
            raise SystemExit("Output mismatch")
        print("All stored objects and decoded bytes match.")
