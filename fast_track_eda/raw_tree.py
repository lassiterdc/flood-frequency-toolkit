"""Identity and digest receipts for the full local results trees (DR-32, table T24)."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import zarr

from .bundle import file_digest
from .ensemble_check import _ROLE_FIELDS, ROLES

HEAD_FAMILIES = ("tritonswmm", "swmm_only")
TIMESERIES_GROUP = "swmm_node/timeseries"
HEAD_ARRAYS = ("head", "node_id", "event_id", "elapsed_s")
IDENTITY_FIELDS = ("analysis_id", "hhemt_producing_sha", "hhemt_producing_version")
# T24, in the order the receipt writes them.
RECEIPT_FIELDS = (
    "role",
    "manifest_sha256",
    "source",
    "local_path",
    *IDENTITY_FIELDS,
    "rsync_verified",
    "digests",
    "head_difference",
    "written_at",
)
AVAILABLE = "available"
UNAVAILABLE_PREFIX = "unavailable:"
_BLOCK = 1 << 20


def array_dimensions(array: zarr.Array) -> tuple[str, ...]:
    """An array's dimension names from its metadata alone (zarr v3 names, else the xarray v2 attribute)."""
    names = getattr(array.metadata, "dimension_names", None)
    if names is None:
        names = array.attrs.get("_ARRAY_DIMENSIONS")
    return tuple(names) if names is not None else ()


def head_array_paths(tree: str | Path | None = None) -> tuple[str, ...]:
    """The arrays a combined receipt digests when head_difference reads "available" (DR-32, DR-46).

    With no tree, the landed eight: head, node_id, event_id and elapsed_s of both families. Given a tree, a
    family whose head event dimension is event_iloc (the shared-axis layout) also digests its event_iloc.
    """
    paths = []
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False) if tree is not None else None
    for family in HEAD_FAMILIES:
        group = f"{family}/{TIMESERIES_GROUP}"
        paths.extend(f"{group}/{name}" for name in HEAD_ARRAYS)
        if root is not None and f"{group}/head" in root:
            head = root[f"{group}/head"]
            if isinstance(head, zarr.Array) and array_dimensions(head)[:1] == ("event_iloc",):
                paths.append(f"{group}/event_iloc")
    return tuple(paths)


def array_digest(tree: str | Path, array_path: str) -> str:
    """sha256 over the sorted relative paths, sizes and bytes of every file under one array's directory."""
    directory = Path(tree) / array_path
    if not directory.is_dir():
        raise ValueError(f"{tree}: array {array_path} is absent")
    digest = hashlib.sha256()
    files = sorted((path.relative_to(directory).as_posix(), path) for path in directory.rglob("*") if path.is_file())
    for relative, path in files:
        size = path.stat().st_size
        digest.update(relative.encode("utf-8") + b"\0" + size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while block := stream.read(_BLOCK):
                digest.update(block)
    return digest.hexdigest()


def _role_fields(validation: str | Path, role: str) -> dict[str, str]:
    prefix = f"role: {role} | "
    lines = [line for line in Path(validation).read_text(encoding="utf-8").splitlines() if line.startswith(prefix)]
    if len(lines) != 1:
        raise ValueError(f"{validation}: expected one role line for {role!r}, found {len(lines)}")
    values = {}
    for field in lines[0].split(" | ")[1:]:
        name, separator, value = field.partition(": ")
        if not separator or name not in _ROLE_FIELDS or not value:
            raise ValueError(f"{validation}: malformed role field {field!r}")
        values[name] = value
    if set(values) != set(_ROLE_FIELDS):
        raise ValueError(f"{validation}: role {role} must carry {', '.join(_ROLE_FIELDS)}")
    return values


def _tree_identity(tree: str | Path) -> dict[str, str | None]:
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    return {field: root.attrs.get(field) for field in IDENTITY_FIELDS}


def _store(path: str | Path, data: dict) -> dict:
    data = data | {"written_at": datetime.now(UTC).isoformat(timespec="seconds")}
    ordered = {field: data[field] for field in RECEIPT_FIELDS if field in data}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return ordered


def _head_state_error(value) -> str | None:
    if value == AVAILABLE:
        return None
    if isinstance(value, str) and value.startswith(UNAVAILABLE_PREFIX) and value[len(UNAVAILABLE_PREFIX) :].strip():
        return None
    return f"head_difference {value!r} must be {AVAILABLE!r} or '{UNAVAILABLE_PREFIX} {{reason}}'"


def read_receipt(receipt: str | Path) -> dict:
    """Read one receipt and refuse a malformed one, naming the field."""
    try:
        data = json.loads(Path(receipt).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{receipt}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{receipt}: expected a mapping of receipt fields")
    required = set(RECEIPT_FIELDS) - {"head_difference"}
    if missing := sorted(required - data.keys()):
        raise ValueError(f"{receipt}: {missing[0]}: missing field")
    if data["role"] not in ROLES:
        raise ValueError(f"{receipt}: role: unknown role {data['role']!r}")
    if not isinstance(data["digests"], dict):
        raise ValueError(f"{receipt}: digests: expected a mapping of array path to sha256")
    if data["rsync_verified"] != "":
        raise ValueError(f"{receipt}: rsync_verified: the rsync --checksum --dry-run output must be empty")
    if "head_difference" in data:
        if data["role"] != "combined":
            raise ValueError(f"{receipt}: head_difference: only the combined role carries it")
        if (problem := _head_state_error(data["head_difference"])) is not None:
            raise ValueError(f"{receipt}: {problem}")
    return data


def write_receipt(
    role: str,
    tree: str | Path,
    manifest: str | Path,
    validation: str | Path,
    rsync_itemize: str | Path,
    out: str | Path,
) -> dict:
    """Write the identity receipt, which needs no consumed array (DR-32 step 1)."""
    if role not in ROLES:
        raise ValueError(f"role: expected one of {ROLES}, got {role!r}")
    line = _role_fields(validation, role)
    manifest_sha256 = file_digest(Path(manifest))
    if manifest_sha256 != line["manifest_sha256"]:
        raise ValueError(f"{manifest}: manifest_sha256 {manifest_sha256} differs from the {role} role line")
    identity = _tree_identity(tree)
    for field in IDENTITY_FIELDS:
        if identity[field] != line[field]:
            raise ValueError(f"{tree}: {field} {identity[field]!r} differs from the {role} role line {line[field]!r}")
    rsync = Path(rsync_itemize).read_text(encoding="utf-8").strip()
    if rsync:
        raise ValueError(f"{rsync_itemize}: rsync --checksum --dry-run reports differences: {rsync.splitlines()[0]!r}")
    return _store(
        out,
        {
            "role": role,
            "manifest_sha256": manifest_sha256,
            "source": line["source"],
            "local_path": str(Path(tree).resolve()),
            **{field: line[field] for field in IDENTITY_FIELDS},
            "rsync_verified": "",
            "digests": {},
        },
    )


def check_receipt(
    receipt: str | Path, tree: str | Path, *, digest: bool = False, validation: str | Path | None = None
) -> dict:
    """Refuse a tree that no longer matches its receipt; a mismatch raises ValueError naming the field.

    Identity is always checked. With validation, the receipt is also checked against that file's role line.
    With digest, a combined receipt must carry the head digests of every required array when head_difference
    is "available" and none when it is "unavailable: {reason}"; every recorded digest is recomputed.
    """
    data = read_receipt(receipt)
    if validation is not None:
        line = _role_fields(validation, data["role"])
        for field in (*_ROLE_FIELDS[:2], *IDENTITY_FIELDS):
            if data[field] != line[field]:
                raise ValueError(f"{receipt}: {field} {data[field]!r} differs from the role line {line[field]!r}")
    identity = _tree_identity(tree)
    for field in IDENTITY_FIELDS:
        if identity[field] != data[field]:
            raise ValueError(f"{tree}: {field} {identity[field]!r} differs from the receipt {data[field]!r}")
    if digest:
        digests = data["digests"]
        if data["role"] == "combined":
            head = data.get("head_difference")
            if head is None:
                raise ValueError(f"{receipt}: head_difference is undecided; run bottleneck --check-heads first")
            if head == AVAILABLE:
                if missing := sorted(set(head_array_paths(tree)) - digests.keys()):
                    raise ValueError(f"{receipt}: digests: missing {missing}")
            elif digests:
                raise ValueError(f"{receipt}: digests: present while head_difference is {head!r}")
        elif digests:
            raise ValueError(f"{receipt}: digests: only the combined role carries them")
        for array_path, expected in digests.items():
            if array_digest(tree, array_path) != expected:
                raise ValueError(f"{tree}: digests.{array_path} differs from the receipt")
    return data


def record_head_difference(receipt: str | Path, value: str) -> dict:
    """Record the head check's outcome (DR-32 step 2); earlier digests no longer describe a decided state."""
    data = read_receipt(receipt)
    if data["role"] != "combined":
        raise ValueError(f"{receipt}: head_difference: only the combined role carries it")
    if (problem := _head_state_error(value)) is not None:
        raise ValueError(f"{receipt}: {problem}")
    return _store(receipt, data | {"head_difference": value, "digests": {}})


def add_digests(receipt: str | Path, tree: str | Path, arrays: list[str]) -> dict:
    """Record the digests of the named arrays (DR-32 step 3), only when head_difference reads "available"."""
    data = check_receipt(receipt, tree)
    if data["role"] != "combined" or data.get("head_difference") != AVAILABLE:
        raise ValueError(f"{receipt}: head_difference: add digests only when it reads {AVAILABLE!r}")
    digests = dict(data["digests"])
    for array in arrays:
        path = PurePosixPath(array)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"{array!r}: expected an array path relative to the tree")
        digests[path.as_posix()] = array_digest(tree, path.as_posix())
    return _store(receipt, data | {"digests": digests})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-receipt", nargs=2, metavar=("ROLE", "TREE"))
    mode.add_argument("--add-digests", nargs="+", metavar="RECEIPT TREE ARRAY")
    mode.add_argument("--check-receipt", nargs=2, metavar=("RECEIPT", "TREE"))
    parser.add_argument("--manifest", metavar="M")
    parser.add_argument("--validation", metavar="V")
    parser.add_argument("--rsync-itemize", metavar="FILE")
    parser.add_argument("--out", metavar="PATH")
    parser.add_argument("--digest", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.write_receipt is not None:
            options = {
                "--manifest": args.manifest,
                "--validation": args.validation,
                "--rsync-itemize": args.rsync_itemize,
                "--out": args.out,
            }
            if missing := [name for name, value in options.items() if value is None]:
                raise ValueError(f"--write-receipt requires {', '.join(missing)}")
            role, tree = args.write_receipt
            write_receipt(role, tree, args.manifest, args.validation, args.rsync_itemize, args.out)
            print(f"{args.out}: identity receipt written for {role}")
        elif args.add_digests is not None:
            if len(args.add_digests) < 3:
                raise ValueError("--add-digests requires RECEIPT TREE and at least one ARRAY")
            receipt, tree, *arrays = args.add_digests
            add_digests(receipt, tree, arrays)
            print(f"{receipt}: recorded digests for {len(arrays)} arrays")
        else:
            receipt, tree = args.check_receipt
            check_receipt(receipt, tree, digest=args.digest, validation=args.validation)
            print(f"{receipt}: {'identity and digests' if args.digest else 'identity'} match {tree}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
