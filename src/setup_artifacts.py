import argparse
import hashlib
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST = PROJECT_ROOT / "artifacts/SHA256SUMS"

BUNDLE_SHA256 = (
    "8eb2911067d750c62271f3284854ee3cf14"
    "a69f6b42763130edc238d9a13a9d7"
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def setup_artifacts(archive_path, target):

    target = target.resolve()

    expected = {}

    for line in MANIFEST.read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        expected[name.strip()] = checksum

    if sha256(archive_path.read_bytes()) != BUNDLE_SHA256:
        raise RuntimeError("Archive checksum mismatch")

    print("Archive integrity: PASSED")

    verified = {}

    with tarfile.open(archive_path, "r:gz") as archive:

        members = archive.getmembers()
        names = [member.name for member in members]

        if len(names) != len(expected) or set(names) != set(expected):
            raise RuntimeError("Unexpected archive contents")

        for member in members:

            if not member.isfile():
                raise RuntimeError("Invalid archive member")

            with archive.extractfile(member) as file:
                content = file.read()

            if sha256(content) != expected[member.name]:
                raise RuntimeError(
                    f"Checksum mismatch: {member.name}"
                )

            verified[member.name] = content

    for name in verified:

        destination = target / name

        if (
            destination.is_symlink()
            or not destination.resolve().is_relative_to(target)
        ):
            raise RuntimeError(f"Unsafe destination: {name}")

        if destination.exists():

            if sha256(destination.read_bytes()) != expected[name]:
                raise RuntimeError(f"Existing file mismatch: {name}")

    for name, content in verified.items():

        destination = target / name

        if destination.exists():
            print(f"Already verified: {name}")
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

        print(f"Installed: {name}")

    print(f"\nVerified files: {len(verified)}")
    print("ARTIFACT SETUP: SUCCESS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("archive", type=Path)

    parser.add_argument(
        "--target",
        type=Path,
        default=PROJECT_ROOT
    )

    args = parser.parse_args()

    setup_artifacts(args.archive, args.target)


if __name__ == "__main__":
    main()
