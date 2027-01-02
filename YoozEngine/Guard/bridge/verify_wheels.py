"""Inspect the Yooz Guard bridge's locked wheels without installing or extracting them."""

import argparse
import hashlib
import json
import re
import shutil
import stat
import tarfile
import tomllib
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener, urlopen

ROOT = Path(__file__).resolve().parent
GITHUB = "https://api.github.com/repos/BerriAI/litellm"
CORE = "litellm-core"
VIRTUAL_PROJECT = "yooz-guard-bridge"
FORBIDDEN = {
    ("litellm", "1.82.7"),
    ("litellm", "1.82.8"),
    ("litellm", "1.107.0"),
    (CORE, "1.107.0"),
}
NATIVE = re.compile(r"\.(?:so(?:\.\d+)*|dylib|dll|pyd)$", re.IGNORECASE)
ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    EOFError,
    HTTPException,
    RuntimeError,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
)


class Refused(ValueError):
    """A package, wheel, or source archive failed verification."""


@dataclass(frozen=True)
class Wheel:
    name: str
    version: str
    filename: str
    sha256: str
    url: str = ""


def canonical_name(name: str) -> str:
    """Return the standardized PyPI project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path: Path) -> str:
    """Hash the file without loading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_package(name: str, version: str, packages: dict[str, str]) -> None:
    """Apply the forbidden versions and the reviewed package list."""
    if (name, version) in FORBIDDEN:
        raise Refused(f"forbidden package version {name}=={version}")
    if name not in packages:
        raise Refused(f"unknown package {name}")


def read_lock(path: Path, packages: dict[str, str]) -> list[Wheel]:
    """Enumerate every locked wheel, including alternative wheel tags."""
    project = tomllib.loads(path.with_name("pyproject.toml").read_text())
    if project.get("tool", {}).get("uv", {}).get("no-build") is not True:
        raise Refused("lock project must set [tool.uv] no-build = true")
    wheels = []
    for package in tomllib.loads(path.read_text())["package"]:
        name = canonical_name(package["name"])
        version = package["version"]
        if package["source"] == {"virtual": "."} and name == VIRTUAL_PROJECT:
            continue
        check_package(name, version, packages)
        if package["source"] != {"registry": "https://pypi.org/simple"}:
            raise Refused(f"unexpected registry for {name}")
        if not package.get("wheels"):
            raise Refused(f"no locked wheels for {name}=={version}")
        for entry in package["wheels"]:
            url = urlsplit(entry["url"])
            filename = url.path.rsplit("/", 1)[-1]
            if (
                url.scheme != "https"
                or url.netloc != "files.pythonhosted.org"
                or url.query
                or url.fragment
                or not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", filename)
            ):
                raise Refused(f"invalid PyPI wheel URL for {name}")
            digest = entry["hash"]
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
                raise Refused(f"invalid SHA-256 for {filename}")
            wheels.append(Wheel(name, version, filename, digest[7:], entry["url"]))
    core_versions = {wheel.version for wheel in wheels if wheel.name == CORE}
    if len(core_versions) != 1 or not re.fullmatch(
        r"1\.108\.\d+", next(iter(core_versions))
    ):
        raise Refused("lock must contain one litellm-core 1.108.x version")
    if len({wheel.filename for wheel in wheels}) != len(wheels):
        raise Refused("duplicate wheel filename in lock")
    return wheels


def check_top_level(packages: dict[str, str], top_level: dict[str, list[str]]) -> None:
    """Require one policy per package and exclusive top-level ownership."""
    if packages.keys() != top_level.keys():
        raise Refused("top-level allowlist must cover exactly the allowed packages")
    owners: dict[str, str] = {}
    for package, names in top_level.items():
        if sum(name.casefold().endswith(".dist-info") for name in names) != 1:
            raise Refused(f"top-level allowlist for {package} must name one .dist-info")
        for name in names:
            owner = owners.setdefault(name.casefold(), package)
            if owner != package:
                raise Refused(
                    f"top-level name {name!r} is shared by {owner} and {package}"
                )


def check_member(
    info: zipfile.ZipInfo, allowed: dict[str, str], top_level: list[str]
) -> None:
    """Reject unsafe paths and implicit startup or install-time code."""
    name = info.orig_filename
    parts = name.removesuffix("/").split("/")
    if b"\x75\x70" in info.extra:
        raise Refused(f"alternative name for archive path {name!r}")
    if (
        any(part in {"", ".", ".."} for part in parts)
        or re.search(r"[\\:\x00-\x1f\x7f]", name)
        or stat.S_IFMT(info.external_attr >> 16) not in {0, stat.S_IFREG, stat.S_IFDIR}
    ):
        raise Refused(f"unsafe archive path {name!r}")
    lower_parts = [part.lower() for part in parts]
    if not info.is_dir() and lower_parts[-1].endswith(".pth"):
        raise Refused(f".pth startup file {name!r}")
    for part in lower_parts:
        if part.split(".", 1)[0] in {"sitecustomize", "usercustomize"}:
            raise Refused(f"customize startup path {name!r}")
        if part == "pyvenv.cfg":
            raise Refused(f"pyvenv.cfg startup path {name!r}")
    if any(part.endswith(".data") for part in lower_parts[:-1]) and name not in allowed:
        raise Refused(f"unlisted wheel install target {name!r}")
    if parts[0] not in top_level:
        raise Refused(f"unlisted top-level name {parts[0]!r}")


def compare_source(
    archive: zipfile.ZipFile,
    files: set[str],
    source: Path,
    allowed: dict[str, str],
    dist_info: str,
) -> None:
    """Compare every shipped source member as bytes, including package data."""
    license_path = f"{dist_info}/licenses/LICENSE"
    members = {name: [name] for name in files if name != license_path}
    if license_path in files:
        members.setdefault("LICENSE", []).append(license_path)
    matched = set()
    with tarfile.open(source, "r|gz") as tag:
        for member in tag:
            _, _, relative = member.name.partition("/")
            if relative not in members:
                continue
            stream = tag.extractfile(member) if member.isfile() else None
            if stream is None or Path(relative).name == ".env":
                raise Refused(f"invalid source file {relative!r}")
            with stream:
                content = stream.read()
            for wheel_name in members[relative]:
                if wheel_name in matched:
                    raise Refused(f"duplicate source file {relative!r}")
                if content != archive.read(wheel_name):
                    raise Refused(f"changed source file {wheel_name!r}")
                matched.add(wheel_name)
    extra = sorted(files - matched - (allowed.keys() - {license_path}))
    if extra:
        paths = ", ".join(repr(path) for path in extra)
        raise Refused(f"wheel-only files ({len(extra)} unlisted): {paths}")


def verify_wheel(
    path: Path,
    wheel: Wheel,
    packages: dict[str, str],
    top_level: list[str],
    allowed: dict[str, str],
    source: Path | None,
) -> list[tuple[str, int, str]]:
    """Validate one ZIP and return name, byte size, and hash of each native library."""
    if sha256(path) != wheel.sha256:
        raise Refused("SHA-256 mismatch")
    components = wheel.filename.removesuffix(".whl").split("-")
    if len(components) not in {5, 6}:
        raise Refused("invalid wheel filename")
    name, version = canonical_name(components[0]), components[1]
    check_package(name, version, packages)
    if (name, version) != (wheel.name, wheel.version):
        raise Refused("wheel filename does not match lock")
    dist_info = f"{components[0]}-{version}.dist-info"
    with zipfile.ZipFile(path) as archive:
        seen = set()
        files = set()
        for info in archive.infolist():
            check_member(info, allowed, top_level)
            normalized = info.filename.removesuffix("/").casefold()
            if normalized in seen:
                raise Refused(f"duplicate archive path {info.filename!r}")
            seen.add(normalized)
            if not info.is_dir():
                files.add(info.filename)
        metadata = BytesHeaderParser().parsebytes(archive.read(f"{dist_info}/METADATA"))
        names = metadata.get_all("Name", [])
        versions = metadata.get_all("Version", [])
        if len(names) != 1 or len(versions) != 1:
            raise Refused("missing or duplicate wheel metadata identity")
        metadata_name, metadata_version = canonical_name(names[0]), versions[0]
        check_package(metadata_name, metadata_version, packages)
        if (metadata_name, metadata_version) != (name, version):
            raise Refused("wheel metadata does not match filename")
        if name == CORE:
            if source is None:
                raise Refused("missing LiteLLM source archive")
            compare_source(archive, files, source, allowed, dist_info)
        libraries = []
        for member in sorted(files):
            if NATIVE.search(member):
                digest = hashlib.sha256()
                with archive.open(member) as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                libraries.append(
                    (member, archive.getinfo(member).file_size, digest.hexdigest())
                )
        return libraries


class NoRedirect(HTTPRedirectHandler):
    """Keep test traffic on the selected loopback listener."""

    def redirect_request(self, req, fp, code, msg, headers, newurl) -> None:
        return None


def open_url(url: str, timeout: int, test_origin: str | None):
    """Open an upstream URL or map its path to an explicit loopback listener."""
    if test_origin is None:
        return urlopen(url, timeout=timeout)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    return opener.open(f"{test_origin}{urlsplit(url).path}", timeout=timeout)


def fetch_json(url: str, test_origin: str | None = None) -> dict:
    """Read JSON from a public upstream endpoint."""
    with open_url(url, 30, test_origin) as response:
        return json.load(response)


def download(url: str, destination: Path, test_origin: str | None = None) -> None:
    """Save an upstream archive into a fresh temporary directory."""
    with open_url(url, 60, test_origin) as response, destination.open("xb") as stream:
        shutil.copyfileobj(response, stream)


def prepare_source(
    args: argparse.Namespace,
    version: str,
    reviewed: dict[str, str],
    stack: ExitStack,
) -> Path:
    """Resolve the public tag or validate an explicitly supplied source receipt."""
    if version != reviewed["version"]:
        raise Refused(f"unreviewed LiteLLM version {version}")
    tag = f"v{version}"
    path = args.source_archive
    if path is not None:
        commit = args.source_commit
        origin = str(path)
    else:
        url = f"{GITHUB}/git/ref/tags/{tag}"
        ref = fetch_json(url, args.test_origin)["object"]
        while ref["type"] == "tag":
            ref = fetch_json(f"{GITHUB}/git/tags/{ref['sha']}", args.test_origin)[
                "object"
            ]
        if ref["type"] != "commit":
            raise Refused(f"source tag {tag} does not resolve to a commit")
        commit = ref["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused("invalid source commit SHA")
    if commit != reviewed["commit"]:
        raise Refused(f"source commit {commit} does not match reviewed commit")
    if path is None:
        origin = f"https://codeload.github.com/BerriAI/litellm/tar.gz/{commit}"
        path = Path(stack.enter_context(TemporaryDirectory())) / "source.tar.gz"
        download(origin, path, args.test_origin)
    digest = sha256(path)
    if args.source_sha256 and digest != args.source_sha256:
        raise Refused(f"source archive SHA-256 mismatch for {origin}")
    with tarfile.open(path, "r|gz") as archive:
        first = archive.next()
        if (
            first is None
            or not first.isdir()
            or first.name.rstrip("/")
            not in {
                f"BerriAI-litellm-{commit[:7]}",
                f"litellm-{commit}",
            }
        ):
            raise Refused(f"source archive root does not match commit {commit}")
    print(f"SOURCE BerriAI/litellm {tag} {commit} sha256:{digest} {origin}", flush=True)
    return path


def attestation(wheel: Wheel, test_origin: str | None) -> str:
    """Record the upstream publisher claim without treating it as source evidence."""
    url = f"https://pypi.org/integrity/{wheel.name}/{wheel.version}/{wheel.filename}/provenance"
    try:
        provenance = fetch_json(url, test_origin)
    except HTTPError as error:
        if error.code == 404:
            return "no published attestation (HTTP 404)"
        raise
    return "reported publisher " + json.dumps(
        [bundle["publisher"] for bundle in provenance["attestation_bundles"]],
        sort_keys=True,
    )


def main() -> int:
    """Verify the full lock and report refusals as a nonzero exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--source-commit")
    parser.add_argument(
        "--test-origin", help="route requests to an IPv4 loopback test server"
    )
    args = parser.parse_args()
    if (args.source_archive or args.source_sha256 or args.source_commit) and not (
        args.source_archive
        and args.source_commit
        and re.fullmatch(r"[0-9a-f]{64}", args.source_sha256 or "")
    ):
        parser.error(
            "supply --source-archive, --source-sha256, and --source-commit together"
        )
    if args.test_origin is not None:
        match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})", args.test_origin)
        if match is None or not 1 <= int(match[1]) <= 65535:
            parser.error("--test-origin must be http://127.0.0.1:PORT")
        print(
            "TEST RUN ONLY: loopback results prove nothing about the real lock",
            flush=True,
        )

    refused = 0
    with ExitStack() as stack:
        try:
            allowlist = json.loads((ROOT / "allowed_files.json").read_text())
            packages = allowlist["packages"]
            top_level = allowlist["top_level"]
            check_top_level(packages, top_level)
            wheels = read_lock(args.lock, packages)
        except ERRORS as error:
            print(f"REFUSED lock: {error}")
            print("0 wheels verified, 1 refused")
            return 1
        try:
            version = next(wheel.version for wheel in wheels if wheel.name == CORE)
            source = prepare_source(args, version, allowlist["reviewed_source"], stack)
        except HTTPError as error:
            print(f"REFUSED source: {error.url}: {error}")
            source = None
        except ERRORS as error:
            print(f"REFUSED source: {error}")
            source = None

        def inspect(wheel: Wheel) -> tuple[bool, list[str]]:
            allowed = allowlist["files"].get(wheel.name, {})
            try:
                with TemporaryDirectory() as directory:
                    path = Path(directory) / wheel.filename
                    download(wheel.url, path, args.test_origin)
                    libraries = verify_wheel(
                        path, wheel, packages, top_level[wheel.name], allowed, source
                    )
                    size = path.stat().st_size
                lines = [f"OK {wheel.filename} {size} bytes sha256:{wheel.sha256}"]
                lines.extend(
                    f"NATIVE {wheel.filename} {n} {s} bytes sha256:{h}"
                    for n, s, h in libraries
                )
                if wheel.name == CORE:
                    lines.append(
                        f"ATTESTATION {wheel.filename} {attestation(wheel, args.test_origin)}"
                    )
                return True, lines
            except ERRORS as error:
                return False, [f"REFUSED {wheel.filename}: {error}"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            for ok, lines in pool.map(inspect, wheels):
                refused += not ok
                print("\n".join(lines), flush=True)
    print(f"{len(wheels) - refused} wheels verified, {refused} refused")
    return int(bool(refused))


if __name__ == "__main__":
    raise SystemExit(main())
