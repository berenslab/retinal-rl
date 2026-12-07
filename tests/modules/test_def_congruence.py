"""Check that the x86 and ARM Singularity definitions install the same software.

Only parses the ``.def`` files; no container is built.
"""

import re
from pathlib import Path

RESOURCES = Path(__file__).resolve().parents[2] / "resources"
DEF_X86 = RESOURCES / "retinal-rl.def"
DEF_ARM = RESOURCES / "retinal-rl-arm.def"

APT_ONLY_X86 = {"nvidia-modprobe"}  # GPU helper, x86-only
APT_ONLY_ARM = {"build-essential", "pkg-config"}  # to build acc from source
PIP_ONLY_X86 = {"dpcpp-cpp-rt"}  # no aarch64 wheels
PIP_VERSION_MAY_DIFFER = {"torch", "torchvision"}  # ARM uses the CUDA index

_APT_INSTALL = re.compile(r"^apt(?:-get)?\s+(?:-\S+\s+)*install\s+(?P<args>.*)")
_PIP_INSTALL = re.compile(r"^pip3?\s+(?:-\S+\s+)*install\s+(?P<args>.*)")
_FLAGS_WITH_VALUE = {
    "--index-url",
    "--extra-index-url",
    "-i",
    "--find-links",
    "-f",
    "-r",
}


def _commands(text: str) -> list[str]:
    """Shell command lines with continuations joined and comments dropped."""
    uncommented = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    return [line.strip() for line in uncommented.replace("\\\n", " ").splitlines()]


def extract_apt(text: str) -> list[tuple[str, str | None]]:
    """(package, version) for every apt install; version is usually None."""
    packages: list[tuple[str, str | None]] = []
    for line in _commands(text):
        match = _APT_INSTALL.match(line)
        if match is None:
            continue
        for token in match.group("args").split():
            if token.startswith("-"):
                continue
            name, sep, version = token.partition("=")
            packages.append((name, version if sep else None))
    return sorted(packages, key=lambda package: (package[0], package[1] or ""))


def extract_pip(text: str) -> list[tuple[str, str | None]]:
    """(package, version) for every pip install; git URLs yield their commit."""
    packages: list[tuple[str, str | None]] = []
    for line in _commands(text):
        match = _PIP_INSTALL.match(line)
        if match is None:
            continue
        skip_value = False
        for token in match.group("args").split():
            if skip_value:
                skip_value = False
            elif token in _FLAGS_WITH_VALUE:
                skip_value = True
            elif token.startswith("-"):
                continue
            elif token.startswith("git+"):
                url, _, ref = token.rpartition("@")
                packages.append((url, ref or None))
            else:
                name, sep, version = token.partition("==")
                packages.append((name, version if sep else None))
    return sorted(packages, key=lambda package: (package[0], package[1] or ""))


def _comparable(
    packages: list[tuple[str, str | None]], ignore: set[str], mask_versions: set[str]
) -> list[tuple[str, str | None]]:
    return [
        (name, None if name in mask_versions else version)
        for name, version in packages
        if name not in ignore
    ]


def _assert_equal(x86, arm) -> None:
    x86_only = sorted(set(x86) - set(arm))
    arm_only = sorted(set(arm) - set(x86))
    assert x86 == arm, f"only x86: {x86_only}, only arm: {arm_only}"


def test_apt_packages_match():
    _assert_equal(
        _comparable(extract_apt(DEF_X86.read_text()), APT_ONLY_X86, set()),
        _comparable(extract_apt(DEF_ARM.read_text()), APT_ONLY_ARM, set()),
    )


def test_pip_packages_match():
    _assert_equal(
        _comparable(
            extract_pip(DEF_X86.read_text()), PIP_ONLY_X86, PIP_VERSION_MAY_DIFFER
        ),
        _comparable(extract_pip(DEF_ARM.read_text()), set(), PIP_VERSION_MAY_DIFFER),
    )
