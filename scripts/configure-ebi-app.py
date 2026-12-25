"""One-time owner migration to the native Ebi app preferences.

Only non-secret connection settings migrate from an old trusted TOML file
or an already configured shell. No per-launch exports, no key transport.
Subsequent updates retain every saved preference.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def configure(domain: str, home: Path, env: dict[str, str]) -> None:
    def read(key: str) -> str:
        result = subprocess.run(
            ["/usr/bin/defaults", "read", domain, key],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    def write(key: str, value: str, kind: str = "string") -> None:
        subprocess.run(["/usr/bin/defaults", "write", domain, key, f"-{kind}", value], check=True)

    def valid_endpoint(value: str, schemes: set[str]) -> bool:
        try:
            url = urlsplit(value)
            return bool(
                url.scheme in schemes
                and url.hostname
                and url.username is None
                and url.password is None
                and not url.query
                and not url.fragment
            )
        except ValueError:
            return False

    try:
        config = tomllib.loads((home / ".config/freefall/config.toml").read_text())
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError):
        print("    Existing Freefall config could not be imported; app settings are preserved.")
        config = {}
    bases = config.get("base_urls", {})

    def endpoint(vendor: str) -> str:
        name = f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL"
        configured = bases.get(vendor) if isinstance(bases, dict) else None
        return str(env.get(name) or configured or "")

    stt_spec = str(env.get("FREEFALL_STT") or config.get("stt") or "")
    old_stt_vendor, _, old_stt_model = stt_spec.partition(":")
    old_nelf = endpoint(old_stt_vendor) if "nelf" in old_stt_model.lower() and old_stt_vendor == "openai" else ""
    endpoints = (
        ("ebiPlannerURL", endpoint("openai-compatible"), {"http", "https"}),
        ("ebiFinalSTTURL", endpoint("nelf") or old_nelf, {"http", "https"}),
        (
            "ebiStreamURL",
            str(env.get("FREEFALL_LOCAL_VOICE_STREAM_URL") or config.get("local_voice_stream_url") or ""),
            {"ws", "wss"},
        ),
    )
    for key, value, schemes in endpoints:
        if not read(key) and valid_endpoint(value, schemes):
            write(key, value)
    if not read("ebiHotwords"):
        hotwords = str(env.get("FREEFALL_LOCAL_VOICE_HOTWORDS") or config.get("local_voice_hotwords") or "")
        if hotwords:
            write("ebiHotwords", hotwords)
    if read("ebiInstallationConfigured") != "1":
        if read("provider") != "Ebi":
            write("provider", "Ebi")
            write("model", "muse-glimmer-1.5-30b")
        write("providerPickedForMe", "false", "bool")
        write("autoStartBrain", "true", "bool")
        old_url = read("brainURL")
        try:
            local_brain = urlsplit(old_url).hostname in {"127.0.0.1", "localhost", "::1"}
        except ValueError:
            local_brain = False
        if old_url and not local_brain:
            subprocess.run(["/usr/bin/defaults", "delete", domain, "brainURL"], check=True)
        write("ebiInstallationConfigured", "true", "bool")
    print("    Ebi app preferences ready; connection settings and Keychain are retained.")


if __name__ == "__main__":
    configure(sys.argv[1], Path.home(), dict(os.environ))
