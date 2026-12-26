"""Add the DocCompass MCP server to Claude Desktop's config, safely.

Usage:
    python scripts/install_claude_desktop.py
    python scripts/install_claude_desktop.py --config "C:\\path\\to\\claude_desktop_config.json"

What it does:
  1. finds claude_desktop_config.json (or uses --config)
  2. saves a backup next to it (claude_desktop_config.backup-<time>.json)
  3. adds "doccompass" under "mcpServers", keeping every other setting
Then quit Claude Desktop completely (system tray icon > Quit) and reopen it.
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAME = "claude_desktop_config.json"


def candidate_paths() -> list[Path]:
    home = Path.home()
    paths = []
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        roaming = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        paths += [local / "Claude-Data" / CONFIG_NAME, roaming / "Claude" / CONFIG_NAME]
        data = local / "Claude-Data"  # some installs keep it one folder down, e.g. Claude-Data\claude_<id>
        if data.exists():
            paths += sorted(data.glob(f"*/{CONFIG_NAME}"))
        packages = local / "Packages"  # Microsoft Store version
        if packages.exists():
            for pkg in packages.glob("Claude*"):
                paths += list(pkg.glob(f"LocalCache/**/{CONFIG_NAME}"))
    elif sys.platform == "darwin":
        paths.append(home / "Library" / "Application Support" / "Claude" / CONFIG_NAME)
    else:
        paths.append(home / ".config" / "Claude" / CONFIG_NAME)
    return paths


def is_third_party(path: Path) -> bool:
    """Claude-3p holds the config for Claude Desktop's third-party (cloud provider) mode."""
    return any(part.lower().endswith("-3p") for part in path.parts)


def server_entry() -> dict:
    return {"command": sys.executable, "args": ["-m", "doccompass.server"]}


def install(config: Path) -> None:
    data = {}
    if config.exists() and config.read_text(encoding="utf-8").strip():
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f"❌ {config} is not valid JSON ({exc}).\n"
                "   Fix it in Claude Desktop (Settings > Desktop app > Manage > Edit config) and run this again."
            )
        if not isinstance(data, dict):
            raise SystemExit(f"❌ {config} does not contain a JSON object; not changing it.")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = config.with_name(f"claude_desktop_config.backup-{stamp}.json")
        shutil.copy2(config, backup)
        print(f"Backup saved: {backup}")
    else:
        config.parent.mkdir(parents=True, exist_ok=True)

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise SystemExit('❌ "mcpServers" in the config is not an object; not changing it.')
    old = servers.get("doccompass")
    servers["doccompass"] = server_entry()
    config.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'Updated' if old else 'Added'} DocCompass in: {config}")
    print(f'  command: {servers["doccompass"]["command"]}')
    print(f'  args:    {" ".join(servers["doccompass"]["args"])}')
    others = [name for name in servers if name != "doccompass"]
    if others:
        print(f"  other MCP servers kept: {', '.join(others)}")
    print("\nNext: quit Claude Desktop completely (right-click its system tray icon > Quit),")
    print("reopen it, and check Settings > Desktop app > Manage > Local MCP servers.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Add DocCompass to Claude Desktop's MCP config.")
    ap.add_argument("--config", type=Path, help="path to claude_desktop_config.json")
    args = ap.parse_args()

    if ".venv" not in sys.executable and "venv" not in sys.executable.lower():
        print("⚠️  This Python doesn't look like the project's virtual environment.")
        print("   Activate it first (.venv\\Scripts\\activate) so Claude Desktop uses the right Python.\n")

    if args.config:
        config = args.config
        if config.is_dir():
            config = config / CONFIG_NAME
    else:
        found = [p for p in candidate_paths() if p.exists() and not is_third_party(p)]
        if len(found) > 1:
            print("Found more than one config file:")
            for p in found:
                print(f"  {p}")
            print("Run again with --config and the one Claude Desktop opens with 'Edit config'.")
            return 1
        if not found:
            print("❌ Couldn't find claude_desktop_config.json. Looked in:")
            for p in candidate_paths():
                print(f"  {p}")
            print("\nIn Claude Desktop: Settings > Desktop app > Manage (next to Extensions) >")
            print("Local MCP servers > Edit config. It opens the folder with the file.")
            print("Then run:  python scripts/install_claude_desktop.py --config \"<that file's full path>\"")
            return 1
        config = found[0]

    install(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
