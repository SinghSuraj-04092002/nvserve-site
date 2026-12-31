#!/usr/bin/env python3
"""NVserve community benchmark: measures how fast the installed `nvserve` runs on this
computer and writes one JSON report to send back.

    curl -fsSLO https://nvserve.in/bench/nvserve_bench.py
    python3 nvserve_bench.py                 # quick: two small models, about 1.5 GB
    python3 nvserve_bench.py --tier standard # adds Llama-3.1-8B, about 6.4 GB in all
    python3 nvserve_bench.py --tier full     # adds Qwen3-30B-A3B, about 25 GB in all

It downloads the models from Hugging Face (checking each file's SHA-256), converts them with
`nvserve convert`, runs each case a few times, and prints a summary. The report holds the
timings, the NVserve version, the operating system, the CPU, the core counts, the amount of
RAM and whether the computer was plugged in; no names, paths or other personal details.

Uses only the Python standard library. Models are kept in ~/nvserve-bench (see --dir) so a
second run does not download them again; delete that folder when you are done.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SCRIPT_VERSION = 1

# The same text as NVserve's own benchmarks (eval/sample.txt), so results compare directly.
SAMPLE = [
    "Water covers about seventy percent of the surface of the Earth, yet only a small fraction of it is fresh water that people can drink. Most of the fresh water is locked away in glaciers and ice caps, and much of the rest lies underground in aquifers. Rivers and lakes, which supply many cities, hold less than one percent of all the water on the planet.",
    "The water cycle moves water between the oceans, the air, and the land. Heat from the Sun causes water to evaporate from the sea. As the moist air rises, it cools, and the water vapor condenses into tiny droplets that form clouds. When the droplets grow heavy enough, they fall as rain or snow. Some of that water flows back to the sea in rivers, some soaks into the ground, and some is taken up by plants and released again through their leaves.",
    "Because fresh water is limited, many regions have learned to use it carefully. Farmers have adopted drip irrigation, which delivers water directly to the roots of crops instead of spraying it across a field. Cities repair leaking pipes and encourage households to install efficient fixtures. In dry coastal areas, desalination plants remove salt from seawater, although the process uses a great deal of energy.",
    "Scientists expect that changes in climate will make rainfall less predictable in many parts of the world. Some places may face longer droughts, while others may see heavier storms and more frequent floods. Planning for these changes, by storing water in wet years and protecting the land that feeds rivers, will be one of the important tasks of the coming decades.",
]


# name, Hugging Face repository, file, SHA-256, size in bytes
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf",
                   "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031", 639446688),
    "llama-1b": ("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                 "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83", 807694464),
    "llama-8b": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                 "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c", 4920739232),
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf",
                      "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5", 18556685824),
}

TIERS = {
    "quick": ["qwen3-0.6b", "llama-1b"],
    "standard": ["qwen3-0.6b", "llama-1b", "llama-8b"],
    "full": ["qwen3-0.6b", "llama-1b", "llama-8b", "qwen3-30b-a3b"],
}


def cases(text):
    """Each case: model, nvserve run arguments, prompt, main metric, description. The 8B and
    30B cases are NVserve's own benchmark cases of the same names."""
    short, long = text[0], "\n\n".join(text * 2)
    return {
        "small-q8": ("qwen3-0.6b", ["-n", "64"], short, "generation.seconds_per_token",
                     "Qwen3-0.6B Q8_0 decode"),
        "small-1b": ("llama-1b", ["-n", "64"], short, "generation.seconds_per_token",
                     "Llama-3.2-1B Q4_K_M decode"),
        "prompt-1b": ("llama-1b", ["-n", "2"], long, "generation.prefill_seconds",
                      "Llama-3.2-1B prompt processing, about 650 tokens"),
        "dense-8b": ("llama-8b", ["--mem-limit", "4G", "-n", "32"], short, "generation.seconds_per_token",
                     "Llama-3.1-8B decode, streamed (planned for 4 GiB)"),
        "prompt-8b": ("llama-8b", ["--mem-limit", "8G", "-n", "2"], long, "generation.prefill_seconds",
                      "Llama-3.1-8B prompt processing, about 650 tokens"),
        "moe-4g": ("qwen3-30b-a3b", ["--mem-limit", "4G", "-n", "48"], short, "generation.seconds_per_token",
                   "Qwen3-30B-A3B decode, planned for 4 GiB"),
        "moe-8g": ("qwen3-30b-a3b", ["--mem-limit", "8G", "-n", "48"], short, "generation.seconds_per_token",
                   "Qwen3-30B-A3B decode, planned for 8 GiB"),
    }


def say(msg):
    print(f"\033[36m==>\033[0m {msg}", flush=True)


def die(msg):
    sys.exit(f"\033[31merror:\033[0m {msg}")


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------- this computer ----------

def machine():
    info = {"os": platform.system(), "arch": platform.machine(), "cores": os.cpu_count()}
    if sys.platform == "darwin":
        info["os_version"] = platform.mac_ver()[0]
        for key, name in [("machdep.cpu.brand_string", "cpu"), ("hw.model", "model"),
                          ("hw.memsize", "ram_bytes"), ("hw.perflevel0.physicalcpu", "performance_cores"),
                          ("hw.perflevel1.physicalcpu", "efficiency_cores"),
                          ("hw.optional.arm.FEAT_DotProd", "dotprod"), ("hw.optional.arm.FEAT_I8MM", "i8mm")]:
            v = run(["sysctl", "-n", key])
            if v is not None:
                info[name] = int(v) if v.isdigit() else v
    elif sys.platform.startswith("linux"):
        info["os_version"] = platform.release()
        try:
            for line in open("/proc/cpuinfo", encoding="ascii", errors="replace"):
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
            for line in open("/proc/meminfo", encoding="ascii"):
                if line.startswith("MemTotal:"):
                    info["ram_bytes"] = int(line.split()[1]) * 1024
        except OSError:
            pass
    elif os.name == "nt":
        info["os_version"] = platform.version()
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        import ctypes

        class Mem(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                        ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ve", ctypes.c_ulonglong)]

        m = Mem()
        m.len = ctypes.sizeof(Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            info["ram_bytes"] = m.total
    return info


def on_ac_power():
    """True plugged in, False on battery, None when unknown (desktops, servers)."""
    if sys.platform == "darwin":
        out = run(["pmset", "-g", "batt"]) or ""
        if "AC Power" in out:
            return True
        if "Battery Power" in out:
            return False
        return None
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                        ("sys", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

        s = Status()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return {0: False, 1: True}.get(s.ac)
        return None
    for p in Path("/sys/class/power_supply").glob("*"):
        try:
            if (p / "type").read_text().strip() == "Mains":
                return (p / "online").read_text().strip() == "1"
        except OSError:
            continue
    return None


# ---------- models ----------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, size, digest):
    """Downloads `url` to `dest`, showing progress and checking the SHA-256 on the way."""
    part = dest.with_name(dest.name + ".partial")
    h = hashlib.sha256()
    done, started, shown = 0, time.time(), 0.0
    req = urllib.request.Request(url, headers={"User-Agent": "nvserve-bench"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(4 << 20)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            now = time.time()
            if now - shown > 1 or done == size:
                shown = now
                rate = done / max(now - started, 1e-6) / 2**20
                print(f"\r    {done / 2**30:5.2f} / {size / 2**30:.2f} GB  {rate:6.1f} MB/s", end="", flush=True)
    print()
    if h.hexdigest() != digest:
        part.unlink()
        die(f"{dest.name}: SHA-256 mismatch; the download is corrupt or the file changed. Try again.")
    part.replace(dest)


def prepare(nvserve, folder, key):
    """The model's .nvpack in `folder`, downloading and converting it if needed."""
    repo, file, digest, size = MODELS[key]
    gguf = folder / file
    pack = folder / file.replace(".gguf", ".nvpack")
    marker = folder / (pack.name + ".from")
    if pack.exists() and marker.exists() and marker.read_text().strip() == digest:
        return pack
    downloaded = False
    if not (gguf.exists() and gguf.stat().st_size == size and sha256(gguf) == digest):
        say(f"Downloading {file} ({size / 2**30:.1f} GB) from {repo}")
        download(f"https://huggingface.co/{repo}/resolve/main/{file}", gguf, size, digest)
        downloaded = True
    say(f"Converting {file}")
    r = subprocess.run([nvserve, "convert", "--force", str(gguf), str(pack)], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"nvserve convert failed:\n{r.stderr[-2000:]}")
    marker.write_text(digest)
    if downloaded:
        gguf.unlink()  # the .nvpack holds the same weights; save the disk space
    return pack


# ---------- running ----------

def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def numbers(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(numbers(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def run_case(nvserve, pack, args, prompt):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "stats.json"
        cmd = [nvserve, "run", str(pack), *args, "--prompt", prompt, "--stats-json", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not out.exists():
            return None, r.stderr[-2000:]
        return json.loads(out.read_text(encoding="utf-8")), None


def main():
    ap = argparse.ArgumentParser(description="Benchmark the installed nvserve and write a report to send back.")
    ap.add_argument("--tier", choices=list(TIERS), default="quick",
                    help="quick (about 1.5 GB of downloads), standard (6.4 GB) or full (25 GB)")
    ap.add_argument("--dir", type=Path, default=Path.home() / "nvserve-bench", help="where models are kept")
    ap.add_argument("--nvserve", default="nvserve", help="the nvserve program (default: the one on PATH)")
    ap.add_argument("--repeat", type=int, default=3, help="timed runs per case (default 3)")
    ap.add_argument("--yes", action="store_true", help="download without asking")
    ap.add_argument("--allow-battery", action="store_true", help="run even on battery (timings will be noisy)")
    a = ap.parse_args()

    nvserve = shutil.which(a.nvserve) or a.nvserve
    version = run([nvserve, "--version"])
    if not version:
        die(f"could not run {a.nvserve!r}. Install NVserve first (pipx install nvserve), or pass --nvserve PATH.")
    power = on_ac_power()
    if power is False and not a.allow_battery:
        die("on battery power: timings vary by up to 2x. Plug in and run again (or pass --allow-battery).")

    keys = TIERS[a.tier]
    a.dir.mkdir(parents=True, exist_ok=True)
    need = sum(MODELS[k][3] for k in keys if not (a.dir / MODELS[k][1].replace(".gguf", ".nvpack")).exists())
    free = shutil.disk_usage(a.dir).free
    say(f"{version}; tier {a.tier}; models in {a.dir}")
    if need:
        # A model is on disk twice while it is converted.
        if free < 2.2 * max(MODELS[k][3] for k in keys) + need:
            die(f"not enough free disk space in {a.dir}: {free / 2**30:.1f} GB free, "
                f"about {(need + max(MODELS[k][3] for k in keys)) / 2**30:.0f} GB needed")
        if not a.yes and input(f"Download {need / 2**30:.1f} GB of models? [y/N] ").strip().lower() not in ("y", "yes"):
            die("cancelled")

    packs = {k: prepare(nvserve, a.dir, k) for k in keys}
    text = SAMPLE
    results = {}
    for name, (model, args, prompt, metric, about) in cases(text).items():
        if model not in packs:
            continue
        say(f"{name}: {about}")
        # One untimed run first: it reads the model from disk into whatever caches there are.
        stats, err = run_case(nvserve, packs[model], args, prompt)
        if stats is None:
            print(f"    failed:\n{err}")
            results[name] = {"failed": err}
            continue
        runs = []
        for i in range(a.repeat):
            stats, err = run_case(nvserve, packs[model], args, prompt)
            if stats is None:
                print(f"    run {i + 1} failed:\n{err}")
                break
            runs.append(stats)
            print(f"    run {i + 1}: {metric} = {get(stats, metric):.4g}")
        if not runs:
            results[name] = {"failed": err}
            continue
        all_numbers = [numbers(r) for r in runs]
        keys_seen = set().union(*all_numbers)
        results[name] = {
            "about": about, "model": MODELS[model][1], "args": args, "metric": metric,
            "median": {k: statistics.median([n[k] for n in all_numbers if k in n]) for k in sorted(keys_seen)},
            "runs": len(runs),
        }

    report = {
        "script_version": SCRIPT_VERSION, "nvserve": version, "tier": a.tier, "repeat": a.repeat,
        "machine": machine(), "ac_power": power,
        "date": datetime.date.today().isoformat(), "results": results,
    }
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path.cwd() / f"nvserve-bench-{stamp}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\nResults (median of the timed runs):")
    for name, r in results.items():
        if "failed" in r:
            print(f"  {name:10}  failed")
            continue
        m = r["median"]
        if r["metric"] == "generation.prefill_seconds":
            toks = m.get("generation.prompt_tokens", 0)
            print(f"  {name:10}  prompt {toks / m[r['metric']]:7.1f} tokens/s   {r['about']}")
        else:
            s = m[r["metric"]]
            print(f"  {name:10}  {1 / s:7.2f} tokens/s ({s:.3f} s/token)   {r['about']}")
    m = report["machine"]
    print(f"\nComputer: {m.get('cpu', '?')}, {m.get('ram_bytes', 0) / 2**30:.0f} GB RAM, "
          f"{m['os']} {m.get('os_version', '')}")
    print(f"\nReport: {out}\nPlease send it back as described on https://nvserve.in/mac-testers/ - thank you!")


if __name__ == "__main__":
    main()
