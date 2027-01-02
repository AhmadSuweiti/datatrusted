"""Build a draft review ZIP using one exact Git revision, never local data."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT=Path(__file__).resolve().parents[1]
PREFIX="datatrusted-studio-review"
ASSETS=("index.html","parquet.html","app.js","parquet.js","style.css","flow.html","flow.js","flow.css")
RUNTIME_PINS=("pandas==3.1.2","numpy==2.6.0","duckdb==2.0.1")

QUICKSTART=r"""# Datatrusted Studio: draft reviewer build

This is a local preview from an unmerged development revision, **not a PyPI
release or public installer**. Use a brand-new virtual environment: the core
source reports the project version, but installing it here installs the
bundled draft code, not the published package. Python 3.12 and internet
access for Python packages are needed. No Node.js/npm installation needed.

## Windows (PowerShell)

Extract the ZIP, open a terminal in the extracted datatrusted-studio-review
folder, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install . -r requirements-review.txt
.\.venv\Scripts\python.exe studio\server.py --parquet-demo
```

## Linux / macOS (terminal)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install . -r requirements-review.txt
.venv/bin/python studio/server.py --parquet-demo
```

Open http://127.0.0.1:8765 in your browser. The server listens only on
localhost. Stop with Ctrl+C. If the port is busy, add `--port 8766` and
open http://127.0.0.1:8766 instead.

The draft workflow rehearses clean installation on Linux and Windows.
See this revision’s CI results for verified platforms. macOS has not
been validated.

## Try these three examples

1. On the Flow canvas, load the fictional sample and click Run flow.
   Inspect its linked datasets, join, filter and quality results. Drag
   additional nodes or use the Data explorer for the tabular workbench.
2. On Flow, drag the fictional Orders and unique Campaign mapping Parquet
   assets and a Checked join + group recipe. Connect the ordered ports, inspect
   schemas, select campaign_id, group by Right · region, then Run flow.
   Inspect the terminal grouped result; it is not a joined row dataset.
   Open **Large-data recipes** for the default fictional orders and campaign
   recipe. Change the right source to the duplicate mapping:
   the checked join should refuse it and preserve your previous result.
3. Click **Try fictional profit formula**, then Run checked recipe.
   Compare joined rows with contributing rows, then download a summary.
   Template save is your current form; executed recipe and summary belong
   to the selected or displayed run.

No credentials or raw data files are included. Demo data is synthetic and
generated locally. Use the API only with trusted local files. Run
history is in memory, not a durable database or a signed full data audit.

The source revision, asset hashes and build/runtime details are in
`REVIEW_MANIFEST.json`. See `studio/README.md` for developer setup,
supported operations, limits and benchmark details. To rebuild the UI
from TypeScript, developers still need Node/npm.
"""


def run(*args,cwd=ROOT,env=None):
    return subprocess.check_output(args,cwd=cwd,env=env,text=True).strip()


def npm(*args):
    if os.name=="nt":
        # npm is a .cmd launcher on Windows. Arguments are fixed build
        # commands, never values supplied by archive consumers.
        return [os.environ["COMSPEC"],"/d","/c","npm",*args]
    return ["npm",*args]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.absolute()
    if output.exists() or output.suffix.lower()!=".zip":
        parser.error("Choose a new ZIP output file.")
    commit=run("git","rev-parse","HEAD")
    tree=run("git","rev-parse","HEAD^{tree}")
    # git archive accepts only tracked parts of one exact commit; no local
    # modifications, node_modules, generated files, or Git metadata included.
    source_zip=subprocess.check_output(
        ["git","archive","--format=zip","HEAD","LICENSE","README.md","pyproject.toml",
         "datatrusted","studio","tests","benchmarks","examples"],cwd=ROOT)
    with TemporaryDirectory(prefix="dt-review-build-") as scratch:
        scratch=Path(scratch)
        with ZipFile(io.BytesIO(source_zip)) as src:
            names=[n for n in src.namelist() if not n.endswith("/")]
            if any(Path(n).is_absolute() or ".." in Path(n).parts
                   or any(part in (".git","node_modules","dist",".venv","__pycache__")
                          for part in Path(n).parts) for n in names):
                raise ValueError("Unexpected tracked source path.")
            if any((i.external_attr>>16)&0o170000==0o120000 for i in src.infolist()):
                raise ValueError("Reviewer source cannot contain symlinks.")
            src.extractall(scratch)
        env=os.environ.copy()
        env.setdefault("npm_config_cache",str(scratch/"npm-cache"))
        subprocess.run(npm("ci","--ignore-scripts","--no-audit","--no-fund"),cwd=scratch/"studio",env=env,check=True)
        subprocess.run(npm("run","build"),cwd=scratch/"studio",env=env,check=True)
        dist=scratch/"studio"/"dist"
        if set(p.name for p in dist.iterdir())!=set(ASSETS):
            raise ValueError("Unexpected built assets.")
        files={n:(scratch/n).read_bytes() for n in names}
        files.update({"studio/dist/"+n:(dist/n).read_bytes() for n in ASSETS})
        files["START_HERE.md"]=QUICKSTART.encode("utf-8")
        files["requirements-review.txt"]=("\n".join(RUNTIME_PINS)+"\n").encode()
        manifest={
            "manifest_version":1,"status":"draft_reviewer_preview","source_commit":commit,"source_tree":tree,
            "builder":{"node":run("node","--version"),"npm":run(*npm("--version"))},
            "runtime":{"python":"3.12","direct_dependency_pins":list(RUNTIME_PINS),"node_required":False},
            "source_url":"https://github.com/AhmadSuweiti/datatrusted",
            "sha256":{n:hashlib.sha256(data).hexdigest() for n,data in sorted(files.items())},
        }
        files["REVIEW_MANIFEST.json"]=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode()
        output.parent.mkdir(parents=True,exist_ok=True)
        with ZipFile(output,"x",compression=ZIP_DEFLATED,compresslevel=9) as dst:
            for n,data in sorted(files.items()):
                info=ZipInfo(PREFIX+"/"+n,date_time=(1980,1,1,0,0,0))
                info.compress_type=ZIP_DEFLATED
                info.external_attr=0o100644<<16
                dst.writestr(info,data)
    print(json.dumps({"draft":True,"source_commit":commit,"file_count":len(files),
                      "archive_bytes":output.stat().st_size,"archive_sha256":hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__=="__main__":
    main()
