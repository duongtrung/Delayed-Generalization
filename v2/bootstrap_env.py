"""Populate a project-local venv from the exact installed Mac binary distributions, offline."""
from importlib import metadata
from pathlib import Path
import shutil
import sys
import sysconfig
import venv

from packaging.requirements import Requirement

ROOT=Path(__file__).resolve().parents[1]
env=ROOT/".venv"
if not (env/"pyvenv.cfg").exists():
    venv.EnvBuilder(with_pip=True,symlinks=True,system_site_packages=False).create(env)
cfg=env/"pyvenv.cfg"
cfg.write_text(cfg.read_text().replace("include-system-site-packages = true","include-system-site-packages = false"))
site=Path(sysconfig.get_path("purelib")).resolve()
target=env/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
pending=[Requirement(s) for s in (ROOT/"requirements.txt").read_text().splitlines() if s.strip()]
pending.append(Requirement("psutil==7.0.0"))
seen={}
while pending:
    req=pending.pop()
    if req.marker and not req.marker.evaluate():continue
    dist=metadata.distribution(req.name)
    name=dist.metadata["Name"].lower().replace("_","-")
    if req.specifier and dist.version not in req.specifier:
        raise RuntimeError(f"Installed {req.name} {dist.version} differs from {req.specifier}")
    if name in seen:continue
    seen[name]=dist.version
    for f in dist.files or []:
        src=Path(dist.locate_file(f))
        if not src.is_file() or "__pycache__" in src.parts or src.suffix==".pyc":continue
        rel=Path(f)
        if rel.is_absolute() or ".." in rel.parts:continue
        if not src.resolve().is_relative_to(site):continue
        dest=target/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or dest.stat().st_size!=src.stat().st_size:shutil.copy2(src,dest)
    pending.extend(Requirement(r) for r in dist.requires or [])
dest=ROOT/"experiments/v2-e1/environment.lock.txt"
dest.write_text("".join(f"{n}=={v}\n" for n,v in sorted(seen.items())))
print(f"{len(seen)} exact local distributions copied into {env}")
