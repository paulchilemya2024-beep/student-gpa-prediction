"""Build and validate an immutable V6 serving bundle from verified V4 evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .audit import explain, SYNTHETIC_PROFILE
from .dashboard import load_research

VERSION="0.6.0"

def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def build_release(output):
    research,bundle=load_research()
    payload={"research":research,"bundle":bundle}
    content=canonical(payload)
    digest=sha256(content)
    manifest={"schema_version":VERSION,"artifact_sha256":digest,
              "dataset_sha256":research["quality"]["sha256"],"model":"engineered_ridge",
              "release_id":f"v{VERSION}-{digest[:12]}","nominal_coverage":research["audit"]["nominal_coverage"]}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    # Manifest is written last; partial or mismatched writes fail closed.
    for name,data in (("release.json",content),("manifest.json",canonical(manifest))):
        tmp=output/(name+".tmp")
        tmp.write_bytes(data);tmp.replace(output/name)
    load_release(output)
    return manifest

def load_release(directory):
    path=Path(directory)
    manifest=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    content=(path/"release.json").read_bytes()
    digest=sha256(content)
    if (manifest["schema_version"]!=VERSION or manifest["artifact_sha256"]!=digest or
        manifest["release_id"]!=f"v{VERSION}-{digest[:12]}"):
        raise ValueError("Release manifest does not match artifact")
    data=json.loads(content)
    research,bundle=data["research"],data["bundle"]
    if research["quality"]["sha256"]!=manifest["dataset_sha256"]:
        raise ValueError("Release dataset fingerprint mismatch")
    example=explain(bundle,SYNTHETIC_PROFILE)
    expected=research["default_prediction"]
    if not (math.isclose(example["prediction"],expected["prediction"],abs_tol=1e-9) and
            all(math.isclose(a,b,abs_tol=1e-9) for a,b in zip(example["interval"],expected["interval"])) and
            example["nominal_coverage"]==manifest["nominal_coverage"]):
        raise ValueError("Release prediction smoke check failed")
    return manifest,research,bundle

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="artifacts/release")
    args=p.parse_args()
    print(json.dumps(build_release(args.output),indent=2))

if __name__=="__main__":
    main()
