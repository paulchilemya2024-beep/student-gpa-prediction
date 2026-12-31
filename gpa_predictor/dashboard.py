"""V5 local research dashboard. Standard library only; never expose publicly."""
import argparse
import json
import math
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .audit import SYNTHETIC_PROFILE, explain, fit_calibrated
from .data import DataValidationError, load_dataset
from .experiments import SEED

ROOT=Path(__file__).resolve().parents[1]
STATIC=ROOT/"dashboard"
MAX_BODY=8192

def sql_summary(rows):
    """In-memory SQL analysis; export aggregates only, not input records."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE observations(gpa REAL, absences INTEGER, study REAL, tutoring INTEGER, support INTEGER)")
        conn.executemany("INSERT INTO observations VALUES(?,?,?,?,?)",[
            (r["GPA"],r["Absences"],r["StudyTimeWeekly"],r["Tutoring"],r["ParentalSupport"]) for r in rows])
        n,mean=conn.execute("SELECT COUNT(*),AVG(gpa) FROM observations").fetchone()
        result={"n":n,"mean_gpa":mean}
        queries={
            "attendance":("SELECT CAST(absences/5 AS INTEGER) AS band, COUNT(*), AVG(gpa) FROM observations GROUP BY band ORDER BY band",
                          ["0–4","5–9","10–14","15–19","20–24","25–29"]),
            "study":("SELECT MIN(CAST(study/5 AS INTEGER),3) AS band, COUNT(*), AVG(gpa) FROM observations GROUP BY band ORDER BY band",
                     ["0–<5","5–<10","10–<15","15–20"]),
            "tutoring":("SELECT tutoring,COUNT(*),AVG(gpa) FROM observations GROUP BY tutoring ORDER BY tutoring",["Code 0","Code 1"]),
            "support":("SELECT support,COUNT(*),AVG(gpa) FROM observations GROUP BY support ORDER BY support",[f"Code {i}" for i in range(5)]),
        }
        for key,(query,labels) in queries.items():
            result[key]=[{"label":labels[code],"n":count,"mean_gpa":avg} for code,count,avg in conn.execute(query)]
        return result

def load_research(root=ROOT):
    root=Path(root)
    rows,quality=load_dataset(root/"student_performance.csv")
    v2=json.loads((root/"docs/V2/statistics.json").read_text(encoding="utf-8"))
    v3=json.loads((root/"docs/V3/experiments.json").read_text(encoding="utf-8"))
    v4=json.loads((root/"docs/V4/audit.json").read_text(encoding="utf-8"))
    fingerprint=quality["sha256"]
    if any(report["dataset" if report is v2 else "data"]["sha256"]!=fingerprint for report in (v2,v3,v4)):
        raise ValueError("Dataset differs from committed research reports; regenerate reports before launching")
    bundle,_,_=fit_calibrated(rows,list(range(len(rows))),SEED+900)
    # Rebuild V4's final development model rather than trusting a stale artifact.
    checked=explain(bundle,SYNTHETIC_PROFILE)
    snapshot=v4["synthetic_example"]["explanation"]
    if (not math.isclose(checked["prediction"],snapshot["prediction"],abs_tol=1e-8) or
        not math.isclose(bundle["radius"],v4["final_development_fit"]["radius"],abs_tol=1e-8)):
        raise ValueError("Rebuilt model does not match the verified V4 snapshot")
    research={"quality":quality,"sql":sql_summary(rows),"statistics":{"gpa":v2["gpa"],"tests":v2["tests"]},
              "experiments":{"results":v3["results"],"ablation":v3["ridge_ablation_mae_delta"],
                             "curve":v3["learning_curve"],"selected":v3["selected_development_candidate"]},
              "audit":{"overall":v4["overall"],"groups":v4["groups"],"group_gaps":v4["group_gaps"],
                       "importance":v4["permutation_importance"],"nominal_coverage":v4["nominal_coverage"],
                       "minimum_group_n":v4["minimum_group_n"]},
              "default_profile":SYNTHETIC_PROFILE,"default_prediction":checked,
              "scope":"Previously explored educational research data; not a validated student decision tool."}
    return research,bundle

def make_handler(research,bundle):
    endpoints={"/":("index.html","text/html; charset=utf-8"),
               "/app.js":("app.js","text/javascript; charset=utf-8"),
               "/style.css":("style.css","text/css; charset=utf-8")}
    class Handler(BaseHTTPRequestHandler):
        def send_payload(self,status,payload,content_type):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(payload)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self,status,value):
            self.send_payload(status,json.dumps(value,allow_nan=False).encode("utf-8"),"application/json; charset=utf-8")

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=="/api/research":
                self.send_json(200,research)
            elif path=="/api/health":
                self.send_json(200,{"status":"ok","version":"0.5.0"})
            elif path in endpoints:
                name,kind=endpoints[path]
                self.send_payload(200,(STATIC/name).read_bytes(),kind)
            else:self.send_json(404,{"error":"Not found"})

        def do_POST(self):
            if urlsplit(self.path).path!="/api/predict":
                self.send_json(404,{"error":"Not found"});return
            if self.headers.get_content_type()!="application/json":
                self.send_json(415,{"error":"Send application/json"});return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=MAX_BODY:
                    self.send_json(413,{"error":"Invalid request size"});return
                profile=json.loads(self.rfile.read(length))
                self.send_json(200,explain(bundle,profile))
            except (ValueError,TypeError,UnicodeDecodeError,DataValidationError):
                self.send_json(400,{"error":"Invalid profile. Use the nine allowed fields and their documented ranges."})

        def log_message(self,fmt,*args):
            # Only fixed route/status info; never log body or query input.
            pass
    return Handler

def serve(port=8765):
    research,bundle=load_research()
    with ThreadingHTTPServer(("127.0.0.1",port),make_handler(research,bundle)) as server:
        print(f"Student GPA Predictor V5 running at http://127.0.0.1:{port}",flush=True)
        print("Local research only. Press Ctrl+C to stop.",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    serve(args.port)

if __name__=="__main__":
    main()
