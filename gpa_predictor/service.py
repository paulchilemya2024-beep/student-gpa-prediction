"""V6 versioned WSGI service. Local development or Waitress serving."""
import argparse
import json
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from wsgiref.simple_server import WSGIRequestHandler, make_server

from .audit import explain
from .dashboard import MAX_BODY, STATIC
from .release import VERSION, load_release

ROUTES={"/":("index.html","text/html; charset=utf-8"),
        "/style.css":("style.css","text/css; charset=utf-8"),
        "/app.js":("app.js","text/javascript; charset=utf-8")}
PREDICT={"/api/predict","/api/v1/predict"}
RESEARCH={"/api/research","/api/v1/research"}
HEALTH={"/healthz","/api/health","/readyz"}
STATUSES={200:"OK",400:"Bad Request",404:"Not Found",405:"Method Not Allowed",
          413:"Payload Too Large",415:"Unsupported Media Type",500:"Internal Server Error"}
HEADERS=[("Cache-Control","no-store"),("X-Content-Type-Options","nosniff"),
         ("X-Frame-Options","DENY"),("Referrer-Policy","no-referrer"),
         ("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")]

class Service:
    def __init__(self,directory):
        self.manifest,self.research,self.bundle=load_release(directory)
        self.lock=threading.Lock();self.counts=Counter();self.seconds=Counter()

    def metrics(self):
        with self.lock:
            counters=dict(self.counts);seconds=dict(self.seconds)
        lines=["# TYPE gpa_requests_total counter"]
        for (route,status),v in sorted(counters.items()):
            lines.append(f'gpa_requests_total{{route="{route}",status="{status}"}} {v}')
        lines.append("# TYPE gpa_request_duration_seconds_sum counter")
        for route,v in sorted(seconds.items()):
            lines.append(f'gpa_request_duration_seconds_sum{{route="{route}"}} {v:.9f}')
        lines.extend(["# TYPE gpa_service_ready gauge","gpa_service_ready 1"])
        return "\n".join(lines)+"\n"

    def dispatch(self,environ):
        method=environ.get("REQUEST_METHOD","GET")
        path=environ.get("PATH_INFO","")
        # Reject unexpected hostnames; loopback-only intended access.
        host=environ.get("HTTP_HOST",environ.get("SERVER_NAME","localhost")).split(":")[0].lower()
        if host not in ("127.0.0.1","localhost"):
            return 400,{"error":"Invalid host"},"rejected"
        if path in PREDICT:
            if method!="POST":return 405,{"error":"POST required"},"predict"
            if environ.get("CONTENT_TYPE","").split(";")[0].strip().lower()!="application/json":
                return 415,{"error":"Send application/json"},"predict"
            try:length=int(environ.get("CONTENT_LENGTH","0"))
            except ValueError:return 400,{"error":"Invalid request size"},"predict"
            if not 0<length<=MAX_BODY:return 413,{"error":"Invalid request size"},"predict"
            try:
                profile=json.loads(environ["wsgi.input"].read(length))
                prediction=explain(self.bundle,profile)
                return 200,{**prediction,"release_id":self.manifest["release_id"]},"predict"
            except (ValueError,TypeError,UnicodeError):
                return 400,{"error":"Invalid profile; provide exactly the nine allowed fields"},"predict"
        if method!="GET":return 405,{"error":"GET required"},"other"
        if path in HEALTH:
            return 200,{"status":"ok","version":VERSION,"release_id":self.manifest["release_id"]},"health"
        if path in RESEARCH:return 200,self.research,"research"
        if path=="/api/v1/model":return 200,self.manifest,"model"
        if path=="/metrics":return 200,(self.metrics().encode(),"text/plain; version=0.0.4; charset=utf-8"),"metrics"
        if path in ROUTES:
            file,kind=ROUTES[path];return 200,((STATIC/file).read_bytes(),kind),"static"
        return 404,{"error":"Not found"},"other"

    def __call__(self,environ,start_response):
        start=time.perf_counter()
        try:status,data,route=self.dispatch(environ)
        except Exception:status,data,route=500,{"error":"Internal serving error"},"other"
        if isinstance(data,tuple):body,kind=data
        else:body=json.dumps(data,allow_nan=False).encode("utf-8");kind="application/json; charset=utf-8"
        with self.lock:
            self.counts[route,status]+=1
            self.seconds[route]+=time.perf_counter()-start
        start_response(f"{status} {STATUSES[status]}",HEADERS+[("Content-Type",kind),("Content-Length",str(len(body)))])
        return [body]

class QuietHandler(WSGIRequestHandler):
    def log_message(self,format,*args):pass

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release",default="artifacts/release");p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8765);p.add_argument("--server",choices=("dev","waitress"),default="dev")
    args=p.parse_args()
    app=Service(args.release)
    if args.server=="waitress":
        from waitress import serve
        serve(app,host=args.host,port=args.port,threads=4,channel_timeout=15,
              max_request_body_size=MAX_BODY,max_request_header_size=16384)
    else:
        if args.host!="127.0.0.1":p.error("Development server must bind to loopback")
        with make_server(args.host,args.port,app,handler_class=QuietHandler) as server:
            print(f"V6 research service: http://{args.host}:{args.port} ({app.manifest['release_id']})",flush=True)
            try:server.serve_forever()
            except KeyboardInterrupt:pass

if __name__=="__main__":
    main()
