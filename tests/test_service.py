import io
import json
import tempfile
import unittest
from pathlib import Path

from gpa_predictor.audit import SYNTHETIC_PROFILE
from gpa_predictor.release import build_release,load_release
from gpa_predictor.service import Service

class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.tmp.name)
        cls.manifest=build_release(cls.path)
        cls.app=Service(cls.path)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def request(self,path,method="GET",payload=None,host="localhost"):
        data=json.dumps(payload).encode() if payload is not None else b""
        env={"REQUEST_METHOD":method,"PATH_INFO":path,"HTTP_HOST":host,
             "CONTENT_TYPE":"application/json","CONTENT_LENGTH":str(len(data)),"wsgi.input":io.BytesIO(data)}
        response=[]
        body=b"".join(self.app(env,lambda status,headers:response.extend([status,dict(headers)])))
        return int(response[0].split()[0]),response[1],body

    def test_release_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(build_release(tmp),self.manifest)

    def test_corrupted_release_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"manifest.json").write_bytes((self.path/"manifest.json").read_bytes())
            (path/"release.json").write_bytes((self.path/"release.json").read_bytes()+b" ")
            with self.assertRaises(ValueError):load_release(path)

    def test_health_and_metadata(self):
        for route in ("/healthz","/readyz","/api/health"):
            status,headers,body=self.request(route)
            self.assertEqual(status,200)
            self.assertEqual(json.loads(body)["release_id"],self.manifest["release_id"])
            self.assertEqual(headers["X-Content-Type-Options"],"nosniff")
        self.assertEqual(json.loads(self.request("/api/v1/model")[2]),self.manifest)

    def test_prediction_and_legacy_alias(self):
        result=json.loads(self.request("/api/v1/predict","POST",SYNTHETIC_PROFILE)[2])
        self.assertAlmostEqual(result["prediction"],self.app.research["default_prediction"]["prediction"])
        self.assertEqual(result,json.loads(self.request("/api/predict","POST",SYNTHETIC_PROFILE)[2]))
        self.assertEqual(self.request("/api/v1/predict","POST",{"Age":15})[0],400)
        self.assertEqual(self.request("/api/v1/predict")[0],405)

    def test_routes_privacy_and_metrics(self):
        self.assertEqual(self.request("/student_performance.csv")[0],404)
        self.assertEqual(self.request("/release/release.json")[0],404)
        self.assertEqual(self.request("/api/research",host="untrusted.example")[0],400)
        self.assertEqual(self.request("/")[0],200)
        self.assertEqual(self.request("/api/v1/research")[0],200)
        status,_,body=self.request("/metrics")
        self.assertEqual(status,200)
        self.assertIn(b"gpa_requests_total",body)
        self.assertNotIn(b"StudentID",body)
