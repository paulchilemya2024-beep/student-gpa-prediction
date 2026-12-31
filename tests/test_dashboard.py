import json
import threading
import unittest
from copy import deepcopy
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request,urlopen

from gpa_predictor.dashboard import load_research,make_handler,sql_summary
from gpa_predictor.audit import SYNTHETIC_PROFILE,explain
from gpa_predictor.data import load_dataset

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.research,cls.bundle=load_research()
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(cls.research,cls.bundle))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.base=f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()

    def get(self,path):
        with urlopen(self.base+path,timeout=5) as response:return response.read()

    def post(self,value):
        with urlopen(Request(self.base+"/api/predict",data=json.dumps(value).encode(),
                             headers={"Content-Type":"application/json"},method="POST"),timeout=5) as response:
            return json.load(response)

    def test_static_and_health(self):
        self.assertIn(b"Scenario simulator",self.get("/"))
        self.assertIn(b"renderPrediction",self.get("/app.js"))
        self.assertEqual(json.loads(self.get("/api/health"))["status"],"ok")

    def test_research_and_sql(self):
        r=json.loads(self.get("/api/research"))
        self.assertEqual(r["sql"]["n"],2392)
        self.assertAlmostEqual(r["sql"]["mean_gpa"],r["statistics"]["gpa"]["mean"])
        for k in ("attendance","study","tutoring","support"):
            self.assertEqual(sum(v["n"] for v in r["sql"][k]),2392)
        self.assertNotIn("rows",r)
        self.assertNotIn("model",r)

    def test_model_matches_actual(self):
        result=self.post(SYNTHETIC_PROFILE)
        self.assertAlmostEqual(result["prediction"],explain(self.bundle,SYNTHETIC_PROFILE)["prediction"])
        other={**SYNTHETIC_PROFILE,"Absences":20}
        self.assertNotEqual(result["prediction"],self.post(other)["prediction"])
        self.assertEqual(result["nominal_coverage"],.9)
        self.assertTrue(0<=result["interval"][0]<=result["prediction"]<=result["interval"][1]<=4)

    def test_invalid_and_private_routes(self):
        for value in ({"Age":17},{**SYNTHETIC_PROFILE,"GPA":3},{**SYNTHETIC_PROFILE,"Absences":99}):
            with self.assertRaises(HTTPError) as cm:self.post(value)
            self.assertEqual(cm.exception.code,400)
            cm.exception.close()
        for path in ("/student_performance.csv","/artifacts/v4/calibrated_model.json","/../README.md"):
            with self.assertRaises(HTTPError) as cm:self.get(path)
            self.assertEqual(cm.exception.code,404)
            cm.exception.close()
