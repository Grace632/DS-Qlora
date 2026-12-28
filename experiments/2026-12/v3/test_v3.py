"""Fast offline contract tests. All generated cases live in temporary directories."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
import prepare
from common import DS, dump, read, records, signature
from evaluate import batch, messages
from matrix import plan
from review import DIMS, FLAGS, make, score
from train_v3 import launch, verify


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_group_quarantine(self):
        def item(i,q,link="",loc=""):
            return dict(id=i,question=q,answer="answer"+i,link=link,loc=loc,quote="",work="none",source="test")
        rows = [item("a","hold"),item("b","other","a"),item("c","dup"),item("d","dup"),
                item("e","new",loc="T001.txt:1"),item("f","different",loc="T001.txt:1")]
        parts, audit = prepare.partition(rows,["hold"],[],str.lower,set())
        self.assertEqual(set(audit["quarantine"]),set("abcd"))
        self.assertEqual(len({r["family"] for r in parts["train"]}),1)

    def test_full_rehearsal(self):
        # Random-looking deterministic strings exercise the larger-than-5k path without a release dataset.
        extra = self.root/"fake.jsonl"
        dump(extra,[{"编号":"fake"+str(n),"问题":signature(["q",n]),"回答":signature(["a",n])}
                    for n in range(1500)])
        args = argparse.Namespace(run="sim",input=None,extra=extra,reviewed=False,cutoff=1024)
        with patch.object(prepare,"RUNS",self.root):
            run = prepare.prepare(args)
        m = verify(run)
        self.assertEqual(m["input_count"],6080)
        self.assertEqual(m["plans"]["new5k"]["steps"],[313,625,938,1250])
        self.assertEqual(m["plans"]["rank16"]["rank"],16)
        self.assertEqual(m["splits"]["test"]["old_exact"],0)
        self.assertEqual(m["splits"]["val"]["old_exact"],0)
        train = {r["id"] for r in read(run/"data/train.json")}
        small = {r["id"] for r in read(run/"data/new5k.json")}
        self.assertTrue(small < train and len(small)==5000)
        self.assertLess(m["splits"]["ordinary"]["n"],len(train))
        for x,p in m["plans"].items():
            cfg = yaml.safe_load((run/f"{x}.yaml").read_text("utf-8"))
            self.assertEqual(cfg["dataset"],p["split"])
            self.assertEqual(cfg["lora_alpha"],2*p["rank"])
            self.assertEqual(cfg["save_steps"],p["steps"][-1])
        with self.assertRaisesRegex(ValueError,"禁止正式训练"):
            launch(run,"main",self.root,"train",4)
        for stage,n in dict(select=4,core=3,rag=2,prompt=2,topk=3,history=6,nll=4).items():
            jobs = plan(run,stage,self.root,"main",m["plans"]["main"]["steps"][1],None,"blind")
            self.assertEqual(len(jobs),n)
            for cmd in jobs:
                self.assertTrue(Path(cmd[1]).is_file())
        with self.assertRaises(ValueError):
            plan(run,"core",self.root,"main",0,None,"blind")
        dump(run/"data/train.json",[])
        with self.assertRaisesRegex(ValueError,"已变更"):
            verify(run)

    def test_blind(self):
        qs = prepare.questions()["dev"][:3]
        dump(self.root/"questions/dev.json",qs)
        def gen(ms,n):
            return dict(answer="示例回答",capped=False,output_tokens=4)
        meta = dict(questions=signature(qs),system="",k=0,budget=512,base="test",
                    greedy=True,repetition_penalty=1.08)
        for label in ("base","main"):
            path = self.root/f"results/dev/{label}.json"
            batch(path,meta,qs,None,gen,1)
            batch(path,meta,qs,None,gen)
            with self.assertRaises(ValueError):
                batch(path,dict(meta,budget=128),qs,None,gen)
        out = self.root/"review"
        make(self.root,"dev",["base","main"],out)
        rows = records(out/"blind.csv")
        self.assertEqual(len(rows),6)
        with self.assertRaises(ValueError):
            score(out,out/"blind.csv")
        with (out/"graded.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({**r,**dict.fromkeys(DIMS,"4"),"依据":"NA",**dict.fromkeys(FLAGS,"0")})
        self.assertEqual(score(out,out/"graded.csv")["main"]["mean_score"],80)
        self.assertEqual(len(messages("q","",[])),1)
        self.assertEqual(len(messages("q","system",[])),2)


if __name__ == "__main__":
    unittest.main()
