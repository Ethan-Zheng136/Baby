import hashlib
import os
import socket
import sys
import time
import numpy as np
import plus_eval as env
from study20 import BASE,ROOT,compare,read,sha,write


class Requests:
    def __init__(self,ws,arm):
        self.ws,self.arm,self.first=ws,arm,None

    def infer(self,q):
        if self.arm=="bank20k":
            q=dict(q,_arm="final")
        ans=self.ws.infer(q)
        x=np.ascontiguousarray(ans["actions"]); route=np.asarray(ans["alpha"])
        assert x.shape==(10,7) and np.isfinite(x).all()
        assert route.shape==(5,) and np.isfinite(route).all() and (route>=0).all() and route.sum()<=1.00001
        if self.first is None:
            self.first=hashlib.sha256(x.dtype.str.encode()+repr(x.shape).encode()+x.tobytes()).hexdigest()
        return ans


def main(port,arm,g):
    env.ROOT=ROOT
    plan=read(ROOT/"protocol.json")
    token=sha(ROOT/"protocol.json")
    assert sha(env.SPEC)==plan["manifest"] and sha(env.Path(env.__file__))==plan["rollout_code"]
    host=socket.gethostname().split(".")[0]
    assert g in (5,6) and os.environ["CUDA_VISIBLE_DEVICES"]==str(g)
    assert read(ROOT/f"owner-{g}/host.json")["host"]==host
    assert sha(BASE/"protocol.json")==plan["reference_protocol"]
    tag=plan["reference"] if arm=="bank20k" else read(ROOT/"checkpoint.json")["sha256"]
    ws=env.websocket_client_policy.WebsocketClientPolicy("127.0.0.1",port)
    meta=ws.get_server_metadata()
    assert meta["tag"]==tag and meta["gpu"]==str(g)
    assert meta["protocol"]==(plan["reference_protocol"] if arm=="bank20k" else token)
    if arm=="bank20k":assert meta["arm"]=="final"
    suite=env.benchmark.get_benchmark_dict()[plan["suite"]](0)
    manifest=read(env.SPEC)["variants"][plan["suite"]]
    assert len(suite.tasks)==2519
    start_row, stop_row = (int(os.environ[k]) for k in ("PANEL_START","PANEL_STOP"))
    assert host=="discover-01" and g==5 and 0<=start_row<stop_row<=500
    for case in plan["rows"][start_row:stop_row]:
        i=case["index"]; task=suite.tasks[i]
        assert task.name==case["name"] and list(manifest[task.name])==[case["task"],case["category"]]
        path=ROOT/"episodes"/str(i)/(arm+".json")
        if path.exists():
            out=read(path)
        else:
            rec=Requests(ws,arm)
            start=time.monotonic()
            out=env.rollout((plan["suite"],suite,i,case["category"],plan["cap"]),i,arm,rec)
            out.update(first_action=rec.first,seconds=time.monotonic()-start,gpu=g,host=host,task=case["task"])
        assert out["tag"]==tag and out["arm"]==arm and out["protocol"]==token and out["variant"]==i
        assert out["host"]==host and out["gpu"]==g
        if arm=="b20000":compare(read(path.parent/"bank20k.json"),out)
        if not path.exists():write(path,out)
        print(arm,i,out["success"],round(out["seconds"],1),flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
