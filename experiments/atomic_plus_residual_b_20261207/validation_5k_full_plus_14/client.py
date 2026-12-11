"""Run both frozen policies on the agreed variants using the existing Plus simulator."""
import os
import socket
import sys
import time
import plus_eval as env
from paired20 import Requests
from suite import ARMS, GPUS, HOST, MANIFEST, PROTOCOL, ROOT, check_pair, dest, read, sha, verify, write


def run(port, arm, gpu, chunk):
    assert socket.gethostname().split(".")[0]==HOST and gpu in GPUS and arm in ARMS
    assert os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["VERIFIED_PHYSICAL_GPU"]==str(gpu)
    env.ROOT=ROOT
    plan=read(PROTOCOL)
    token=sha(PROTOCOL)
    assert sha(env.Path(env.__file__))==plan["rollout_code"] and sha(MANIFEST)==plan["manifest"]
    ws=env.websocket_client_policy.WebsocketClientPolicy("127.0.0.1",port)
    meta=ws.get_server_metadata()
    bank=arm==ARMS[0]
    assert (meta["gpu"],meta["tag"],meta["protocol"])==(str(gpu),plan["reference"] if bank else plan["ema5"],
            plan["reference_protocol"] if bank else plan["server5_protocol"])
    if bank: assert meta["arm"]=="final"
    mapping=read(MANIFEST)["variants"]
    suites={}
    for j in plan["chunks"][chunk]:
        row=plan["rows"][j]; name=row["suite"]; i=row["index"]
        if name not in suites: suites[name]=env.benchmark.get_benchmark_dict()[name](0)
        suite=suites[name]
        assert len(suite.tasks)==plan["sizes"][name] and suite.tasks[i].name==row["name"]
        assert list(mapping[name][row["name"]])==[row["task"],row["category"]]
        path=dest(row,arm)
        if path.exists(): rec=read(path)
        else:
            requests=Requests(ws,arm)
            start=time.monotonic()
            rec=env.rollout((name,suite,i,row["category"],plan["limits"][name]),i,arm,requests)
            rec.update(first_action=requests.first,seconds=time.monotonic()-start,host=HOST,gpu=gpu,
                       egl_ordinal=int(os.environ["VERIFIED_EGL_ORDINAL"]),task=row["task"])
        verify(row,rec,arm,gpu,token,plan)
        if not bank: check_pair(read(dest(row,ARMS[0])),rec)
        if not path.exists(): write(path,rec)
        print(name,i,arm,rec["success"],round(rec["seconds"],1),flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
