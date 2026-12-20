"""Single-stream LIBERO client, compatible with the Baby policy interface."""
from pathlib import Path
import os
import sys
import json

from inference import Repair, bind_policy, episode_executor
from b_eval import Arm, checkpoint, read, ROOT, sha, WebsocketPolicyServer


class GradArm(Arm):
    def __init__(self, path):
        super().__init__(checkpoint(5000), read(ROOT/'checkpoint.json')['sha256'])
        self.base = self.executor
        self.repair = Repair(path)
        self.repair_digest = sha(path)
        self.bound = bind_policy(self.policy)
        self.current = None

    def infer(self, request):
        step = int(request['_replan'])
        variant = int(request['_variant'])
        if step == 0:
            self.choice, self.executor = episode_executor(
                self.base, self.bound, self.repair, request['observation/image'])
            print(json.dumps(dict(variant=variant, grad_rgb=self.choice)), flush=True)
            self.current = (variant, 0)
        if self.current != (variant, step):
            raise ValueError('Use one episode at a time and send _replan=0 at each reset.')
        reply = super().infer(request)
        self.current = (variant, step+1)
        reply.update(grad_rgb=self.choice, repair_sha256=self.repair_digest)
        return reply


if __name__ == '__main__':
    arm = GradArm(Path(sys.argv[1]))
    WebsocketPolicyServer(arm, host='127.0.0.1', port=int(sys.argv[2]),
                          metadata=dict(tag=arm.tag, protocol=sha(ROOT/'protocol.json'),
                                        gpu=os.environ['VERIFIED_PHYSICAL_GPU'],
                                        grad_rgb=arm.repair_digest)).serve_forever()
