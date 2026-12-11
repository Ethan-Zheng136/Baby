"""Restore the EMA of both learned parts; compile the actor after installing residuals."""
import os
import sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from openpi.models import gemmoe
from openpi.shared import nnx_utils
from openpi.training import config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from manager import init_manager, manager_apply
from atomic_executor import FrozenAtomicExecutor
from b_model import BANK_SHA, RESIDUAL, PlusBlock, load_policy
from study5 import ROOT,B,read,sha,checkpoint,write


def restore_ema(path, model):
    residual=nnx.state(model,RESIDUAL)
    params={"manager":init_manager(jax.random.key(42)),"residual":residual}
    train=read(B/"protocol.json")
    assert train["bank"]==BANK_SHA and train["steps"]==29547
    schedule=optax.warmup_cosine_decay_schedule(*train["lr"][:2],train["warmup"],train["steps"],end_value=train["lr"][2])
    opt=config.get_config("Atomic_libero").optimizer.create(schedule)
    template=jax.eval_shape(lambda p:(p,opt.init(p),p),params)
    leaves,tree=jax.tree.flatten(template[2])
    all_leaves=jax.tree.leaves(template)
    skip=len(all_leaves)-len(leaves)
    loaded=[]
    with path.open("rb") as f:
        for i,expected in enumerate(all_leaves):
            arr=np.load(f,allow_pickle=False)
            if arr.dtype==np.dtype("V2") and expected.dtype==jnp.bfloat16:arr=arr.view(np.dtype(jnp.bfloat16))
            assert arr.shape==expected.shape and arr.dtype==expected.dtype
            if i>=skip:
                assert np.isfinite(arr.astype(np.float32)).all()
                loaded.append(jax.device_put(arr))
        assert not f.read(1)
    ema=jax.tree.unflatten(tree,loaded)
    out=[np.asarray(v.value,dtype=np.float32) for k,v in ema["residual"].flat_state().items() if k[-2].endswith("_out")]
    assert len(out)==15 and any(x.any() for x in out)
    nnx.update(model,ema["residual"])
    applied=nnx.state(model,RESIDUAL)
    for x,y in zip(jax.tree.leaves(applied),jax.tree.leaves(ema["residual"]),strict=True):
        np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
    return ema["manager"]


class Arm:
    def __init__(self,path,tag):
        assert sha(path)==tag
        self.tag=tag
        self.policy=load_policy(B.parent,plus=True)
        gemmoe.GemmoeSparseMoeBlock=PlusBlock
        model=self.policy._act.__wrapped__.__self__
        self.weights=restore_ema(path,model)
        self.policy._act=nnx_utils.module_jit(model.act)
        self.executor=FrozenAtomicExecutor(self.policy)
        self.route=jax.jit(manager_apply)

    def infer(self, request):
        q=dict(request)
        assert q.pop("_arm")=="b5000"
        variant,step=int(q.pop("_variant")),int(q.pop("_replan"))
        history=np.asarray(q.pop("_history"),np.float32).reshape(1,23)
        if step==0:self.policy.reset()
        key=jax.random.fold_in(jax.random.fold_in(jax.random.key(10000),variant),step)
        prefix=self.executor.encode([q])
        alpha=np.asarray(self.route(self.weights,prefix.hidden,prefix.mask,history))
        keys=[]
        for j in range(32):
            ak=jax.random.split(jax.random.fold_in(key,j),4)[2]
            keys.append(np.asarray(jax.random.key_data(ak)))
            actions=self.executor.execute(prefix,alpha,ak)[0]
            if not np.array_equal(actions[0],actions[1]):break
        else:raise ValueError("32 flat action proposals")
        assert actions.shape==(10,7) and np.isfinite(actions).all()
        return dict(actions=actions,alpha=alpha[0],keys=np.stack(keys),tag=self.tag)


if __name__=="__main__":
    if sys.argv[1]=="smoke":
        from plus_windows import PlusWindows
        data=PlusWindows(B.parent,"train")
        raw=data[0]
        req={"observation/"+k:raw[k] for k in ("image","wrist_image","state")}
        req["prompt"]=raw["prompt"]
        state=np.asarray(req["observation/state"])
        req.update(_arm="b5000",_variant=0,_replan=0,_history=np.r_[state,state,np.zeros(7)])
        source=B/"early_validation/step-002500.npy"
        arm=Arm(source,read(B/"early_validation/checkpoint_002500.json")["checkpoint"]["sha256"])
        a,b=arm.infer(req),arm.infer(req)
        np.testing.assert_array_equal(a["actions"],b["actions"])
        np.testing.assert_array_equal(a["alpha"],b["alpha"])
        write(ROOT/"interface_smoke.json",dict(device=jax.default_backend(),step=2500,official_episodes=0,
              shape=list(a["actions"].shape),alpha=a["alpha"].tolist(),deterministic=True))
    else:
        pin=read(ROOT/"checkpoint.json")
        assert pin["step"]==5000 and pin["partition"]=="ema"
        p=Arm(checkpoint(5000),pin["sha256"])
        WebsocketPolicyServer(p,host="127.0.0.1",port=int(sys.argv[1]),metadata=dict(
              tag=p.tag,protocol=sha(ROOT/"protocol.json"),gpu=os.environ["VERIFIED_PHYSICAL_GPU"])).serve_forever()
