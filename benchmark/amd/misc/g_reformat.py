from lib import *
import hpc

wait_idle(tries=30)
for G, act, m, Kd in ((256, 32, 128, 7168), (128, 256, 512, 7168), (32, 1024, 1024, 4096)):
    tot = G * m
    xs = torch.rand(tot, Kd // 128, device=dev)
    seq = torch.full((G,), act, dtype=torch.int32, device=dev)
    cu = torch.arange(0, (G + 1) * m, m, dtype=torch.int32, device=dev)
    out = torch.zeros(Kd // 128, tot, device=dev)
    run(
        "reformat_x_scale",
        f"G={G} valid/grp={act} pad/grp={m} K={Kd}",
        "hpc reformat_x_scale",
        lambda: hpc.reformat_x_scale(xs, seq, cu, act, out),
        2 * G * act * (Kd // 128) * 4,
        "bytes = valid rows only (read+write); no AITER/FlyDSL equivalent",
    )
log("DONE")
