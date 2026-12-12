"""Run one GPU lane: a list of steps (shell commands or waits on marker files), continuing past failures."""
import os, subprocess, sys, time

W = os.environ.get("CM4AI_OUT", "/kaggle/working")
CODE = f"{W}/code"


def run_lane(name, gpu, steps):
    log = open(f"{W}/logs/{name}.log", "a")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TQDM_DISABLE="1", PYTHONUNBUFFERED="1")
    for st in steps:
        if isinstance(st, tuple) and st[0] == "wait":
            path, limit = st[1], st[2] if len(st) > 2 else 14 * 3600
            fail = st[3] if len(st) > 3 else None
            t = time.time()
            while not os.path.exists(path) and time.time() - t < limit and not (fail and os.path.exists(fail)):
                time.sleep(30)
            print(f"{time.strftime('%H:%M:%S')} [{name}] waited {(time.time() - t) / 60:.0f} min for {os.path.basename(os.path.dirname(path)) or path}", flush=True)
            continue
        if isinstance(st, tuple) and st[0] == "touch":
            open(st[1], "w").close()
            continue
        fail_marker = None
        if isinstance(st, tuple) and st[0] == "cmd":
            st, fail_marker = st[1], st[2]
        t = time.time()
        print(f"{time.strftime('%H:%M:%S')} [{name}] start: {st[:160]}", flush=True)
        log.write(f"\n### {time.strftime('%H:%M:%S')} {st}\n"); log.flush()
        rc = subprocess.run(st, shell=True, cwd="/tmp", env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{time.strftime('%H:%M:%S')} [{name}] exit {rc} after {(time.time() - t) / 60:.0f} min", flush=True)
        if rc != 0:
            os.system("df -h /tmp /kaggle/working | tail -2; tail -3 " + f"{W}/logs/{name}.log | cut -c1-200")
            if fail_marker:
                open(fail_marker, "w").close()
    print(f"{time.strftime('%H:%M:%S')} [{name}] lane finished", flush=True)
