"""Launch a round script on Colab in the background, with the publish tokens from Colab Secrets.

Run in a NOTEBOOK CELL (Colab Secrets are readable only from the notebook kernel, not the terminal):

    %run /content/arcana/scripts/launch_round.py scripts/round7.sh

Secrets used if present (key icon in the left bar, notebook access on): HF_TOKEN (Hugging Face write token),
GH_TOKEN (GitHub fine-grained token, "Contents: write" on this repo only), and optionally CONHECIMENTO_HF (repo id of
the private magia-ai knowledge dataset, used by scripts/session_home.sh). They are passed only through the
process environment: never printed, logged or written to disk. Any round script works, e.g.:

    %run /content/arcana/scripts/launch_round.py scripts/session_home.sh   (log: /content/session_home.log)
 Without them the round still runs; publishing is
then done afterwards by the arcana-publish skill.
"""
import os
import subprocess
import sys
from pathlib import Path

script = sys.argv[1] if len(sys.argv) > 1 else "scripts/round6.sh"
log = Path("/content") / (Path(script).stem + ".log")
env = dict(os.environ)
env.setdefault("ROOT", "/content/drive/MyDrive/ASTARON_NEXUS")
env["PYTHONPATH"] = "/content/arcana/src:" + env.get("PYTHONPATH", "")
found = []
try:
    from google.colab import userdata
    for k in ("HF_TOKEN", "GH_TOKEN", "CONHECIMENTO_HF"):
        try:
            v = userdata.get(k)
            if v:
                env[k] = v
                found.append(k)
        except Exception:
            pass
except ImportError:
    pass
p = subprocess.Popen(["bash", script], cwd="/content/arcana", env=env, stdin=subprocess.DEVNULL,
                     stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
print(f"started {script} pid={p.pid} log={log} secrets={found or 'none'}")
