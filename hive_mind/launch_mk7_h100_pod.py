"""Launch a self-terminating RunPod H100 80GB HBM3 pod to train ScienceBot Mk7-8B."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(r"C:\dt\hive_mind\.env")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
assert RUNPOD_API_KEY, "RUNPOD_API_KEY missing"
assert HF_TOKEN, "HF_TOKEN missing"

GQL_URL = f"https://api.runpod.io/graphql?api_key={RUNPOD_API_KEY}"


def gql(query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        GQL_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "SideQuestAI/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


MUTATION = """
mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    imageName
    costPerHr
    machineId
    machine {
      gpuDisplayName
    }
  }
}
"""

docker_cmd = (
    "bash -lc 'curl -fsSL -H \"Authorization: Bearer $HF_TOKEN\" "
    "https://huggingface.co/lamonster87/sciencebot-8b-gguf/resolve/main/pod_train_mk7.sh "
    "| tr -d \"\\r\" | bash'"
)

pod_input = {
    "cloudType": "ALL",
    "gpuCount": 1,
    "volumeInGb": 80,
    "containerDiskInGb": 60,
    "minVcpuCount": 8,
    "minMemoryInGb": 40,
    "gpuTypeId": "NVIDIA H100 80GB HBM3",
    "name": "sciencebot-mk7-8b-h100",
    "imageName": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
    "dockerArgs": docker_cmd,
    "ports": "22/tcp",
    "volumeMountPath": "/workspace",
    "env": [
        {"key": "HF_TOKEN", "value": HF_TOKEN},
        {"key": "RUNPOD_API_KEY", "value": RUNPOD_API_KEY},
        {"key": "MODEL_NAME", "value": "sciencebot-mk7-8b"},
        {"key": "HF_REPO_ID", "value": "lamonster87/sciencebot-8b-gguf"},
        {"key": "UPLOAD_MERGED_BF16", "value": "0"},
        {"key": "MAX_GRPO_MINUTES", "value": "35"},
    ],
}

print("Deploying NVIDIA H100 80GB HBM3 pod (trying COMMUNITY first for lowest $/hr, fallback ALL)...", flush=True)
pod = None
for ct in ("COMMUNITY", "ALL"):
    try:
        pod_input["cloudType"] = ct
        pod = gql(MUTATION, {"input": pod_input})["podFindAndDeployOnDemand"]
        break
    except Exception as exc:
        print(f"  cloudType={ct} unavailable ({exc}); trying fallback...", flush=True)
assert pod is not None, "Failed to deploy H100 pod on COMMUNITY or ALL"
pod_id = pod["id"]
print("POD_CREATED:", json.dumps(pod, indent=2), flush=True)

meta_path = Path(r"C:\dt\hive_mind\memory\training\mk7_active_pod.json")
meta_path.write_text(json.dumps(pod, indent=2), encoding="utf-8")

# Poll up to 90s for pod runtime to come online
for i in range(18):
    time.sleep(5)
    st = gql(
        """
        query($id: String!) {
          pod(input: {podId: $id}) {
            id desiredStatus costPerHr
            runtime { uptimeInSeconds gpus { id gpuUtilPercent memoryUtilPercent } }
          }
        }
        """,
        {"id": pod_id},
    )["pod"]
    rt = st.get("runtime")
    print(f"  t={(i+1)*5}s status={st.get('desiredStatus')} uptime={(rt or {}).get('uptimeInSeconds')} gpus={(rt or {}).get('gpus')}", flush=True)
    if rt and (rt.get("uptimeInSeconds") or 0) >= 15:
        break
