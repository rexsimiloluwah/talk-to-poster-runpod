"""Runpod helpers for Talk to this Poster.

Deploys the GPU pod and the Serverless vision endpoint straight from
config.yaml, finds the public URL, makes the booth QR code, drives the pod
over SSH, and calls the Runpod API on behalf of the app (Serverless chat,
endpoint health, and this pod's price for the Runpod Live tab).

Run from your laptop. The API key comes from RUNPOD_API_KEY, or from the
project's .env file when that variable is not set:

    python runpod_utils.py deploy             # pod that clones and serves
    python runpod_utils.py deploy --ssh       # bare pod you drive over SSH
    python runpod_utils.py list               # your pods and what they cost
    python runpod_utils.py status POD_ID      # state, GPU, price, URL, SSH
    python runpod_utils.py ssh POD_ID         # print the SSH command
    python runpod_utils.py push POD_ID        # rsync this folder to the pod
    python runpod_utils.py run POD_ID "cmd"   # run a command on the pod
    python runpod_utils.py wait POD_ID        # block until the app answers
    python runpod_utils.py qr URL             # save qr.png for the booth
    python runpod_utils.py serverless         # vLLM endpoint for Qwen2.5-VL
    python runpod_utils.py health ENDPOINT_ID # Serverless worker status
    python runpod_utils.py stop POD_ID
"""

import argparse
import base64
import io
import ipaddress
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import httpx
import yaml
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
ENV_PATH = PROJECT_DIR / ".env"
SERVERLESS_API = "https://api.runpod.ai/v2"
REMOTE_DIR = "/workspace/poster"
SSH_KEY = Path.home() / ".ssh" / "id_ed25519"

# Never ship secrets, scratch files, caches or logs to the pod
PUSH_EXCLUDES = [
    ".env",
    ".env.*",
    ".gauntlet",
    ".git",
    ".claude",
    ".DS_Store",
    "__pycache__",
    "*.pyc",
    ".venv",
    "venv",
    "hf_cache",
    "*.log",
    "app.pid",
    "qr.png",
]


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the project's YAML config.

    Args:
        path: Location of config.yaml.

    Returns:
        The parsed config.
    """
    return yaml.safe_load(Path(path).read_text())


def read_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    """Parse KEY=VALUE lines from a .env file, without printing anything.

    Args:
        path: Location of the .env file.

    Returns:
        The variables in the file, or an empty dict if there is no file.
    """
    values = {}
    if not Path(path).is_file():
        return values
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        values[key] = value.strip().strip("'\"")
    return values


def load_api_key() -> str:
    """Find the Runpod API key, falling back to the project's .env file.

    The key is put in this process's environment only, so later calls
    see it; it is never printed.

    Returns:
        The API key, or an empty string if none is set anywhere.
    """
    if not os.environ.get("RUNPOD_API_KEY"):
        key = read_env_file().get("RUNPOD_API_KEY", "")
        if key:
            os.environ["RUNPOD_API_KEY"] = key
    return os.environ.get("RUNPOD_API_KEY", "")


def proxy_url(pod_id: str, port: int) -> str:
    """Build the public HTTPS link Runpod gives a pod's HTTP port.

    Args:
        pod_id: Runpod pod ID.
        port: Port exposed as HTTP on the pod.

    Returns:
        The proxy URL, which phones can open directly.
    """
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def describe_hardware(gpu_name: str | None) -> str:
    """Say what the app is running on, using the env Runpod sets in a pod.

    Args:
        gpu_name: CUDA device name, or None when there is no GPU.

    Returns:
        A short label such as "NVIDIA L40S · Runpod pod abc123 · EU-RO-1".
    """
    parts = [gpu_name or "no GPU (mock mode)"]
    if os.environ.get("RUNPOD_POD_ID"):
        parts.append(f"Runpod pod {os.environ['RUNPOD_POD_ID']}")
    if os.environ.get("RUNPOD_DC_ID"):
        parts.append(os.environ["RUNPOD_DC_ID"])
    return " · ".join(parts)


def image_to_data_url(image: Image.Image) -> str:
    """Encode an image as a base64 JPEG data URL for an OpenAI-style API.

    Args:
        image: Image to encode.

    Returns:
        A data URL holding the JPEG bytes.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def serverless_chat(
    endpoint_id: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: float,
) -> tuple[str, int]:
    """Call a Runpod Serverless vLLM endpoint through its OpenAI-style API.

    Args:
        endpoint_id: Serverless endpoint ID.
        api_key: Runpod API key.
        model: Model name the endpoint serves.
        messages: OpenAI-format chat messages, images as data URLs.
        max_tokens: Longest reply to generate, in tokens.
        timeout: Seconds to wait before giving up.

    Returns:
        The reply text and the number of tokens generated.
    """
    response = httpx.post(
        f"{SERVERLESS_API}/{endpoint_id}/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    text = body["choices"][0]["message"]["content"]
    tokens = (body.get("usage") or {}).get("completion_tokens") or 0
    return text, int(tokens)


def endpoint_health(endpoint_id: str, api_key: str) -> dict:
    """Ask a Serverless endpoint how many workers and jobs it has.

    Args:
        endpoint_id: Serverless endpoint ID.
        api_key: Runpod API key.

    Returns:
        The endpoint's health report (workers and jobs by state).
    """
    response = httpx.get(
        f"{SERVERLESS_API}/{endpoint_id}/health",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def pod_cost_per_hr(pod_id: str, api_key: str, timeout: float = 8) -> float:
    """Ask the Runpod API what a pod costs per hour.

    Tries the REST API first, then the GraphQL API, since a pod's own
    injected key may be allowed on only one of them.

    Args:
        pod_id: Runpod pod ID.
        api_key: Runpod API key (the pod's own RUNPOD_API_KEY works).
        timeout: Seconds to wait for each request.

    Returns:
        The price in US dollars per hour.

    Raises:
        RuntimeError: If no API reported a price.
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    errors = []

    # REST: v2 (the SDK's) calls the field cost, v1 calls it costPerHr
    rest_calls = [
        (f"https://api.runpod.io/v2/pods/{pod_id}", "cost"),
        (f"https://rest.runpod.io/v1/pods/{pod_id}", "costPerHr"),
    ]
    for url, field in rest_calls:
        try:
            response = httpx.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            cost = float(response.json().get(field) or 0)
            if cost > 0:
                return cost
            errors.append(f"{url}: no {field}")
        except Exception as error:
            errors.append(f"{url}: {type(error).__name__}")

    # GraphQL as a last resort
    query = f'query {{ pod(input: {{podId: "{pod_id}"}}) {{ costPerHr }} }}'
    try:
        response = httpx.post(
            "https://api.runpod.io/graphql",
            headers=headers,
            json={"query": query},
            timeout=timeout,
        )
        response.raise_for_status()
        pod = (response.json().get("data") or {}).get("pod") or {}
        cost = float(pod.get("costPerHr") or 0)
        if cost > 0:
            return cost
        errors.append("graphql: no costPerHr")
    except Exception as error:
        errors.append(f"graphql: {type(error).__name__}")
    raise RuntimeError("; ".join(errors))


def connect_sdk() -> ModuleType:
    """Import the Runpod SDK and log in with the project's API key.

    Returns:
        The runpod module, ready to call.
    """
    import runpod

    api_key = load_api_key()
    if not api_key:
        raise SystemExit(
            "Set RUNPOD_API_KEY or add it to .env "
            "(Runpod console → Settings → API Keys)."
        )
    runpod.api_key = api_key
    return runpod


def bootstrap_command(repo_url: str) -> str:
    """Build the pod's start command: clone, install and serve, hands-free.

    Runpod's own /start.sh keeps running in the background, so SSH, Jupyter
    and the web terminal still work for debugging.

    Args:
        repo_url: Public Git URL of this project.

    Returns:
        A shell command for the container to run at boot.
    """
    return (
        "bash -c '/start.sh & "
        "cd /workspace && "
        f"(test -d poster || git clone {repo_url} poster) && "
        "cd poster && git pull --ff-only; "
        "bash scripts/bootstrap.sh > /workspace/bootstrap.log 2>&1; "
        "sleep infinity'"
    )


def serverless_env() -> dict[str, str]:
    """Collect the Serverless settings to hand to the pod, if set locally.

    Returns:
        VLM_ENDPOINT_ID and RUNPOD_API_KEY when an endpoint is configured,
        otherwise an empty dict.
    """
    if not os.environ.get("VLM_ENDPOINT_ID"):
        return {}
    return {
        "VLM_ENDPOINT_ID": os.environ["VLM_ENDPOINT_ID"],
        "RUNPOD_API_KEY": load_api_key(),
    }


def create_first_available(
    runpod: ModuleType,
    spec: dict,
    clouds: list[str],
    docker_args: str | None,
    env: dict[str, str],
) -> str:
    """Create a pod on the first cloud and GPU type that has capacity.

    Args:
        runpod: The logged-in runpod module.
        spec: The runpod.pod section of config.yaml.
        clouds: Cloud types to try in order, e.g. ["SECURE", "ALL"].
        docker_args: Start command, or None to keep the image's own.
        env: Environment variables for the container.

    Returns:
        The new pod's ID.
    """
    for cloud in clouds:
        for gpu in spec["gpu_types"]:
            try:
                created = runpod.create_pod(
                    name=spec["name"],
                    image_name=spec["image"],
                    gpu_type_id=gpu,
                    cloud_type=cloud,
                    container_disk_in_gb=spec["container_disk_gb"],
                    volume_in_gb=spec["volume_gb"],
                    volume_mount_path="/workspace",
                    ports=spec["ports"],
                    docker_args=docker_args,
                    env=env or None,
                )
            except Exception as error:
                print(f"{gpu} ({cloud} cloud) not available: {error}")
                continue
            print(f"Created pod {created['id']} on {gpu} ({cloud} cloud).")
            return created["id"]
    raise SystemExit("None of the GPUs in config.yaml are available right now.")


def deploy_pod(config: dict) -> str:
    """Create the GPU pod that clones this repo and serves the app at boot.

    Args:
        config: Parsed config.yaml.

    Returns:
        The new pod's ID.
    """
    spec = config["runpod"]["pod"]
    return create_first_available(
        connect_sdk(),
        spec,
        clouds=[spec["cloud_type"]],
        docker_args=bootstrap_command(spec["repo_url"]),
        env=serverless_env(),
    )


def deploy_ssh_pod(config: dict, key_path: Path = SSH_KEY) -> str:
    """Create a bare GPU pod that you fill and start over SSH.

    The pod keeps the image's own start script, which authorises the
    public key passed in PUBLIC_KEY. Secure Cloud is tried first.

    Args:
        config: Parsed config.yaml.
        key_path: Private SSH key whose .pub twin the pod should accept.

    Returns:
        The new pod's ID.
    """
    public_key = Path(f"{key_path}.pub").read_text().strip()
    env = {"PUBLIC_KEY": public_key, **serverless_env()}
    return create_first_available(
        connect_sdk(),
        config["runpod"]["pod"],
        clouds=["SECURE", "ALL"],
        docker_args=None,
        env=env,
    )


def ssh_endpoint(pod: dict) -> tuple[str, int] | None:
    """Find the public IP and port that map to a pod's SSH port 22.

    Args:
        pod: Pod record from the Runpod API (runpod.get_pod).

    Returns:
        The host and port, or None while the pod has no public SSH yet.
    """
    direct = (pod.get("ssh") or {}).get("direct") or {}
    if direct.get("host") and direct.get("port"):
        return direct["host"], int(direct["port"])

    # Otherwise look through the runtime port map for a public 22/tcp
    for port in (pod.get("runtime") or {}).get("ports") or []:
        if int(port.get("private") or 0) != 22 or not port.get("public"):
            continue
        if port.get("type", "tcp") != "tcp" or not port.get("ip"):
            continue
        if port.get("isIpPublic") is False:
            continue
        if ipaddress.ip_address(port["ip"]).is_private:
            continue
        return port["ip"], int(port["public"])
    return None


def ssh_args(host: str, port: int, key_path: Path = SSH_KEY) -> list[str]:
    """Build the ssh command line for a pod, without the remote command.

    Args:
        host: Pod's public IP.
        port: Public port mapped to the pod's port 22.
        key_path: Private SSH key to log in with.

    Returns:
        The ssh arguments, ready for subprocess.
    """
    return [
        "ssh",
        "-i",
        str(key_path),
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ServerAliveInterval=30",
        f"root@{host}",
    ]


def find_ssh(pod_id: str, wait_seconds: float = 0) -> tuple[str, int]:
    """Look up a pod's SSH endpoint, optionally waiting for it to appear.

    Args:
        pod_id: Runpod pod ID.
        wait_seconds: How long to keep polling; 0 checks once.

    Returns:
        The host and port for SSH.
    """
    runpod = connect_sdk()
    deadline = time.time() + wait_seconds
    while True:
        pod = runpod.get_pod(pod_id)
        if pod is None:
            raise SystemExit(f"Pod {pod_id} not found.")
        found = ssh_endpoint(pod)
        if found:
            return found
        if time.time() >= deadline:
            raise SystemExit(
                f"Pod {pod_id} has no public SSH port yet "
                f"(status {pod.get('status', 'unknown')}). Is it running "
                "with 22/tcp exposed?"
            )
        print(f"Waiting for SSH on {pod_id} ({pod.get('status')})...")
        time.sleep(10)


def remote_shell(command: str, cwd: str = REMOTE_DIR) -> str:
    """Wrap a command so it runs with the pod's Runpod env, in the project.

    SSH sessions do not load the variables Runpod injects (RUNPOD_POD_ID,
    RUNPOD_API_KEY, ...), so source them from /etc/rp_environment first.

    Args:
        command: Shell command to run on the pod.
        cwd: Directory to run it in, when it exists.

    Returns:
        A single string for ssh to hand to the remote shell.
    """
    script = (
        "[ -f /etc/rp_environment ] && . /etc/rp_environment; "
        "export PYTHONUNBUFFERED=1; "
        f"cd {shlex.quote(cwd)} 2>/dev/null || cd /workspace; "
        f"{command}"
    )
    return f"bash -c {shlex.quote(script)}"


def run_on_pod(pod_id: str, command: str) -> int:
    """Run a shell command on the pod over SSH, streaming its output.

    Args:
        pod_id: Runpod pod ID.
        command: Shell command to run in /workspace/poster.

    Returns:
        The command's exit code.
    """
    host, port = find_ssh(pod_id)
    ssh = ssh_args(host, port) + [remote_shell(command)]
    return subprocess.run(ssh).returncode


def push_project(pod_id: str, dest: str = REMOTE_DIR) -> None:
    """Copy this project to the pod, leaving secrets and scratch behind.

    Uses rsync (installing it on the pod if needed), and falls back to
    streaming a tar archive over SSH.

    Args:
        pod_id: Runpod pod ID.
        dest: Folder on the pod to copy into.
    """
    host, port = find_ssh(pod_id)
    ssh = ssh_args(host, port)

    # Make sure the folder and rsync exist on the pod
    prepare = (
        f"mkdir -p {shlex.quote(dest)} && (command -v rsync >/dev/null || "
        "(apt-get update -qq && apt-get install -y -qq rsync >/dev/null))"
    )
    subprocess.run(ssh + [prepare], check=False)

    # Sync with rsync over the same SSH options
    excludes = [f"--exclude={pattern}" for pattern in PUSH_EXCLUDES]
    rsync = [
        "rsync",
        "-az",
        *excludes,
        "-e",
        shlex.join(ssh[:-1]),
        f"{PROJECT_DIR}/",
        f"{ssh[-1]}:{dest}/",
    ]
    if subprocess.run(rsync).returncode == 0:
        print(f"Pushed {PROJECT_DIR.name} to {pod_id}:{dest}")
        return

    # Fall back to tar over SSH
    print("rsync failed; copying with tar over SSH instead.")
    tar = ["tar", "-czf", "-"]
    tar += [f"--exclude={pattern}" for pattern in PUSH_EXCLUDES]
    tar += ["-C", str(PROJECT_DIR), "."]
    folder = shlex.quote(dest)
    unpack = f"mkdir -p {folder} && tar -xzf - -C {folder}"
    packer = subprocess.Popen(
        tar,
        stdout=subprocess.PIPE,
        env={**os.environ, "COPYFILE_DISABLE": "1"},
    )
    result = subprocess.run(ssh + [unpack], stdin=packer.stdout)
    packer.wait()
    if result.returncode != 0:
        raise SystemExit("Copying to the pod failed.")
    print(f"Pushed {PROJECT_DIR.name} to {pod_id}:{dest}")


def describe_pod(pod: dict, port: int) -> dict:
    """Pick the fields worth showing from a pod record.

    Args:
        pod: Pod record from the Runpod API.
        port: The app's HTTP port.

    Returns:
        A flat dict of id, status, GPU, price, datacenter, uptime, URL and
        SSH command (no secrets).
    """
    gpu = pod.get("gpu") or {}
    found = ssh_endpoint(pod)
    uptime = (pod.get("runtime") or {}).get("uptime")
    return {
        "pod_id": pod.get("id"),
        "name": pod.get("name"),
        "status": pod.get("status") or pod.get("desiredStatus"),
        "gpu": f"{gpu.get('count', 1)}x {gpu['id']}" if gpu.get("id") else None,
        "cost_per_hr": pod.get("cost") or pod.get("costPerHr"),
        "datacenter": pod.get("dataCenterId"),
        "uptime_s": uptime,
        "url": proxy_url(pod["id"], port),
        "ssh": shlex.join(ssh_args(*found)) if found else None,
    }


def wait_for_app(url: str, timeout: float = 1800) -> bool:
    """Poll the public URL until the Gradio app answers.

    Args:
        url: Public URL of the app.
        timeout: Seconds to wait before giving up.

    Returns:
        True once the app is up, False if it timed out.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=10)
            if response.status_code == 200 and "gradio" in response.text:
                return True
        except httpx.HTTPError:
            pass
        print(f"Waiting for {url} (models download on first boot)...")
        time.sleep(15)
    return False


def make_qr(url: str, path: str = "qr.png") -> None:
    """Save a large QR code for the booth and print it in the terminal.

    Args:
        url: Link the QR code should open.
        path: Where to save the PNG.
    """
    import qrcode

    code = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=20,
        border=2,
    )
    code.add_data(url)
    code.make_image().save(path)
    code.print_ascii(invert=True)
    print(f"Saved {path} for {url}")


def deploy_serverless(config: dict) -> str:
    """Create the vLLM Serverless endpoint for the vision model.

    Args:
        config: Parsed config.yaml.

    Returns:
        The new endpoint's ID.
    """
    runpod = connect_sdk()
    spec = config["runpod"]["serverless"]

    # A template holds the worker image and env; template names must be unique
    template = runpod.create_template(
        name=f"{spec['name']}-{int(time.time())}",
        image_name=spec["image"],
        container_disk_in_gb=spec["container_disk_gb"],
        env=spec["env"],
        is_serverless=True,
    )
    endpoint = runpod.create_endpoint(
        name=spec["name"],
        template_id=template["id"],
        gpu_ids=spec["gpu_ids"],
        workers_min=spec["workers_min"],
        workers_max=spec["workers_max"],
        idle_timeout=spec["idle_timeout"],
        flashboot=spec["flashboot"],
    )
    print(f"Created endpoint {endpoint['id']}. On the pod, run:")
    print(f"  export VLM_ENDPOINT_ID={endpoint['id']} RUNPOD_API_KEY=<key>")
    print("  bash scripts/start.sh")
    return endpoint["id"]


def build_parser() -> argparse.ArgumentParser:
    """Describe the command-line interface.

    Returns:
        The argument parser with one subcommand per action.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 2)[2],
    )
    commands = parser.add_subparsers(dest="command", required=True)

    # Pods
    deploy = commands.add_parser(
        "deploy",
        help="create the pod (clones the repo and serves the app at boot)",
    )
    deploy.add_argument(
        "--ssh",
        action="store_true",
        help="bare pod with your ~/.ssh/id_ed25519.pub authorised and no "
        "bootstrap; Secure Cloud first, then any cloud",
    )
    commands.add_parser("list", help="list your pods with GPU and $/hr")
    pod_commands = {
        "status": "show state, GPU, price, URL and SSH command",
        "wait": "block until the app answers on the public URL",
        "stop": "stop the pod (the volume keeps the models)",
        "ssh": "print the SSH command for the pod",
    }
    for name, help_text in pod_commands.items():
        commands.add_parser(name, help=help_text).add_argument("pod_id")
    push = commands.add_parser(
        "push",
        help=f"rsync this project to {REMOTE_DIR} (skips .env and scratch)",
    )
    push.add_argument("pod_id")
    push.add_argument("--dest", default=REMOTE_DIR, help="folder on the pod")
    run = commands.add_parser(
        "run",
        help=f"run a shell command on the pod in {REMOTE_DIR}, streaming "
        "its output",
    )
    run.add_argument("pod_id")
    run.add_argument("remote_command", help="command, quoted as one string")

    # Booth and Serverless
    commands.add_parser("qr", help="save qr.png for a URL").add_argument("url")
    commands.add_parser("serverless", help="create the vLLM endpoint")
    commands.add_parser(
        "health",
        help="show a Serverless endpoint's workers and jobs",
    ).add_argument("endpoint_id")
    return parser


def main() -> None:
    """Run the command-line interface described in the module docstring."""
    args = build_parser().parse_args()
    config = load_config()
    port = config["app"]["port"]

    if args.command == "deploy" and args.ssh:
        pod_id = deploy_ssh_pod(config)
        host, ssh_port = find_ssh(pod_id, wait_seconds=900)
        print(f"SSH: {shlex.join(ssh_args(host, ssh_port))}")
        print(f"URL once the app runs: {proxy_url(pod_id, port)}")
        print(f"Next: python runpod_utils.py push {pod_id}")
    elif args.command == "deploy":
        pod_id = deploy_pod(config)
        url = proxy_url(pod_id, port)
        print(f"Boot log on the pod: /workspace/bootstrap.log\nURL: {url}")
        if wait_for_app(url):
            make_qr(url)
    elif args.command == "list":
        for pod in connect_sdk().get_pods():
            print(json.dumps(describe_pod(pod, port)))
    elif args.command == "status":
        pod = connect_sdk().get_pod(args.pod_id)
        if pod is None:
            raise SystemExit(f"Pod {args.pod_id} not found.")
        for key, value in describe_pod(pod, port).items():
            print(f"{key:>12}: {value}")
    elif args.command == "ssh":
        print(shlex.join(ssh_args(*find_ssh(args.pod_id))))
    elif args.command == "push":
        push_project(args.pod_id, args.dest)
    elif args.command == "run":
        sys.exit(run_on_pod(args.pod_id, args.remote_command))
    elif args.command == "wait":
        url = proxy_url(args.pod_id, port)
        if wait_for_app(url):
            print(f"Up: {url}")
    elif args.command == "stop":
        connect_sdk().stop_pod(args.pod_id)
        print(f"Stopped pod {args.pod_id}. The volume keeps the models.")
    elif args.command == "qr":
        make_qr(args.url)
    elif args.command == "serverless":
        deploy_serverless(config)
    elif args.command == "health":
        print(endpoint_health(args.endpoint_id, load_api_key()))


if __name__ == "__main__":
    main()
