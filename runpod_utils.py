"""Runpod helpers for Talk to this Poster.

Deploys the GPU pod and the Serverless vision endpoint straight from
config.yaml, finds the public URL, makes the booth QR code, and calls the
Serverless endpoint on behalf of the app.

Run from your laptop with RUNPOD_API_KEY set:

    python runpod_utils.py deploy             # pod from config.yaml, then URL + QR
    python runpod_utils.py status POD_ID      # pod state and public URL
    python runpod_utils.py wait POD_ID        # block until the app answers
    python runpod_utils.py qr URL             # save qr.png for the booth
    python runpod_utils.py serverless         # vLLM endpoint for Qwen2.5-VL
    python runpod_utils.py health ENDPOINT_ID # Serverless worker status
    python runpod_utils.py stop POD_ID
"""

import argparse
import base64
import io
import os
import time
from pathlib import Path

import httpx
import yaml
from PIL import Image

CONFIG_PATH = Path(__file__).parent / "config.yaml"
SERVERLESS_API = "https://api.runpod.ai/v2"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the project's YAML config.

    Args:
        path: Location of config.yaml.

    Returns:
        The parsed config.
    """
    return yaml.safe_load(Path(path).read_text())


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
) -> str:
    """Call a Runpod Serverless vLLM endpoint through its OpenAI-style API.

    Args:
        endpoint_id: Serverless endpoint ID.
        api_key: Runpod API key.
        model: Model name the endpoint serves.
        messages: OpenAI-format chat messages, images as data URLs.
        max_tokens: Longest reply to generate, in tokens.
        timeout: Seconds to wait before giving up.

    Returns:
        The reply text.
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
    return response.json()["choices"][0]["message"]["content"]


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


def connect_sdk():
    """Import the Runpod SDK and log in with RUNPOD_API_KEY.

    Returns:
        The runpod module, ready to call.
    """
    import runpod

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        raise SystemExit("Set RUNPOD_API_KEY first (Runpod console → Settings).")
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


def deploy_pod(config: dict) -> str:
    """Create the GPU pod from config.yaml, trying each GPU type in order.

    Args:
        config: Parsed config.yaml.

    Returns:
        The new pod's ID.
    """
    runpod = connect_sdk()
    pod = config["runpod"]["pod"]

    # Hand the Serverless settings to the pod when they are set locally
    env = {}
    if os.environ.get("VLM_ENDPOINT_ID"):
        env["VLM_ENDPOINT_ID"] = os.environ["VLM_ENDPOINT_ID"]
        env["RUNPOD_API_KEY"] = os.environ["RUNPOD_API_KEY"]

    for gpu in pod["gpu_types"]:
        try:
            created = runpod.create_pod(
                name=pod["name"],
                image_name=pod["image"],
                gpu_type_id=gpu,
                cloud_type=pod["cloud_type"],
                container_disk_in_gb=pod["container_disk_gb"],
                volume_in_gb=pod["volume_gb"],
                volume_mount_path="/workspace",
                ports=pod["ports"],
                docker_args=bootstrap_command(pod["repo_url"]),
                env=env or None,
            )
        except Exception as error:
            print(f"{gpu} not available ({error}). Trying the next GPU.")
            continue
        print(f"Created pod {created['id']} on {gpu}.")
        return created["id"]
    raise SystemExit("None of the GPUs in config.yaml are available right now.")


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


def main() -> None:
    """Run the command-line interface described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("deploy", help="create the pod and wait for the app")
    for name in ("status", "wait", "stop"):
        commands.add_parser(name).add_argument("pod_id")
    commands.add_parser("qr").add_argument("url")
    commands.add_parser("serverless", help="create the vLLM endpoint")
    commands.add_parser("health").add_argument("endpoint_id")
    args = parser.parse_args()

    config = load_config()
    port = config["app"]["port"]

    if args.command == "deploy":
        pod_id = deploy_pod(config)
        url = proxy_url(pod_id, port)
        print(f"Boot log on the pod: /workspace/bootstrap.log\nURL: {url}")
        if wait_for_app(url):
            make_qr(url)
    elif args.command == "status":
        pod = connect_sdk().get_pod(args.pod_id) or {}
        print(f"Status: {pod.get('desiredStatus', 'unknown')}")
        print(f"URL: {proxy_url(args.pod_id, port)}")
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
        api_key = os.environ.get("RUNPOD_API_KEY", "")
        print(endpoint_health(args.endpoint_id, api_key))


if __name__ == "__main__":
    main()
