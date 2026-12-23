# SPDX-License-Identifier: Apache-2.0
"""Verify the model ID and an actual Responses turn."""
import argparse
import json
import os
import urllib.request


parser = argparse.ArgumentParser()
parser.add_argument("base_url")
args = parser.parse_args()
base = args.base_url.rstrip("/")
if not base.endswith("/v1"):
    base += "/v1"
headers = {"Content-Type": "application/json"}
if api_key := os.environ.get("VLLM_API_KEY"):
    headers["Authorization"] = f"Bearer {api_key}"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data, headers)
    with client.open(req, timeout=30) as response:
        return json.load(response)


if not any(entry["id"] == "qwen4" for entry in request("/models")["data"]):
    raise SystemExit("Expected served model qwen4")
result = request(
    "/responses",
    {"model": "qwen4", "input": "Reply only with the number 42.",
     "reasoning": {"effort": "low"}, "max_output_tokens": 256, "store": False},
)
answer = "".join(
    part["text"]
    for item in result["output"] if item["type"] == "message"
    for part in item["content"] if part["type"] == "output_text"
).strip()
if answer != "42":
    raise SystemExit(f"Expected 42, got {answer!r}")
print("OK: qwen4 answered 42 via /v1/responses")
