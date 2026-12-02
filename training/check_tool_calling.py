#!/usr/bin/env python3
"""
Live check of tool calling and JSON output against the Lab's customer endpoint, for one API key (= one tier).

  export NEXGEN_CUSTOMER_KEY=nxr_sk_...        # a customer key on the tier you want to test (never paste it in chat)
  python check_tool_calling.py --url https://nexgen-frontier-lab.onrender.com --runs 5

Prints, per case, how many runs gave a valid result and the average attempts needed (1 = model got it right
first time; 2-3 = the Lab had to ask it to fix its reply). Run it once per tier key to compare Flash, Pro, Ultra.
"""
import argparse, json, os, sys, urllib.request, urllib.error

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                          "required": ["city"], "additionalProperties": False}}}
ORDER = {"type": "function", "function": {"name": "lookup_order", "description": "Look up a customer order by its id",
         "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}}}
PERSON = {"type": "json_schema", "json_schema": {"name": "person", "schema": {"type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"]}}}

CASES = [
    ("tool call (weather)", {"messages": [{"role": "user", "content": "What's the weather in Paris?"}], "tools": [WEATHER, ORDER]},
     lambda d: d.get("finish_reason") == "tool_calls" and d["tool_calls"][0]["function"]["name"] == "get_weather"),
    ("tool call (order id is an integer)", {"messages": [{"role": "user", "content": "Where is my order 48213?"}], "tools": [WEATHER, ORDER]},
     lambda d: d.get("finish_reason") == "tool_calls" and json.loads(d["tool_calls"][0]["function"]["arguments"]).get("order_id") == 48213),
    ("no tool needed", {"messages": [{"role": "user", "content": "Say hello in one short sentence."}], "tools": [WEATHER, ORDER]},
     lambda d: d.get("finish_reason") == "stop" and not d.get("tool_calls")),
    ("uses a tool result", {"messages": [
        {"role": "user", "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 21, \"sky\": \"sunny\"}"}], "tools": [WEATHER]},
     lambda d: d.get("finish_reason") == "stop" and "21" in json.dumps(d.get("choices"))),
    ("JSON schema extraction", {"messages": [{"role": "user", "content": "Extract: Maria Lopez is 34 and lives in Madrid."}], "response_format": PERSON},
     lambda d: d.get("parsed") == {"name": "Maria Lopez", "age": 34, "city": "Madrid"}),
]


def post(url, key, body):
    req = urllib.request.Request(url.rstrip("/") + "/v1/console/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://nexgen-frontier-lab.onrender.com")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    key = os.environ.get("NEXGEN_CUSTOMER_KEY", "")
    if not key:
        sys.exit("Set NEXGEN_CUSTOMER_KEY in this shell first.")
    total_ok = total = 0
    for name, body, good in CASES:
        ok = attempts = errors = 0
        for _ in range(a.runs):
            status, d = post(a.url, key, {**body, "max_tokens": a.max_tokens, "temperature": 0.2})
            total += 1
            try:
                if status == 200 and good(d):
                    ok += 1; total_ok += 1; attempts += d.get("structured", {}).get("attempts", 1)
                elif status != 200:
                    errors += 1
            except Exception:
                pass
        avg = f"{attempts / ok:.2f}" if ok else "-"
        print(f"{name:38} {ok}/{a.runs} valid   avg attempts {avg}   http errors {errors}")
    print(f"\nOverall {total_ok}/{total}")


if __name__ == "__main__":
    main()
