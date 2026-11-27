import json
import urllib.request
import time

# Bypass proxy for localhost
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
urllib.request.install_opener(opener)

queries = [
    ("Greeting / Fastpass", "Hi, how are you today?", "balanced"),
    ("Arithmetic / Simple Factual", "What is 25 * 4?", "balanced"),
    ("Routine Factual (T1)", "What is the capital of Australia?", "balanced"),
    ("Routine Summary (T1/T2)", "Summarize the benefits of semantic caching in 2 bullet points.", "balanced"),
    ("Balanced General (T3)", "Compare relational databases and document stores for high-throughput write workloads.", "balanced"),
    ("Specialized Coding (T4)", "Write a thread-safe Python implementation of an LRU Cache with TTL expiration and type hints.", "balanced"),
    ("Deep Reasoning / Math (T5)", "Prove by induction that the sum of first n integers is n(n+1)/2 step by step.", "balanced"),
    ("Mathematical Proof (T5)", "Prove that the square root of 2 is irrational using proof by contradiction.", "balanced"),
    ("Frontier Architecture (T6)", "Design a distributed fault-tolerant database with multi-region Raft consensus, formal safety proofs, and hybrid logical clocks.", "balanced"),
]

print(f"{'Category':<28} | {'Task':<12} | {'Comp':<6} | {'Target Tier':<11} | {'Routed Tier':<11} | {'Routed Model':<28} | {'Latency':<8} | {'Match'}")
print("-" * 130)

for cat, q, strat in queries:
    req_data = json.dumps({"query": q, "history": [], "strategy": strat}).encode("utf-8")
    
    # Analyze
    req_an = urllib.request.Request("http://localhost:8000/api/analyze", data=req_data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req_an) as resp:
        an = json.loads(resp.read().decode())
    
    an_info = an.get("analyzer", {})
    task_type = an_info.get("task_type", "?")
    comp = an_info.get("complexity", "?")
    target_tier = an_info.get("target_tier", "?")
    
    # Route preview
    t0 = time.perf_counter()
    req_rp = urllib.request.Request("http://localhost:8000/api/route/preview", data=req_data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req_rp) as resp:
        rp = json.loads(resp.read().decode())
    lat_ms = (time.perf_counter() - t0) * 1000.0

    model_dict = rp.get("selected_model") or {}
    sel_tier = model_dict.get("tier", "N/A") if isinstance(model_dict, dict) else str(model_dict)
    sel_model = model_dict.get("name", "N/A") if isinstance(model_dict, dict) else "N/A"
    
    # Check match logic
    if "Coding" in cat:
        is_match = "tier_4" in sel_tier
    elif "Reasoning" in cat or "Math" in cat:
        is_match = "tier_5" in sel_tier
    elif "Frontier" in cat:
        is_match = "tier_6" in sel_tier
    elif "Balanced" in cat:
        is_match = "tier_3" in sel_tier
    elif "Routine" in cat or "Greeting" in cat or "Arithmetic" in cat:
        is_match = sel_tier in ("tier_1", "tier_2")
    else:
        is_match = True
    
    match_str = "MATCH [OK]" if is_match else "MISMATCH [FAIL]"
    print(f"{cat:<28} | {task_type:<12} | {comp:<6} | {target_tier:<11} | {sel_tier:<11} | {sel_model[:28]:<28} | {lat_ms:6.2f}ms | {match_str}")
