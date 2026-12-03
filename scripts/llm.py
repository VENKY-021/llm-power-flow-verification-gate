"""Minimal client for a locally hosted Ollama server (open-weight models, no paid API)."""
import json
import os
import time
import urllib.request

URL = 'http://localhost:11434/api/chat'
THREADS = {}                         # revision runs: 12 threads for every model (first-round 7B runs used 8)


API_EFFORT = os.environ.get('API_REASONING_EFFORT', 'low')


def chat(model, messages, num_ctx=8192, seed=0, temperature=0.0, num_predict=1024, timeout=900):
    import sarvam_llm
    if model in sarvam_llm.PRICE:                     # the three large API models (metered, capped)
        out_cap = int(os.environ.get('API_MAX_TOKENS', max(6000, num_predict + 4000)))   # room for reasoning tokens
        return sarvam_llm.chat(model, messages, reasoning_effort=API_EFFORT, max_tokens=out_cap, tag='run')
    body ={'model': model, 'messages': messages, 'stream': False,
            'options': {'temperature': temperature, 'seed': seed, 'num_ctx': num_ctx, 'num_predict': num_predict,
                        'num_thread': THREADS.get(model, 12)}}
    t0 = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return {'text': d['message']['content'], 'wall_s': time.time() - t0,
            'prompt_tokens': d.get('prompt_eval_count', 0), 'gen_tokens': d.get('eval_count', 0)}


def version():
    with urllib.request.urlopen('http://localhost:11434/api/version', timeout=10) as r:
        return json.loads(r.read())['version']


def model_info(model):
    req = urllib.request.Request('http://localhost:11434/api/show', data=json.dumps({'model': model}).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read())
    det = d.get('details', {})
    return {'family': det.get('family'), 'parameter_size': det.get('parameter_size'),
            'quantization': det.get('quantization_level'), 'digest': d.get('modified_at')}
