"""Metered client for the Sarvam AI v2 chat-completions API (POST https://api.sarvam.ai/v2/chat/completions,
OpenAI-compatible, header api-subscription-key). Only three models are allowed. Every call is costed from the
returned usage (input, cached input, output incl. reasoning) at the published rupee prices plus 18 % GST and written to
results/api_ledger.jsonl. A hard cap per model and in total is enforced BEFORE each call using the worst case
(prompt estimate at the full input price + max_tokens at the output price).
The key is read from ~/.sarvam_key (outside the paper folder) or SARVAM_API_KEY; it is never written or printed."""
import json
import os
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = 'https://api.sarvam.ai/v2/chat/completions'
# rupees per 1M tokens (docs.sarvam.ai/api/getting-started/pricing, read 2 Dec 2026), excluding GST
PRICE = {'deepseekv4.1-flash-1017': {'in': 14.0, 'cached': 0.25, 'out': 55.0},
         'glm5.3-flash': {'in': 13.5, 'cached': 2.5, 'out': 45.0},
         'sarvam-105b': {'in': 10.0, 'cached': 0.25, 'out': 25.0}}
GST = 1.18
CAP_MODEL_INR = 420.0          # about USD 5 per model, GST included
CAP_TOTAL_INR = 1260.0         # three models; user's ceiling is INR 1,500 / USD 15
LEDGER_DIR = os.path.join(ROOT, 'results', 'api_ledger')     # one file per process: no interleaved writes
LEDGER = os.path.join(LEDGER_DIR, f'ledger_{os.getpid()}.jsonl')
_lock = threading.Lock()


def _records(path):
    """Read JSON objects from a ledger file, tolerating objects written back to back on one line."""
    dec = json.JSONDecoder()
    s = open(path, encoding='utf-8').read()
    i, out = 0, []
    while i < len(s):
        while i < len(s) and s[i] in ' \r\n\t':
            i += 1
        if i >= len(s):
            break
        try:
            o, j = dec.raw_decode(s, i)
            if isinstance(o, dict) and 'cost_inr' in o and 'model' in o:
                out.append(o)
            i = j
        except json.JSONDecodeError:
            nxt = s.find('{"t"', i + 1)
            if nxt < 0:
                break
            i = nxt
    return out


class BudgetExceeded(RuntimeError):
    pass


def _key():
    k = os.environ.get('SARVAM_API_KEY')
    if not k:
        with open(os.path.expanduser('~/.sarvam_key'), encoding='utf-8') as f:
            k = f.read().strip()
    return k


def spent():
    import glob
    tot, per = 0.0, {}
    files = glob.glob(os.path.join(LEDGER_DIR, '*.jsonl')) + [os.path.join(ROOT, 'results', 'api_ledger.jsonl')]
    for p in files:
        if not os.path.exists(p):
            continue
        for r in _records(p):
            per[r['model']] = per.get(r['model'], 0.0) + r['cost_inr']
            tot += r['cost_inr']
    return tot, per


def cost_inr(model, usage):
    p = PRICE[model]
    pt = usage.get('prompt_tokens', 0) or 0
    ct = ((usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)) or 0
    out = usage.get('completion_tokens', 0) or 0
    return GST * ((pt - ct) * p['in'] + ct * p['cached'] + out * p['out']) / 1e6


def chat(model, messages, reasoning_effort='low', max_tokens=6000, tag='', temperature=0.0, timeout=600):
    if model not in PRICE:
        raise ValueError(f'model {model} is not one of the three allowed models')
    p = PRICE[model]
    est_in = sum(len(m['content']) for m in messages) / 3.0           # conservative characters-per-token estimate
    worst = GST * (est_in * p['in'] + max_tokens * p['out']) / 1e6
    with _lock:
        tot, per = spent()
        if per.get(model, 0.0) + worst > CAP_MODEL_INR or tot + worst > CAP_TOTAL_INR:
            raise BudgetExceeded(f'cap reached: {model} spent {per.get(model, 0.0):.2f} INR, total {tot:.2f} INR')
    body = {'model': model, 'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature,
            'reasoning_effort': reasoning_effort}
    data = json.dumps(body).encode()
    t0 = time.time()
    for k in range(6):
        req = urllib.request.Request(URL, data=data, headers={'api-subscription-key': _key(),
                                                                 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors='ignore')
            if e.code in (429, 500, 502, 503) and k < 5:
                time.sleep(4 * (2 ** k)); continue
            raise RuntimeError(f'HTTP {e.code}: {msg}')
        except (urllib.error.URLError, TimeoutError) as e:
            if k < 5:
                time.sleep(4 * (2 ** k)); continue
            raise RuntimeError(str(e))
    msg = d['choices'][0]['message']
    usage = d.get('usage') or {}
    c = cost_inr(model, usage)
    rec = {'t': time.strftime('%Y-%m-%dT%H:%M:%S'), 'model': model, 'tag': tag, 'effort': reasoning_effort,
           'prompt_tokens': usage.get('prompt_tokens', 0),
           'cached_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
           'completion_tokens': usage.get('completion_tokens', 0),
           'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', 0),
           'cost_inr': c, 'finish': d['choices'][0].get('finish_reason')}
    with _lock:
        os.makedirs(LEDGER_DIR, exist_ok=True)
        with open(LEDGER, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
    return {'text': msg.get('content') or '', 'reasoning': msg.get('reasoning_content') or '', 'wall_s': time.time() - t0,
            'prompt_tokens': rec['prompt_tokens'], 'gen_tokens': rec['completion_tokens'], 'cost_inr': c,
            'finish': rec['finish']}


def models():
    req = urllib.request.Request('https://api.sarvam.ai/v2/models', headers={'api-subscription-key': _key()})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())
