import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import needle_test as nt

WINDOW_WORDS, CTX_WORDS = 3000, 9000          # the fake model only 'sees' the last 3,000 words; the fake server refuses prompts over 9,000 words


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        prompt = body['messages'][0]['content']
        words = prompt.split()
        send = lambda code, obj: (self.send_response(code), self.send_header('Content-Type', 'application/json'), self.end_headers(), self.wfile.write(json.dumps(obj).encode()))
        assert self.headers.get('Authorization') == 'Bearer k'
        if len(words) > CTX_WORDS:
            return send(400, {'error': 'maximum context length exceeded'})
        mm = re.search(r'locker (\w+)\? Answer', prompt)
        if not mm:                                                            # the calibration request has no question
            return send(200, {'choices': [{'message': {'content': 'OK'}}], 'usage': {'prompt_tokens': int(len(words) * 1.3)}})
        who = mm.group(1)
        tail = ' '.join(words[-WINDOW_WORDS:])
        m = re.search(r'locker %s is (\d+)' % who, tail)
        send(200, {'choices': [{'message': {'content': m.group(1) if m else "I don't know."}}], 'usage': {'prompt_tokens': int(len(words) * 1.3)}})


srv = HTTPServer(('127.0.0.1', 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f'http://127.0.0.1:{srv.server_address[1]}/v1'
logs = []
res = nt.run(url, 'm', 'k', [2000, 6000, 8000, 40000], [0.1, 0.5, 0.9], 4, 0.9, 16, 30, log=logs.append)
by = {(r['length'], r['depth']): r for r in res['rows']}
assert 1.2 < res['tokens_per_word'] < 1.4, res['tokens_per_word']
assert all(by[(2000, d)]['recall'] == 1.0 for d in (0.1, 0.5, 0.9))            # short enough that the fake model sees everything
assert by[(6000, 0.9)]['recall'] == 1.0 and by[(6000, 0.1)]['recall'] < 1.0       # the needle at 10% depth is out of the fake model's window
assert all(by[(40000, d)]['recall'] is None and by[(40000, d)]['errors'] == 4 for d in (0.1, 0.5, 0.9))      # too long for the server: an error, not a model failure
assert res['longest_length_at_bar'] == 2000, res['longest_length_at_bar']
assert 'maximum context' in by[(40000, 0.5)]['error']
# the needle really sits at the depth asked for, and the decoys are different lockers
import random
text, q, ans = nt.build(1000, 0.5, random.Random(3))
w = text.split(); who = re.search(r'locker (\w+)\?', q).group(1)
pos = [i for i, x in enumerate(w) if x == who and w[i - 1] == 'locker'][0]
assert 400 < pos < 600 and len(set(re.findall(r'locker (\w+) is', text))) == 3 and len(re.findall(r'locker ' + who + ' is', text)) == 1
print('needle test harness passed')
