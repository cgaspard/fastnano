#!/usr/bin/env python3
"""Prompts whose answers copy text from the context (file edits, extraction, quoting), next to the three standard ones.
CASES[name] = (prompt text, tokens to generate)."""
import os
import loop_bench as LB
OPT = os.path.dirname(os.path.abspath(__file__))
src = open(OPT + '/fastnano/minp.py').read()
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
cfg = '''{
  "server": {"host": "0.0.0.0", "port": 8080, "workers": 4, "timeout_s": 30, "tls": {"enabled": false, "cert": "/etc/ssl/app.crt", "key": "/etc/ssl/app.key"}},
  "database": {"engine": "postgres", "host": "db.internal", "port": 5432, "name": "appdb", "pool": {"min": 2, "max": 20, "idle_timeout_s": 300}},
  "cache": {"engine": "redis", "host": "cache.internal", "port": 6379, "ttl_s": 600},
  "logging": {"level": "info", "format": "json", "outputs": ["stdout", "/var/log/app/app.log"]},
  "features": {"signup": true, "billing": false, "beta_dashboard": false, "audit_log": true}
}'''
CASES = {
    'story': (LB.PROMPTS['story'], 900),
    'explain': (LB.PROMPTS['explain'], 900),
    'code': (LB.PROMPTS['code'], 1500),
    'edit_file': ("Here is a Python module.\n\n```python\n" + src + "\n```\n\nAdd a module-level function `reset_stats()` that zeroes every counter in `stats`, and call it at the end of `install`. "
                  "Return the complete updated file in one code block, nothing else.", 2600),
    'refactor': ("Here is a Python module.\n\n```python\n" + src + "\n```\n\nRename the function `support` to `minp_support` everywhere and add type hints to every function signature. "
                 "Return the complete updated file in one code block, nothing else.", 2600),
    'config_edit': ("Here is our service config:\n\n```json\n" + cfg + "\n```\n\nEnable TLS, raise the database pool max to 50, turn on the beta_dashboard feature, and add a \"metrics\" section "
                    "with a prometheus exporter on port 9100. Return the full updated JSON only.", 700),
    'stress_copy': (tr + "\n\nCopy the log above line by line, but in every line replace the seconds of the timestamp with 00 (for example [08:03:47] becomes [08:03:00]) "
                    "and write every speaker name in upper case. Output only the rewritten log.", 2400),
    'extract': (tr + "\n\nList every radio message in the log above as a JSON array of objects with keys \"time\", \"speaker\", \"text\" (copy the text exactly). JSON only.", 1500),
    'quote_qa': (tr + "\n\nWrite a timeline of the first ten minutes of the incident. For each entry quote the relevant log line exactly, then add one sentence of analysis.", 1200),
}
