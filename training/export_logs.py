import sys, re, json, ast, collections, random
pat = re.compile(r"RawMessage <Event, (\{.*\})>\s*$")
samples = []
seen = set()
self_ids = set()
for line in sys.stdin:
    m = pat.search(line)
    if not m:
        continue
    try:
        ev = ast.literal_eval(m.group(1))
    except Exception:
        continue
    if ev.get('post_type') != 'message':
        continue
    if ev.get('message_type') not in ('group', 'private'):
        continue
    self_id = str(ev.get('self_id'))
    self_ids.add(self_id)
    if str(ev.get('user_id')) == self_id:
        continue
    mid = str(ev.get('message_id'))
    if mid in seen:
        continue
    seen.add(mid)
    text = []
    at_bot = at_other = has_reply = has_image = False
    for comp in ev.get('message') or []:
        t = comp.get('type')
        data = comp.get('data') or {}
        if t == 'text':
            text.append(str(data.get('text') or ''))
        elif t == 'at':
            qq = str(data.get('qq') or '')
            if qq == self_id:
                at_bot = True
            else:
                at_other = True
        elif t == 'reply':
            has_reply = True
        elif t in ('image', 'mface'):
            has_image = True
    content = ''.join(text).strip()
    if not content:
        continue
    sender = ev.get('sender') or {}
    samples.append({
        'id': mid,
        'time': ev.get('time'),
        'platform': 'aiocqhttp',
        'chat': f"{ev.get('message_type')}:{ev.get('group_id') or ev.get('user_id')}",
        'group_id': str(ev.get('group_id') or ''),
        'sender_id': str(ev.get('user_id')),
        'sender_name': str(sender.get('nickname') or ''),
        'text': content,
        'at_bot': at_bot,
        'at_other': at_other,
        'reply': has_reply,
        'image': has_image,
    })
print('self_ids', self_ids, 'messages', len(samples), file=sys.stderr)
print('groups', collections.Counter(s['group_id'] for s in samples).most_common(8), file=sys.stderr)
print('at_bot', sum(s['at_bot'] for s in samples), 'reply', sum(s['reply'] for s in samples), file=sys.stderr)
for s in samples:
    print(json.dumps(s, ensure_ascii=False))
