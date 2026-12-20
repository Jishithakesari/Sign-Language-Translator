import json, os, sys, base64, urllib.request, urllib.error, urllib.parse
k=json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))
AUTH='Basic '+base64.b64encode(f"{k['username']}:{k['key']}".encode()).decode()
def fetch(name, out):
    req=urllib.request.Request(f'https://www.kaggle.com/api/v1/competitions/data/download/asl-signs/{urllib.parse.quote(name, safe="")}',
                               headers={'Authorization':AUTH,'User-Agent':'kaggle-api-client'})
    data=urllib.request.urlopen(req, timeout=300).read()
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    open(out,'wb').write(data); return len(data), data[:4]
if __name__=='__main__':
    for n in sys.argv[1:]:
        try: print(n, fetch(n, n))
        except urllib.error.HTTPError as e: print(n,'HTTP',e.code,e.read()[:200])
