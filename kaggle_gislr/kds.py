import json,os,base64,urllib.request,urllib.parse,sys
k=json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))
A='Basic '+base64.b64encode(f"{k['username']}:{k['key']}".encode()).decode()
H={'Authorization':A,'User-Agent':'kaggle-api-client'}
def files(ref):
    u=f'https://www.kaggle.com/api/v1/datasets/list/{ref}'
    return json.loads(urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60).read())
def download(ref, name, out):
    o,d=ref.split('/')
    u=f'https://www.kaggle.com/api/v1/datasets/download/{o}/{d}/{urllib.parse.quote(name,safe="")}'
    r=urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=600)
    os.makedirs(os.path.dirname(out) or '.',exist_ok=True)
    with open(out,'wb') as f:
        while True:
            b=r.read(1<<20)
            if not b: break
            f.write(b)
    return os.path.getsize(out)
if __name__=='__main__':
    for ref in sys.argv[1:]:
        try:
            d=files(ref); fs=d.get('datasetFiles',d)
            print('##',ref,len(fs))
            for f in fs[:12]: print('  ',f.get('name'),f.get('totalBytes'))
        except Exception as e: print(ref,e)
