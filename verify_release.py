import hashlib,json,pathlib,subprocess
p=pathlib.Path(__file__).parent
for n,h in json.loads((p/'WEBSITE_RELEASE.json').read_text()).items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
for n,h in json.loads((p/'FREEZE.json').read_text()).items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
subprocess.run(['python3',str(p/'check_site.py')],check=True)
print('Release files and14 sealed inputs verified')
