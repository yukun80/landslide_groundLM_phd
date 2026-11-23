"""在无显卡可用的子进程续跑完整结果，确认不会再次预测或改变已有回答/区域。"""
import os,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/full-merged-finetune-prefetch1-test'
def main():
 total=sum(1 for _ in (ROOT/'datasets/landslide_lens_full_positive_v1/test.jsonl').open())
 status=json.loads((OUT/'status.json').read_text());assert status['state']=='complete' and status['success']==total
 files=[p for p in (OUT/'batch').glob('*/*') if p.name in ['result.json','prediction.json','mask.png','overlay.png']]
 assert len(files)==4*total
 before={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
 with (OUT/'resume-check.log').open('w') as log:
  subprocess.run([str(ROOT/'scripts/full_dataset.sh'),'tools/run_full_test.py'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in before.items())
 (OUT/'resume-check.json').write_text(json.dumps({'passed':True,'completed_samples':total,'unchanged_prediction_files':len(files),'gpu_disabled_in_resume':True},indent=2))
 print('PASS all test results reused with GPU disabled')
if __name__=='__main__':main()
