"""本地预测服务：共享一个模型，所有请求串行，独立结果和自定义结果分开。"""
import json,hashlib,threading,time,uuid,zipfile,os,fcntl
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from ..domain_runtime import load,predict,seed_all,PROMPT,BASE,CONFIG
from ..domain_evaluation import score
from ..train.data.domain import ROOT,jsonlines,NAMES
from ..train.domain_batch import merged_snapshot
DATA = ROOT / 'datasets/landslide_lens_full_positive_v1'
TRAIN = ROOT / 'outputs/full-merged-finetune-prefetch1'
OUT = TRAIN.with_name(TRAIN.name + '-test')
CHECKPOINT = TRAIN / 'best.pt'
SAMPLES = DATA / 'test.jsonl'


def write_json(path, value):
 """提交完整文件后再替换，避免页面读到只写了一半的进度或结果。"""
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
 temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
 temp.replace(path)

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

_verified_model=None

def verify_model():
 global _verified_model
 completion = json.loads((TRAIN/'completed.json').read_text())
 epoch = completion['stopping']['best_epoch']
 validation = TRAIN/f'val-epoch-{epoch}'/'contract.json'
 provenance = BASE/'LOCAL_PROVENANCE.json'
 base_files = json.loads(provenance.read_text())['files']
 files = [CHECKPOINT, TRAIN/'completed.json', TRAIN/'contract.json', validation, provenance]
 files.extend(BASE/item['path'] for item in base_files)
 signature = tuple((p, p.stat().st_size, p.stat().st_ctime_ns) for p in files)
 if _verified_model and _verified_model[0] == signature:
  return dict(_verified_model[1])
 state = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=False)
 training = json.loads((TRAIN/'contract.json').read_text())
 if not (completion['formal_training'] and state['epoch'] == epoch and
         state['extra']['best_score'] == completion['best_score'] and
         state['extra']['contract'] == training and training['settings'] == CONFIG and
         training['prompt'] == PROMPT and not state['rgb_only']):
  raise ValueError('最佳轮次、模型或训练设置不一致')
 weights = hashlib.sha256()
 for name, tensor in state['trainable'].items():
  weights.update(name.encode())
  weights.update(tensor.contiguous().view(torch.uint8).numpy())
 if weights.hexdigest() != json.loads(validation.read_text())['model']:
  raise ValueError('保存的参数与最佳轮验证记录不一致')
 for item in base_files:
  if digest(BASE/item['path']) != item['sha256']:
   raise ValueError('初始模型文件改变：' + item['path'])
 result = {'checkpoint_sha256':digest(CHECKPOINT), 'base_files_checked':len(base_files),
           'base_manifest_sha256':digest(provenance), 'best_epoch_number':epoch+1}
 _verified_model = signature, result
 return dict(result)

def test_rows():
 receipt = merged_snapshot(DATA)
 training = json.loads((TRAIN/'contract.json').read_text())
 if receipt != training['merged_descriptions'] or receipt['split_sha256'] != training['dataset']:
  raise ValueError('测试清单与训练时的数据版本不一致')
 rows = jsonlines(SAMPLES)
 if len({r['id'] for r in rows}) != len(rows) or not all(r['split']=='test' for r in rows):
  raise ValueError('测试样本重复或划分有误')
 return rows

def eval_contract():
 return dict(verify_model(), samples=digest(SAMPLES), prompt=PROMPT, settings=CONFIG,
             do_sample=False, use_cache=True, mask_threshold=0.5)

def validate():
 rows = test_rows()
 verify_model()
 for r in rows:
  for p,h in r['files'].items():assert not (ROOT/p).is_symlink() and digest(ROOT/p)==h,p
  m=np.array(Image.open(ROOT/r['mask']))>0;v=np.array(Image.open(ROOT/r['valid']))>0
  assert int((m&v).sum())==r['positive_pixels']>0
 return rows

class Predictor:
 def __init__(self):
  self.model = self.processor = self.identity = None
  self.lock = threading.Lock()

 def ensure_loaded(self):
  if self.model is None:
   record = verify_model()
   seed_all()
   self.model, self.processor = load(CHECKPOINT)
   epoch = record['best_epoch_number']
   self.identity = {'key':'current', 'name':f'第 {epoch} 轮最佳模型',
                    'epoch':epoch, 'sha256':record['checkpoint_sha256']}

 def run(self,row,folder,prompt=PROMPT):
  with self.lock:
   self.ensure_loaded()
   mask,result=predict(self.model,self.processor,row,folder,prompt=prompt)
   result.update(prompt=prompt, model=self.identity.copy())
   if 'mask' in row:
    result.update(score(mask,np.array(Image.open(ROOT/row['mask']))>0,np.array(Image.open(ROOT/row['valid']))>0))
   write_json(Path(folder)/'result.json',result)
   return result

SERVICE=Predictor()
def bundle(folder):
 folder=Path(folder);archive=folder/'result.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name in ['result.json','prediction.json','mask.png','overlay.png']:
   if (folder/name).exists():z.write(folder/name,name)
 return str(archive)

def batch():
 OUT.mkdir(parents=True,exist_ok=True)
 pidfile=OUT/'batch-process.json'
 if pidfile.exists():
  oldpid=json.loads(pidfile.read_text())['pid']
  cmdline=Path(f'/proc/{oldpid}/cmdline')
  if oldpid!=os.getpid() and cmdline.exists() and b'run_full_test.py' in cmdline.read_bytes():
   raise RuntimeError('已有批量预测正在运行，不重复启动')
 handle=(OUT/'batch.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 write_json(OUT/'batch-process.json',{'pid':os.getpid()})
 rows=validate()
 contract=eval_contract()
 path=OUT/'contract.json'
 if path.exists():assert json.loads(path.read_text())==contract,'结果属于不同输入或模型'
 write_json(path,contract)
 # 每来源先跑1条，作为真实冒烟检查，之后完成其他样本。
 first=[next(r for r in rows if r['source']==n) for n in NAMES]
 order=first+[r for r in rows if r['id'] not in {x['id'] for x in first}]
 records=[];failures=[]
 for i,r in enumerate(order):
  folder=OUT/'batch'/r['id']
  try:
   saved = folder/'result.json'
   result = None
   if saved.exists() and all((folder/name).is_file() for name in ('prediction.json','mask.png','overlay.png')):
    try:
     candidate = json.loads(saved.read_text())
     if candidate['id']==r['id'] and candidate['prompt']==PROMPT and 'iou' in candidate:
      result = candidate
    except (ValueError,KeyError):
     pass
   if result is None:
    result = SERVICE.run(r,folder)
   bundle(folder);records.append(dict(result,source=r['source']))
  except Exception as e:
   failures.append({'id':r['id'],'error':repr(e)});write_json(OUT/'failures.json',failures)
  write_json(OUT/'status.json',{'processed':i+1,'total':len(rows),'success':len(records),'failed':len(failures),'state':'running'})
  print(i+1,len(rows),r['id'],flush=True)
 summary={}
 for source in NAMES+['all']:
  part=[r for r in records if source=='all' or r['source']==source]
  summary[source]={'count':len(part),'mean_iou':float(np.mean([r['iou'] for r in part])) if part else None,'mean_dice':float(np.mean([r['dice'] for r in part])) if part else None,'missed_pixels':sum(r['missed_pixels'] for r in part),'extra_pixels':sum(r['extra_pixels'] for r in part),'truncated':sum(r['truncated'] for r in part),'text_region_conflicts':sum(r['text_mask_conflict'] for r in part),'mean_seconds':float(np.mean([r['seconds'] for r in part])) if part else None}
 summary['all']['source_mean_iou'] = float(np.mean([summary[n]['mean_iou'] for n in NAMES])) if not failures else None
 write_json(OUT/'summary.json',summary);write_json(OUT/'results.json',records);write_json(OUT/'failures.json',failures)
 with zipfile.ZipFile(OUT/'all_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for row in rows:
   for p in (OUT/'batch'/row['id']).glob('*'):
    if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(OUT))
  for name in ['summary.json','results.json','failures.json','contract.json']:z.write(OUT/name,name)
 write_json(OUT/'status.json',{'processed':len(rows),'total':len(rows),'success':len(records),'failed':len(failures),'state':'complete' if not failures else 'completed_with_failures'})
 if failures:raise RuntimeError('存在失败样本，见failures.json')
