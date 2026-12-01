import importlib.util,json
from pathlib import Path
import pytest,torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('phase3b_train',ROOT/'scripts/train.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_strict_resume_rejects_missing_or_changed_provenance(tmp_path):
 cfg=dict(seed=4,mode='synthetic',model='C3',size=8,channels=8,samples=2,batch_size=1,epochs=1,device='cpu',threads=1,output_dir=str(tmp_path/'run'))
 module.run(cfg);out=Path(cfg['output_dir']);p=out/'provenance.json';content=p.read_text();p.unlink()
 with pytest.raises(FileNotFoundError,match='provenance'):module.run(dict(cfg,epochs=2),str(out/'last.pt'))
 p.write_text(content);obj=json.loads(content);obj['file_sha256']={};p.write_text(json.dumps(obj))
 with pytest.raises(ValueError,match='Source provenance'):module.run(dict(cfg,epochs=2),str(out/'last.pt'))
 p.write_text(content);ckpt=torch.load(out/'last.pt',weights_only=False);del ckpt['global_step'];broken=tmp_path/'broken.pt';torch.save(ckpt,broken)
 with pytest.raises(ValueError,match='lacks required'):module.run(dict(cfg,epochs=2),str(broken))

def test_fixed_budget_resume_and_epoch_change_rejected(tmp_path,monkeypatch):
 cfg=dict(seed=4,mode='synthetic',model='C3',size=8,channels=8,samples=4,batch_size=1,accumulate_steps=2,epochs=2,fixed_budget=True,device='cpu',threads=1,output_dir=str(tmp_path/'full'))
 module.run(cfg)
 partial=dict(cfg,output_dir=str(tmp_path/'interrupted'))
 original=module.save_checkpoint
 def interrupt(path,*args,**kwargs):
  original(path,*args,**kwargs)
  if Path(path).name=='last.pt':raise RuntimeError('simulated interruption after epoch commit')
 monkeypatch.setattr(module,'save_checkpoint',interrupt)
 with pytest.raises(RuntimeError,match='simulated interruption'):module.run(partial)
 monkeypatch.setattr(module,'save_checkpoint',original)
 with pytest.raises(ValueError,match='Configuration provenance'):module.run(dict(partial,epochs=3),str(Path(partial['output_dir'])/'last.pt'))
 module.run(partial,str(Path(partial['output_dir'])/'last.pt'))
 a=torch.load(Path(cfg['output_dir'])/'last.pt',weights_only=False);b=torch.load(Path(partial['output_dir'])/'last.pt',weights_only=False)
 assert a['global_step']==b['global_step']==4
 for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
 assert a['scheduler']==b['scheduler'] and a['sampler_state']==b['sampler_state']

def test_twenty_epoch_fixed_scheduler_continuation(tmp_path,monkeypatch):
 cfg=dict(seed=42,mode='synthetic',model='C3',size=8,channels=8,samples=2,batch_size=1,accumulate_steps=2,epochs=20,fixed_budget=True,device='cpu',threads=1,learning_rate=1e-4,weight_decay=1e-4,milestones=[10,16],lr_gamma=.5,output_dir=str(tmp_path/'full'))
 module.run(cfg);partial=dict(cfg,output_dir=str(tmp_path/'interrupted'));original=module.save_checkpoint
 def interrupt(path,*args,**kwargs):
  original(path,*args,**kwargs)
  if Path(path).name=='last.pt':raise RuntimeError('interrupt')
 monkeypatch.setattr(module,'save_checkpoint',interrupt)
 with pytest.raises(RuntimeError,match='interrupt'):module.run(partial)
 monkeypatch.setattr(module,'save_checkpoint',original);module.run(partial,str(Path(partial['output_dir'])/'last.pt'))
 a=torch.load(Path(cfg['output_dir'])/'last.pt',weights_only=False);b=torch.load(Path(partial['output_dir'])/'last.pt',weights_only=False)
 assert a['global_step']==b['global_step']==20 and a['scheduler']==b['scheduler']
 for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
