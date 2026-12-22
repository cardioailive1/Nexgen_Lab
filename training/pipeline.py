"""One command from data to a trained, exported, tested model. Resumable: finished stages are skipped, a crashed run continues where it stopped.

  python pipeline.py --name axiom-proof --config config_moe_proof.yaml --export demo/export --tokenizer byte --demo
  python pipeline.py --name axiom-100b --config config_moe_100b.yaml --text 'corpus/*.jsonl' --export export/ --tokenizer <hf-name> --gpus 32 --allow-spec-only

Stages, in order (each writes <work>/logs/<stage>.log; the status of all of them is in <work>/pipeline_state.json):
  check    GPUs, config status, disk, that the scripts it needs exist
  speech   (only with --speech-pairs-raw) wav replies -> codec codes with encode_speech_pairs.py
  data     tokenise: prepare_multimodal.py (multimodal config) or prepare_tokens_sharded.py (text-only config)
  plan     a dry run of the trainer: model size, memory per GPU, tokens per step
  train    train_moe_scratch.py; one GPU = plain python, several = torchrun (launch_moe.sh logic); resumes from the newest checkpoint
  export   merge the per-GPU checkpoint files into one model_full_step<N>.pt
  eval     the held-out check: validation loss from the training log, and with --demo the picture/tone test on fresh inputs
  report   writes <work>/report.json and prints a summary

  --from STAGE   start at a stage (earlier ones are assumed done)     --only STAGE   run one stage
  --force        redo finished stages                                 --print        show the commands without running them
It tokenises and trains; it does not supply a corpus, and it does not start or stop rented GPUs (start the pod yourself, stop it when this finishes).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STAGES = ['check', 'speech', 'data', 'plan', 'train', 'export', 'eval', 'report']


def gpu_count():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


class Pipeline:
    def __init__(self, a):
        self.a = a
        # the stages run with the training folder as their working directory, so make every path the user typed absolute first
        ab = lambda x: os.path.abspath(os.path.expanduser(x)) if x else x
        a.config, a.export, a.data_dir, a.speech_pairs_raw = ab(a.config), ab(a.export), ab(a.data_dir), ab(a.speech_pairs_raw)
        a.text = ','.join(ab(t) for t in a.text.split(',')) if a.text else a.text
        self.work = Path(ab(a.work or f'runs/{a.name}'))
        self.cfg = yaml.safe_load(open(a.config))
        self.multimodal = bool(self.cfg.get('model', {}).get('multimodal'))
        self.data_dir = str(self.work / 'data')
        self.out_dir = str(self.work / 'checkpoints')
        self.run_cfg = self.work / 'config.yaml'
        self.state_path = self.work / 'pipeline_state.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {'name': a.name, 'stages': {}}
        self.gpus = a.gpus or gpu_count() or 1

    # ── helpers ──
    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=2))

    def run(self, stage, cmd, env=None):
        """Run one command, streaming to the log file. Returns the return code."""
        (self.work / 'logs').mkdir(parents=True, exist_ok=True)
        log = self.work / 'logs' / f'{stage}.log'
        shown = ' '.join(str(c) for c in cmd)
        self.state['stages'][stage].setdefault('commands', []).append(shown)
        if self.a.print:
            print(f'[{stage}] {shown}')
            return 0
        print(f'[{stage}] {shown}', flush=True)
        with open(log, 'a') as lf:
            lf.write(f'\n$ {shown}\n'); lf.flush()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE, env={**os.environ, **(env or {})})
            for line in p.stdout:
                lf.write(line); lf.flush()
                if stage in ('train',) and ('"step"' in line or 'val_ce' in line):
                    print('   ' + line.rstrip(), flush=True)
            return p.wait()

    def py(self, script, *args):
        return [sys.executable, str(HERE / script), *map(str, args)]

    def log_text(self, stage):
        f = self.work / 'logs' / f'{stage}.log'
        return f.read_text() if f.exists() else ''

    # ── stages ──
    def s_check(self):
        c = self.cfg
        problems, info = [], {}
        if c.get('status') == 'spec_only' and not self.a.allow_spec_only:
            problems.append(f'{self.a.config} is marked spec_only: a design that has never run at this size. Pass --allow-spec-only only if you have the hardware and have passed the gates in MOE_FROM_SCRATCH.md.')
        info['gpus_found'] = gpu_count(); info['gpus_used'] = self.gpus
        for label_, path in (('--export', self.a.export), ('--data-dir', self.a.data_dir), ('--speech-pairs-raw', self.a.speech_pairs_raw)):
            if path and not os.path.exists(path):
                problems.append(f'{label_} {path} does not exist. Check the path (it is looked up from the folder you ran the command in).')
        if self.a.export and os.path.isdir(self.a.export) and not (Path(self.a.export) / 'train.jsonl').exists():
            problems.append(f'{self.a.export} has no train.jsonl. Did you mean the folder inside it, or run make_demo_export.py --out demo first?')
        if self.gpus > 1:
            n_exp = c['model']['n_experts']
            if n_exp % self.gpus:
                problems.append(f'{n_exp} experts cannot be split evenly across {self.gpus} GPUs (expert parallelism needs the GPU count to divide the experts).')
        free = shutil.disk_usage(self.work if self.work.exists() else '.').free / 1e9
        info['disk_free_gb'] = round(free)
        if free < 20 and not self.a.print:
            problems.append(f'Only {free:.0f} GB of disk is free.')
        if not (self.a.export or self.a.text or Path(self.data_dir).exists() or self.a.data_dir):
            problems.append('No data: pass --export (Behavior Lab / demo export folder) and/or --text (documents), or --data-dir for already tokenised data.')
        if self.multimodal and not (self.a.export or self.a.text or self.a.speech_pairs_raw or self.a.data_dir or Path(self.data_dir).exists()):
            problems.append('A multimodal config needs an export folder, text, or speech pairs.')
        if problems:
            raise RuntimeError('\n'.join(problems))
        # write the run's own config: same model, our data and output folders
        run = dict(c)
        run['data_dir'] = self.a.data_dir or self.data_dir
        run['output_dir'] = self.out_dir
        if self.a.max_steps:
            run['max_steps'] = self.a.max_steps
        if self.a.demo:
            run['status'] = 'runnable'
        run.pop('status', None) if not self.a.allow_spec_only else run.__setitem__('status', c.get('status'))
        self.work.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(run, open(self.run_cfg, 'w'), sort_keys=False)
        return info

    def s_speech(self):
        if not self.a.speech_pairs_raw:
            return {'skipped': 'no --speech-pairs-raw'}
        m = self.cfg['model']
        rc = self.run('speech', self.py('encode_speech_pairs.py', '--pairs', self.a.speech_pairs_raw, '--out', self.work / 'speech', '--codec', self.a.codec,
                                         '--codebooks', m.get('audio_codebooks', 8), '--codebook-size', m.get('audio_codebook_size', 2048), '--device', 'cuda' if gpu_count() else 'cpu'))
        if rc:
            raise RuntimeError('encode_speech_pairs.py failed; see logs/speech.log')
        return {'speech_jsonl': str(self.work / 'speech' / 'speech.jsonl')}

    def s_data(self):
        if self.a.data_dir:
            return {'skipped': f'using tokenised data in {self.a.data_dir}'}
        m = self.cfg['model']
        if self.multimodal:
            cmd = self.py('prepare_multimodal.py', '--out', self.data_dir, '--tokenizer', self.a.tokenizer, '--image-size', m['image_size'], '--patch-size', m['patch_size'], '--n-mels', m['n_mels'],
                          '--audio-codebooks', m.get('audio_codebooks', 8), '--audio-codebook-size', m.get('audio_codebook_size', 2048), '--max-len', self.cfg.get('seq_len', 1024))
            if self.a.export:
                cmd += ['--export', self.a.export]
            if self.a.text:
                cmd += ['--text', self.a.text]
            sp = (self.work / 'speech' / 'speech.jsonl')
            if self.a.speech_pairs_raw and (sp.exists() or self.a.print):
                cmd += ['--speech-pairs', str(sp)]
        else:
            if not self.a.text:
                raise RuntimeError('A text-only config needs --text (documents or .jsonl).')
            cmd = self.py('prepare_tokens_sharded.py', '--input', *self.a.text.split(','), '--out', self.data_dir, '--tokenizer', self.a.tokenizer)
        rc = self.run('data', cmd)
        if rc:
            raise RuntimeError('data preparation failed; see logs/data.log')
        return {'data_dir': self.data_dir}

    def trainer_cmd(self, *extra):
        base = [str(self.run_cfg), *extra]
        if self.a.allow_spec_only:
            base.append('--allow-spec-only')
        if self.gpus > 1:
            nodes = os.environ.get('NUM_NODES', '1')
            return ['torchrun', '--nnodes', nodes, '--nproc_per_node', str(max(1, self.gpus // int(nodes))), '--master_addr', os.environ.get('MASTER_ADDR', '127.0.0.1'),
                    '--master_port', os.environ.get('MASTER_PORT', '29500'), str(HERE / 'train_moe_scratch.py'), '--config', *base]
        return self.py('train_moe_scratch.py', '--config', *base)

    def s_plan(self):
        extra = ['--dry-run'] + (['--plan-gpus', str(self.gpus)] if self.gpus > 1 and gpu_count() < self.gpus else [])
        cmd = self.py('train_moe_scratch.py', '--config', str(self.run_cfg), *extra, *(['--allow-spec-only'] if self.a.allow_spec_only else []))
        rc = self.run('plan', cmd)
        if rc:
            raise RuntimeError('the dry run failed; see logs/plan.log')
        t = self.log_text('plan')
        return {'summary': [l for l in t.splitlines() if l.startswith(('model:', 'each of', 'tokens per step'))][-3:]}

    def s_train(self):
        resume = (Path(self.out_dir) / 'latest').exists()
        cmd = self.trainer_cmd(*(['--resume'] if resume else []), *(['--max-steps', str(self.a.max_steps)] if self.a.max_steps else []))
        rc = self.run('train', cmd)
        if rc:
            raise RuntimeError('training stopped (return code %s); see logs/train.log. Run the same command again to resume.' % rc)
        return {'resumed': resume}

    def s_export(self):
        rc = self.run('export', self.py('export_full.py', '--run', self.out_dir))
        if rc:
            raise RuntimeError('export failed; see logs/export.log')
        latest = int((Path(self.out_dir) / 'latest').read_text()) if (Path(self.out_dir) / 'latest').exists() else None
        return {'model': str(Path(self.out_dir) / f'model_full_step{latest}.pt') if latest is not None else None}

    def s_eval(self):
        vals = []
        for line in self.log_text('train').splitlines():
            if '"val_ce"' in line:
                try:
                    vals.append(json.loads(line[line.index('{'):]))
                except Exception:
                    pass
        out = {'validation': vals[-3:] if vals else 'no validation lines in the training log (eval_every may be 0)'}
        if self.a.demo:
            model = (self.state['stages'].get('export', {}).get('result') or {}).get('model')
            if model:
                rc = self.run('eval', self.py('eval_demo.py', '--model', model, '--n', 40))
                out['demo_test'] = [l for l in self.log_text('eval').splitlines() if l.startswith(('picture:', 'tone:', 'VERDICT'))][-4:]
                if rc:
                    raise RuntimeError('eval_demo.py failed; see logs/eval.log')
        return out

    def s_report(self):
        rep = {'name': self.a.name, 'config': self.a.config, 'stages': {k: {'status': v['status'], 'seconds': v.get('seconds'), 'result': v.get('result')} for k, v in self.state['stages'].items()},
               'note': 'Validation loss is on held-out data from the same source as the training data. It says the model fits that source, not that it is good at anything else. Run your own held-out tests before serving it.'}
        if not self.a.print:
            (self.work / 'report.json').write_text(json.dumps(rep, indent=2))
        return {'report': str(self.work / 'report.json')}

    # ── driver ──
    def go(self):
        names = [self.a.only] if self.a.only else STAGES[STAGES.index(self.a.from_stage or 'check'):]
        self.work.mkdir(parents=True, exist_ok=True)
        for st in names:
            rec = self.state['stages'].setdefault(st, {})
            if rec.get('status') == 'done' and not self.a.force and not self.a.only:
                print(f'[{st}] already done, skipping (use --force to redo)')
                continue
            if st != 'check' and not self.run_cfg.exists():
                self.s_check()                                  # run_cfg is written by check; make --from/--only work
            rec.update(status='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
            t0 = time.time()
            try:
                res = getattr(self, 's_' + st)()
            except Exception as e:
                rec.update(status='failed', error=str(e), seconds=round(time.time() - t0))
                self.save()
                print(f'[{st}] FAILED: {e}', file=sys.stderr)
                return 1
            rec.update(status='done' if not self.a.print else 'printed', result=res, seconds=round(time.time() - t0))
            self.save()
            print(f'[{st}] {"done" if not self.a.print else "printed"} in {rec["seconds"]}s')
        if 'report' in names and not self.a.print:
            r = self.state['stages']
            print('\nSUMMARY')
            for k in ('plan', 'eval', 'export'):
                if r.get(k, {}).get('result'):
                    print(f'  {k}:', json.dumps(r[k]['result'])[:400])
            print(f'  full report: {self.work / "report.json"}')
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True); ap.add_argument('--config', required=True); ap.add_argument('--work', help='default runs/<name>')
    ap.add_argument('--export', help='Behavior Lab / demo export folder (train.jsonl + images/ + audio/)'); ap.add_argument('--text', help='documents or .jsonl for a text-only config; for several, separate with commas')
    ap.add_argument('--speech-pairs-raw', help='pairs.jsonl of spoken replies, encoded to codec codes first'); ap.add_argument('--codec', default='mimi')
    ap.add_argument('--data-dir', help='already tokenised data folder (skips the data stage)'); ap.add_argument('--tokenizer', default='byte')
    ap.add_argument('--gpus', type=int, default=0, help='default: all GPUs found'); ap.add_argument('--max-steps', type=int)
    ap.add_argument('--from', dest='from_stage', choices=STAGES); ap.add_argument('--only', choices=STAGES); ap.add_argument('--force', action='store_true'); ap.add_argument('--print', action='store_true')
    ap.add_argument('--allow-spec-only', action='store_true'); ap.add_argument('--demo', action='store_true', help='the data is from make_demo_export.py: also run the picture/tone test')
    sys.exit(Pipeline(ap.parse_args()).go())


if __name__ == '__main__':
    main()
