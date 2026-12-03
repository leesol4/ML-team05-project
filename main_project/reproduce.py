"""1129 재현 드라이버 — 분할 검증 → 피처 캐시 → 10개 관점 LightGBM 재학습 → 1129 분석·곡선 → 보고값과 대조

1129는 1122의 관점별 LightGBM 10개를 그대로 두고 확률 결합 규칙만 바꿨다(산술 평균 → 기하 평균).
따라서 재현 = (1) 1122 코드로 관점별 모델을 다시 학습해 확률을 만들고 (2) 그 확률에 1129 규칙을 적용하는 것이다.
학습 설정(관점, LightGBM 파라미터, 반복 횟수, seed)은 configs/의 동결 파일과 코드에 고정돼 있고, 이 드라이버는 아무것도 새로 고르지 않는다.

단계 (--stage)
  check  : q00 분할 검증 (Train/Validation/Test 크기·중복·URL 누수·CV fold·학습 행)
  setup  : 입력 확인 → raw 캐시(c00 PKL 또는 c00b raw_linked) → full·nosize 피처(clean_features.npz, 없으면 n01) → prefix 3개·slice 5개 관점 피처
  train  : 재학습. results/P01 = S1 Closed95 관점 10개 × fold 0·1·2(CV)·9(Train→Val)·10(Train→Test)·11(Train+Val→Test 재학습)
                   results/P04 = S1 Open96, S1 Binary, S0 Closed95, S0 Open96 관점 10개씩 (Train→Val·Test)
  eval   : q03·q04~q12 실행(결합 규칙 비교, Test 표, ROC·PR 곡선) → reference/의 1129 보고값과 대조 → results/compare_*.csv
  figures: 보고서 그림 6개(make_figures.py). 이번 실행의 확률·분석 결과에서 계산 (CV·Validation, Test는 fig5만)
  bundle : 학습한 확률 파일(P01, P04)을 results/probabilities_bundle.zip으로 묶는다 (채점·로컬 평가용, 해시·학습 환경 기록 포함)
  all    : check → setup → train → eval → figures

사용: python reproduce.py [--stage ...] [--scope all|test] [--parallel N] [--fresh] [--dry-run] [--bundle ZIP]
  --scope test   : Test 표(q10)·곡선(q12)에 필요한 것만 학습 (fold 9·10·11 + P04). CV fold 0~2 생략 → q03·q06·q08·q11 생략
  --parallel N   : 학습·피처 작업을 N개까지 동시에 실행 (기본 1 = 순서대로). 작업마다 LightGBM 스레드는 NJOBS로 같으므로
                   N을 바꿔도 결과는 같다. 서버 예: NJOBS=16, --parallel 8 (16 × 8 = 128코어)
  --fresh        : 기존 results/P01, P04를 results/_backup_<시각>/으로 옮긴 뒤 전부 재학습 (삭제하지 않음)
  --bundle ZIP   : 학습 대신 bundle 단계가 만든 확률 파일 묶음을 results/에 풀고(해시 확인) 쓴다. 보통 --stage eval과 함께
환경 변수: WF_DATA, WF_CACHE, WF_RESULTS (src/common.py), NJOBS (모델 하나의 LightGBM 스레드 수, 같은 값이면 같은 결과), WF_PARALLEL (--parallel 기본값)

재현 보장
  - 각 모델은 seed·설정이 고정된 독립 작업이고 자기 파일에만 쓴다 → 동시에 돌려도 순서대로 돌린 것과 같은 확률이 나온다
  - 결과에 영향을 주는 것은 NJOBS(모델 하나의 스레드 수)뿐이다. results/run_info.json에 기록하고, 다른 NJOBS로 이어 돌리면 멈춘다
  - 파일은 임시 이름으로 쓴 뒤 바꾸므로(common.save_npz) 중단 후 다시 실행해도 반쯤 쓴 파일을 건너뛰는 일이 없다
"""
import argparse, hashlib, json, os, platform, shutil, signal, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent
SRC, REF = REPO / 'src', REPO / 'reference'
sys.path.insert(0, str(SRC))
VIEWS = json.loads((REPO / 'configs' / 'frozen_s1_closed95_multiview.json').read_text(encoding='utf-8'))['views']   # 관점 목록은 동결 설정 한 곳에서
PREFIX, SLICES = [300, 1000, 3000], ['S1000', 'W1000_3000', 'S3000', 'S300', 'S100']
P04_TASKS = [('S1', 'open96'), ('S1', 'binary'), ('S0', 'closed95'), ('S0', 'open96')]
# (스크립트, 인자, 필요한 scope)
ANALYSES = [('q03_meta_learner.py', [], 'all'), ('q04_binary_threshold.py', ['--test'], 'test'), ('q06_geo_eval.py', [], 'all'),
            ('q07_open96_hybrid.py', [], 'test'), ('q08_why_geo.py', [], 'all'), ('q09_binary_views.py', [], 'test'),
            ('q10_test_v2.py', [], 'test'), ('q11_rules_ablation.py', [], 'all'), ('q12_curves.py', [], 'test')]
# 대조: 파일, 행을 구분하는 열
COMPARE = {'Q10_test_v2.csv': ['protocol', 'task', 'part', 'model', 'target_val_fpr', 'th_rule'],
           'Q06_geo_eval.csv': ['protocol', 'task', 'part', 'rule', 'target_val_fpr', 'th_rule'],
           'Q07_open96_hybrid.csv': ['protocol', 'conf', 'site', 'target_val_fpr'],
           'Q09_binary_views.csv': ['model']}
BUNDLE = 'probabilities_bundle.zip'


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def file_sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


class Runner:
    def __init__(self, dry, parallel):
        from common import CACHE, OUT, RAW_DATA, DATA, find_input   # 경로는 common.py 한 곳에서
        self.cache, self.out, self.raw, self.data, self.find, self.dry = CACHE, OUT, RAW_DATA, DATA, find_input, dry
        self.njobs = int(os.environ.get('NJOBS') or os.cpu_count() or 1)
        self.parallel = max(1, parallel)
        t = str(self.njobs)   # 작업마다 스레드 수를 NJOBS로 고정 (numpy/BLAS가 코어를 더 잡아 서로 밀어내지 않게)
        self.env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(SRC), os.environ.get('PYTHONPATH', '')]), 'PYTHONWARNINGS': 'ignore',
                    'MPLBACKEND': 'Agg', 'NJOBS': t, 'OMP_NUM_THREADS': t, 'OPENBLAS_NUM_THREADS': t, 'MKL_NUM_THREADS': t}
        self.jobdir = self.out / 'logs' / f'jobs_{time.strftime("%Y%m%d_%H%M%S")}'
        self.procs = set()   # 실행 중인 하위 프로세스 (중단 시 함께 종료)

    def run(self, script, *args):
        log('$ python', Path(script).name, *map(str, args))
        if self.dry: return
        t0 = time.time(); rc = self.spawn([sys.executable, str(SRC / script), *map(str, args)])
        if rc: raise subprocess.CalledProcessError(rc, script)
        log(f'  done {time.time() - t0:.0f}s')

    def spawn(self, cmd, stdout=None):
        pr = subprocess.Popen(cmd, cwd=SRC, env=self.env, stdout=stdout, stderr=subprocess.STDOUT if stdout else None)
        self.procs.add(pr)
        try: return pr.wait()
        finally: self.procs.discard(pr)

    def stop_all(self):
        for pr in list(self.procs):
            if pr.poll() is None: pr.terminate()
        for pr in list(self.procs):
            try: pr.wait(timeout=30)
            except subprocess.TimeoutExpired: pr.kill()

    def run_many(self, jobs, what):
        """jobs = [(이름, 스크립트, 인자)]. --parallel 1이면 순서대로, 아니면 N개까지 동시에 (출력은 작업별 로그 파일)"""
        if not jobs: log(f'{what}: 할 작업 없음 (이미 있음)'); return
        if self.parallel == 1 or self.dry or len(jobs) == 1:
            if self.dry and self.parallel > 1: log(f'{what}: {len(jobs)}개 작업을 최대 {self.parallel}개씩 동시에 실행 (NJOBS={self.njobs})')
            for i, (name, script, args) in enumerate(jobs, 1):
                log(f'{what} {i}/{len(jobs)}', name); self.run(script, *args)
            return
        self.jobdir.mkdir(parents=True, exist_ok=True)
        log(f'{what}: {len(jobs)}개 작업, 동시에 {self.parallel}개 × LightGBM {self.njobs}스레드 (작업별 로그: {self.jobdir})')

        def one(job):
            name, script, args = job; t0 = time.time(); lp = self.jobdir / f'{name}.log'
            with open(lp, 'w') as f:
                rc = self.spawn([sys.executable, '-u', str(SRC / script), *map(str, args)], stdout=f)
            return name, rc, time.time() - t0, lp

        failed, done, t0 = [], 0, time.time()
        with ThreadPoolExecutor(self.parallel) as ex:
            futs = [ex.submit(one, j) for j in jobs]
            try:
                for fu in as_completed(futs):
                    if fu.cancelled(): continue
                    name, rc, sec, lp = fu.result(); done += 1
                    if rc:
                        failed.append(name); log(f'  실패 {name} (종료 코드 {rc}) — 로그 {lp}')
                        print(''.join(lp.read_text(errors='replace').splitlines(True)[-15:]), flush=True)
                        for f in futs: f.cancel()   # 아직 시작 안 한 작업은 취소, 돌고 있는 작업은 끝까지 기다림
                    else:
                        log(f'  {what} {done}/{len(jobs)} 완료 {name} {sec:.0f}s (경과 {(time.time() - t0) / 60:.0f}분)')
            except KeyboardInterrupt:   # Ctrl-C 또는 kill(SIGTERM): 대기 작업 취소, 실행 중인 작업 종료
                for f in futs: f.cancel()
                self.stop_all()
                sys.exit(f'{what}: 중단됨. 실행 중이던 작업을 종료했다 (완료 {done}/{len(jobs)}). 같은 명령으로 다시 실행하면 이어서 한다')
        if failed: sys.exit(f'{what}: 작업 {len(failed)}개 실패 {failed}. 로그 확인 후 같은 명령으로 다시 실행하면 끝난 작업은 건너뛴다')

    # ---------------------------------------------------------------- check
    def check(self):
        self.need_inputs(); self.run('q00_split_check.py')

    def need_inputs(self):
        miss = [n for n in ('feature_matrix.npz', 'trace_metadata.csv', 'split_manifest.csv') if not (self.data / n).exists()]
        if miss: sys.exit(f'입력 데이터가 없습니다 (WF_DATA={self.raw}): {miss}\n필요한 파일: data/README.md')

    # ---------------------------------------------------------------- setup
    def setup(self):
        self.need_inputs()
        if not ((self.cache / 'raw_mon.npz').exists() and (self.cache / 'raw_unmon.npz').exists()):
            if self.find('mon_standard.pkl') and self.find('unmon_standard10.pkl'): self.run('c00_cache_raw.py')
            elif self.find('raw_linked.npz'): self.run('c00b_raw_from_linked.py')
            else: sys.exit('raw trace가 없습니다: WF_DATA에 mon_standard.pkl+unmon_standard10.pkl 또는 raw_linked.npz, 또는 WF_CACHE에 raw_*.npz')
        # raw 캐시 다음의 피처 계산은 서로 독립 (각각 코어 1개, 메모리 약 1~2GB) → --parallel이면 동시에
        jobs, n01 = [], False
        if not (self.cache / 'clean_features.npz').exists():
            src = self.find('clean_features.npz')
            if src:   # 팀 노트북이 만든 원래 피처 (1122가 쓴 것)
                log('copy', src, '-> cache/clean_features.npz'); self.dry or shutil.copy2(src, self.cache / 'clean_features.npz')
            else:     # 없으면 n01로 같은 식을 다시 계산 (1122 prepare_full_view_cache와 같은 대체)
                log('clean_features.npz 없음 → n01_team_features.py로 생성 (노트북 원본과 소수점 차이가 날 수 있음)'); n01 = True
                if not (self.cache / 'team_clean_K50.npz').exists(): jobs.append(('n01_K50', 'n01_team_features.py', [50]))
        jobs += [(f'extract_P{P}', 'p01_s1_views.py', ['extract', P]) for P in PREFIX if not (self.cache / f'team_prefix_K50_P{P}.npz').exists()]
        jobs += [(f'slice_{s}', 'p01_s1_views.py', ['slice', s]) for s in SLICES if not (self.cache / f'team_slice_K50_{s}.npz').exists()]
        self.run_many(jobs, 'setup')
        if n01: self.dry or shutil.copy2(self.cache / 'team_clean_K50.npz', self.cache / 'clean_features.npz')
        log('setup ok')

    # ---------------------------------------------------------------- train (재학습)
    def folds(self, scope): return [9, 10, 11] if scope == 'test' else [0, 1, 2, 9, 10, 11]

    def prob_files(self, scope):
        return [self.out / 'P01' / f'{v}_f{f}_s0.npz' for f in self.folds(scope) for v in VIEWS] + \
               [self.out / 'P04' / f'{pr}_{t}_{v}.npz' for pr, t in P04_TASKS for v in VIEWS]

    def existing_probs(self):
        return [p for d in ('P01', 'P04') if (self.out / d).exists() for p in (self.out / d).glob('*.npz')]

    def backup(self):
        dst = self.out / f'_backup_{time.strftime("%Y%m%d_%H%M%S")}'
        for d in ('P01', 'P04'):
            if (self.out / d).exists() and any((self.out / d).iterdir()):
                log(f'move results/{d} -> {dst.name}/{d}')
                if not self.dry: dst.mkdir(exist_ok=True); shutil.move(str(self.out / d), str(dst / d))
        if (self.out / 'run_info.json').exists() and not self.dry:
            dst.mkdir(exist_ok=True); shutil.move(str(self.out / 'run_info.json'), str(dst / 'run_info.json'))

    def run_info(self):
        """결과에 영향을 주는 설정(NJOBS)과 환경을 기록. 이미 다른 NJOBS로 학습한 파일이 있으면 섞지 않도록 멈춘다"""
        path = self.out / 'run_info.json'
        if path.exists():
            old = json.loads(path.read_text(encoding='utf-8'))
            if old.get('NJOBS') != self.njobs and self.existing_probs():
                sys.exit(f'results/의 확률 파일은 NJOBS={old.get("NJOBS")}로 학습됐습니다 (지금 NJOBS={self.njobs}).\n'
                         f'  같은 NJOBS로 이어 돌리거나, --fresh로 기존 결과를 백업하고 처음부터 다시 학습하세요.')
            return
        if self.existing_probs():
            log('주의: run_info.json 없이 학습된 확률 파일이 있습니다. 같은 NJOBS로 학습한 것인지 확인하세요 (--fresh로 새로 시작 가능)')
        if self.dry: log(f'run_info: NJOBS={self.njobs} (dry-run이라 기록하지 않음)'); return
        from common import env_info
        info = {'NJOBS': self.njobs, 'host': platform.node(), 'cpu_count': os.cpu_count(), 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                **env_info()}
        path.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding='utf-8')
        log('run_info:', info)

    def train(self, scope):
        self.run_info()
        (self.out / 'P01').mkdir(exist_ok=True); (self.out / 'P04').mkdir(exist_ok=True)
        # 오래 걸리는 작업(Open96·Binary, 행 수가 많음)을 먼저 시작해 동시 실행 시 끝나는 시각을 당긴다. 순서는 결과에 영향 없음
        jobs = [(f'P04_{pr}_{t}_{v}', 'p04_multiview_transfer.py', [pr, t, v]) for pr, t in P04_TASKS for v in VIEWS] + \
               [(f'P01_{v}_f{f}', 'p01_s1_views.py', [v, f, 0]) for f in self.folds(scope) for v in VIEWS]
        want = self.prob_files(scope)
        out_of = {f'P04_{pr}_{t}_{v}': self.out / 'P04' / f'{pr}_{t}_{v}.npz' for pr, t in P04_TASKS for v in VIEWS}
        out_of.update({f'P01_{v}_f{f}': self.out / 'P01' / f'{v}_f{f}_s0.npz' for f in self.folds(scope) for v in VIEWS})
        todo = [j for j in jobs if not out_of[j[0]].exists()]
        log(f'학습할 모델 {len(todo)}개 / 전체 {len(want)}개 (나머지는 이미 있음)')
        self.run_many(todo, 'train')
        if not self.dry: self.check_files(scope)

    def check_files(self, scope):
        miss = [p.name for p in self.prob_files(scope) if not p.exists()]
        if miss: sys.exit(f'확률 파일 {len(miss)}개가 없습니다: {miss[:5]} ... (--stage train 먼저, 또는 --bundle)')
        log(f'probability files ok ({len(self.prob_files(scope))})')

    # ---------------------------------------------------------------- bundle (채점·로컬 평가용)
    def bundle(self):
        files = sorted(self.existing_probs())
        if not files: sys.exit('묶을 확률 파일이 없습니다 (--stage train 먼저)')
        info = json.loads((self.out / 'run_info.json').read_text(encoding='utf-8')) if (self.out / 'run_info.json').exists() else {}
        man = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'run_info': info,
               'files': {f'{p.parent.name}/{p.name}': file_sha256(p) for p in files}}
        dst = self.out / BUNDLE; log(f'bundle {len(files)} files -> {dst}')
        if self.dry: return
        tmp = dst.with_name(dst.name + '.tmp')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:   # npz는 이미 압축돼 있음
            z.writestr('bundle_manifest.json', json.dumps(man, indent=1, ensure_ascii=False))
            for p in files: z.write(p, f'{p.parent.name}/{p.name}')
        os.replace(tmp, dst); log(f'bundle ok: {dst.stat().st_size / 2**20:.0f} MB, sha256 {file_sha256(dst)}')

    def unbundle(self, path):
        path = Path(path).expanduser().resolve()
        if not path.exists(): sys.exit(f'번들 파일이 없습니다: {path}')
        with zipfile.ZipFile(path) as z:
            man = json.loads(z.read('bundle_manifest.json'))
            names = list(man['files'])
            bad = [n for n in names if not (n.count('/') == 1 and n.split('/')[0] in ('P01', 'P04') and n.endswith('.npz') and '..' not in n)]
            if bad: sys.exit(f'번들에 예상하지 못한 경로가 있습니다: {bad[:3]}')
            clash = [n for n in names if (self.out / n).exists() and file_sha256(self.out / n) != man['files'][n]]
            if clash: sys.exit(f'results/에 번들과 다른 확률 파일 {len(clash)}개가 있습니다 (예: {clash[0]}). --fresh로 백업한 뒤 다시 실행하세요')
            log(f'unbundle {path.name}: {len(names)} files, 학습 환경 {man.get("run_info", {}).get("host")} NJOBS={man.get("run_info", {}).get("NJOBS")}')
            if self.dry: return
            for n in names:
                if (self.out / n).exists(): continue
                (self.out / n).parent.mkdir(parents=True, exist_ok=True)
                tmp = self.out / (n + '.tmp'); tmp.write_bytes(z.read(n))
                if file_sha256(tmp) != man['files'][n]: tmp.unlink(); sys.exit(f'해시 불일치: {n} (번들이 손상됨)')
                os.replace(tmp, self.out / n)
            if man.get('run_info'): (self.out / 'run_info.json').write_text(json.dumps(man['run_info'], indent=1, ensure_ascii=False), encoding='utf-8')
        log('unbundle ok (해시 확인 완료)')

    # ---------------------------------------------------------------- eval
    def eval(self, scope):
        if not self.dry: self.check_files(scope)
        self.run('q00_split_check.py')   # 학습된 확률 파일의 평가 행까지 다시 확인
        for script, args, sc in ANALYSES:
            if scope == 'test' and sc == 'all': log('skip', script, '(CV fold 필요: --scope all)'); continue
            self.run(script, *args)
        if not self.dry: compare(self.out)


def compare(out):
    """results/의 재계산 결과를 reference/의 1129 보고값과 비교 → compare_*.csv"""
    import pandas as pd
    pd.set_option('display.width', 220); summary = []
    for name, keys in COMPARE.items():
        if not (out / name).exists(): continue
        new, ref = pd.read_csv(out / name), pd.read_csv(REF / name)
        k = [c for c in keys if c in ref.columns]
        for d in (new, ref): d[k] = d[k].fillna('-').astype(str)
        num = [c for c in ref.columns if c not in k and c != 'threshold' and pd.api.types.is_numeric_dtype(ref[c])]
        m = ref.merge(new, on=k, suffixes=('_ref', '_new'))
        long = []
        for c in num:
            sub = m[k + [f'{c}_ref', f'{c}_new']].dropna()
            for _, r in sub.iterrows():
                long.append({**{x: r[x] for x in k}, 'metric': c, 'reported_1129': r[f'{c}_ref'], 'retrained': r[f'{c}_new'],
                             'diff_pp': (r[f'{c}_new'] - r[f'{c}_ref']) * (1 if c in ('AUC', 'threshold') else 100)})
        t = pd.DataFrame(long); t.to_csv(out / f'compare_{name}', index=False)
        summary.append({'file': name, 'rows_matched': len(m), 'rows_reference': len(ref), 'max_abs_diff_pp': float(t.diff_pp.abs().max()) if len(t) else float('nan')})
        if name == 'Q10_test_v2.csv':   # 성능표 핵심 행
            sel = (t.part != 'validation') & (t.metric.isin(['Accuracy', 'MacroF1', 'TPR_site', 'FPR', 'Precision', 'TPR', 'F1', 'AUC'])) & \
                  (((t.task == 'open96') & (((t.protocol == 'S1') & (t.target_val_fpr == '0.03')) | ((t.protocol == 'S0') & (t.target_val_fpr == '0.02')))) |
                   ((t.task == 'binary') & (t.th_rule == '0.5')) | (t.task == 'closed95'))
            print('\n== Test 성능표: 1129 보고값 vs 재학습 (diff_pp: %p, AUC는 원 단위) ==')
            print(t[sel].drop(columns=['target_val_fpr', 'th_rule']).round(4).to_string(index=False))
    print('\n== 파일별 최대 차이 ==\n' + pd.DataFrame(summary).round(3).to_string(index=False))
    print('같은 서버·같은 NJOBS면 매번 같은 값이 나온다. 다른 CPU·스레드 수에서는 LightGBM extra_trees 트리가 달라져 0.5%p 안팎 차이가 날 수 있다.')




if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['check', 'setup', 'train', 'eval', 'figures', 'bundle', 'all'], default='all')
    ap.add_argument('--scope', choices=['all', 'test'], default='all')
    ap.add_argument('--parallel', type=int, default=int(os.environ.get('WF_PARALLEL') or 1), help='동시에 돌릴 작업 수 (기본 1)')
    ap.add_argument('--fresh', action='store_true', help='기존 P01·P04를 백업 폴더로 옮기고 전부 재학습')
    ap.add_argument('--dry-run', action='store_true', help='실행할 명령만 출력')
    ap.add_argument('--bundle', metavar='ZIP', help='학습 대신 bundle 단계가 만든 확률 파일 묶음을 풀어서 사용')
    ap.add_argument('--allow-local', action='store_true', help=argparse.SUPPRESS)   # 예전 옵션 (이제 로컬 실행을 막지 않음)
    a = ap.parse_args()
    def _term(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)   # kill로 멈춰도 하위 작업이 남지 않게
    R = Runner(a.dry_run, a.parallel)
    log('repo:', REPO, '| python:', sys.executable, '| host:', platform.node(), '| cpu:', os.cpu_count(), '| NJOBS:', R.njobs, '| parallel:', R.parallel)
    log('data:', R.raw, '| cache:', R.cache, '| results:', R.out)
    if R.njobs * R.parallel > (os.cpu_count() or 1):
        log(f'주의: NJOBS × parallel = {R.njobs * R.parallel} > 코어 {os.cpu_count()}개. 느려질 수 있다 (결과는 같음)')
    try:
        if a.fresh and (a.stage in ('train', 'all') or a.bundle): R.backup()
        if a.bundle:   # 채점·로컬: 서버에서 학습한 확률 파일로 평가만 (check → eval → figures, setup·train 생략)
            R.unbundle(a.bundle)
        if a.stage in ('check', 'all'): R.check()
        if a.stage in ('setup', 'all') and not a.bundle: R.setup()
        if a.stage in ('train', 'all') and not a.bundle: R.train(a.scope)
        if a.stage in ('eval', 'all'): R.eval(a.scope)
        if a.stage in ('figures', 'all'): R.run('make_figures.py')
        if a.stage == 'bundle': R.bundle()
    except KeyboardInterrupt:
        R.stop_all(); sys.exit('중단됨. 같은 명령으로 다시 실행하면 끝난 작업은 건너뛴다')
    log('ALL DONE')
