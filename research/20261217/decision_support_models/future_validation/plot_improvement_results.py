"""Verify completed saved reports and draw Japanese scientific figures.

Read-only with respect to predictions, source snapshots and fitted models.
Figures are post-hoc diagnostics, not independent tests or purchase profits.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from progress import atomic_json

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_reports(manifest, comparison, report, baseline):
    if manifest.get('status') != 'completed':
        raise ValueError('Diagnostic evaluation is not completed')
    if manifest.get('evaluation_purpose') != 'posthoc_diagnostic_not_independent_test':
        raise ValueError('This plot is specifically for post-hoc improvement diagnostics')
    if not comparison.get('original_report_preserved'):
        raise ValueError('Missing legacy result preservation check')
    if comparison['legacy_reconstruction_max_error'] > 1e-10:
        raise ValueError('The frozen legacy prediction reconstruction does not match')
    if any(v != 0 for v in comparison['nonmonotonic_ticket_paths']['after'].values()):
        raise ValueError('Corrected paths still violate monotonicity')
    horizons = sorted(map(int, comparison['horizons']))
    if horizons != sorted(manifest['evaluation_horizons_days']):
        raise ValueError('Horizon declarations differ')
    for h in map(str, horizons):
        a = comparison['horizons'][h]
        d = report['models']['demand']['horizons'][h]
        old = baseline['models']['demand']['horizons'][h]
        if a['labelled_rows'] != d['labelled_rows'] or a['labelled_rows'] != old['labelled_rows']:
            raise ValueError('Demand comparison populations differ')
        for field in ['accuracy', 'log_loss', 'brier_mean_columns']:
            if not np.isclose(a['after'][field], d['metrics'][field], rtol=0, atol=1e-10):
                raise ValueError('Corrected report mismatch: ' + field)
            if not np.isclose(a['before'][field], old['metrics'][field], rtol=0, atol=1e-10):
                raise ValueError('Legacy report mismatch: ' + field)
        for kind in ['demand', 'alternative']:
            item = report['models'][kind]['horizons'][h]
            if item['prediction_rows'] != item['labelled_rows']+item['unknown_rows']:
                raise ValueError('Prediction/known/unknown counts do not reconcile')
            if sum(item['metrics']['class_counts'].values()) != item['labelled_rows']:
                raise ValueError('Class counts do not reconcile')
    return horizons


def configure_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ['Meiryo', 'Yu Gothic', 'Noto Sans CJK JP', 'MS Gothic']
                 if name in available), None)
    if not font:
        raise RuntimeError('A Japanese font is required to avoid unreadable chart labels')
    plt.rcParams.update({'font.family': font, 'font.size': 14, 'axes.titlesize': 16,
        'axes.labelsize': 14, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
        'legend.fontsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    return plt, font


def style(ax, ylabel, ylim):
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def plot_results(folder, output):
    manifest = load(folder/'manifest.json')
    comparison = load(folder/'comparison.json')
    report = load(folder/'strict_report.json')
    baseline_folder = Path(comparison['baseline_run'])
    baseline_manifest = load(baseline_folder/'manifest.json')
    if baseline_manifest.get('status') != 'completed':
        raise ValueError('Original validation is incomplete')
    baseline = load(baseline_folder/'strict_report.json')
    horizons = validate_reports(manifest, comparison, report, baseline)
    sources = [folder/'manifest.json', folder/'comparison.json', folder/'strict_report.json',
               baseline_folder/'manifest.json', baseline_folder/'strict_report.json']
    source_hashes = {str(p.resolve()): digest(p) for p in sources}
    plt, font = configure_matplotlib()
    output.mkdir(parents=True, exist_ok=True)
    old_color, new_color, gray = '#D97732', '#176BA0', '#666666'
    x = np.arange(len(horizons))
    labels = [f'{h}日' for h in horizons]
    note = '10/27入力 → 11/4観測。同じ保存モデル・同じ入力の修正診断。独立テストではありません。'
    figures = []

    def save(fig, name, footer, bottom=.24):
        fig.text(.06, .035, footer, fontsize=11, color='#444444', va='bottom')
        fig.subplots_adjust(left=.08, right=.97, bottom=bottom, top=.78, wspace=.30)
        for suffix in ['png', 'svg']:
            path = output/(name+'.'+suffix)
            fig.savefig(path, dpi=150)
            figures.append(path)
        plt.close(fig)

    # Probability quality is distinct from hard classification accuracy.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('需要予測：確率の矛盾は改善、分類精度の改善は限定的', x=.06, ha='left', fontsize=19, y=.96)
    fig.text(.06, .87, note, fontsize=12)
    ax = axes[0]
    for key, name, color, marker, linestyle in [('before','修正前',old_color,'s','-'),
            ('raw','補正なし（参考）',gray,'^',':'),('after','修正後',new_color,'o','-')]:
        values = [comparison['horizons'][str(h)][key]['log_loss'] for h in horizons]
        ax.plot(x, values, color=color, marker=marker, linestyle=linestyle, linewidth=2, label=name)
        if key in ['before','after']:
            for i, v in enumerate(values):
                ax.annotate(f'{v:.3f}', (i,v), xytext=(0,9 if key=='before' else -20),
                            textcoords='offset points', ha='center', fontsize=11)
    ax.set_title('確率品質：小さいほどよい', loc='left', pad=13)
    style(ax, 'Log loss（無単位）', (0, max(3.4, comparison['horizons'][str(horizons[-1])]['before']['log_loss']*1.15)))
    ax.set_xticks(x, labels)
    ax.legend(loc='upper left', frameon=False)
    ax = axes[1]
    before = [comparison['horizons'][str(h)]['before']['accuracy']*100 for h in horizons]
    after = [comparison['horizons'][str(h)]['after']['accuracy']*100 for h in horizons]
    always = [report['models']['demand']['horizons'][str(h)]['always_active_or_no_arrival']['accuracy']*100 for h in horizons]
    for values, name, color, marker, ls in [(before,'修正前',old_color,'s','-'),
            (after,'修正後',new_color,'o','-'),(always,'常に「継続」',gray,'^','--')]:
        ax.plot(x, values, label=name, color=color, marker=marker, linestyle=ls, linewidth=2)
    for i,v in enumerate(after):
        ax.annotate(f'{v:.2f}%', (i,v), xytext=(0,-22), textcoords='offset points', ha='center', fontsize=12)
    style(ax, '正解率（%）', (0,100))
    ax.set_title('分類精度：大きいほどよい', loc='left', pad=13)
    ax.set_xticks(x, labels)
    ax.legend(loc='lower left', frameon=False)
    counts = [comparison['horizons'][str(h)]['labelled_rows'] for h in horizons]
    save(fig, '01_demand_quality',
         '需要の評価件数（1/3/5/7日）: '+ ' / '.join(f'{n:,}' for n in counts)+'件。未知は除外。\n'
         '売却・削除確率の単調性違反は599件・846件から両方0件。分類の弱さは残っています。')

    # Show unknown rows, rather than presenting positive-only accuracy as success.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('代替と買い時：評価できる範囲と、残った課題', x=.06, ha='left', fontsize=19, y=.96)
    fig.text(.06, .87, note, fontsize=12)
    ax = axes[0]
    sections = [report['models']['alternative']['horizons'][str(h)] for h in horizons]
    positive = np.array([r['metrics']['class_counts']['1'] for r in sections])
    negative = np.array([r['metrics']['class_counts']['0'] for r in sections])
    unknown = np.array([r['unknown_rows'] for r in sections])
    ax.barh(x, positive, color=new_color, label='代替あり')
    ax.barh(x, negative, left=positive, color=old_color, label='代替なし')
    ax.barh(x, unknown, left=positive+negative, color='#D3D8DD', label='判定不能')
    for i,(p,n,u) in enumerate(zip(positive,negative,unknown)):
        ax.text(p/2,i,f'{p:,}',ha='center',va='center',color='white',fontsize=12)
        ax.text(p+n+u/2,i,f'{u:,}',ha='center',va='center',fontsize=12)
    ax.set_yticks(x, [f'{h}日\n負例 {int(n):,}件' for h,n in zip(horizons,negative)])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r['prediction_rows'] for r in sections)*1.02)
    ax.set_xlabel('予測件数（件）')
    ax.set_title('代替の正解ラベルの充足状況', loc='left', pad=13)
    ax.legend(loc='upper left', bbox_to_anchor=(0,-.24), ncol=3, frameon=False)
    ax = axes[1]
    usable = [(h, report['buy_timing']['profiles']['balanced'].get(str(h))) for h in horizons]
    usable = [(h,r) for h,r in usable if isinstance(r,dict) and 'mean_regret_yen' in r]
    if not usable:
        raise ValueError('No supported buy-policy comparisons')
    bx = np.arange(len(usable)); width=.32
    model = [r['mean_regret_yen'] for _,r in usable]
    wait = [r['always_wait']['mean_regret_yen'] for _,r in usable]
    for offset, values, name, color in [(-width/2,model,'固定モデル方針',new_color),
                                       (width/2,wait,'常に待つ',gray)]:
        bars=ax.bar(bx+offset,values,width,label=name,color=color)
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=6,fontsize=13)
    ax.set_xticks(bx,[f'{h}日\n評価 {r["rows"]:,}件' for h,r in usable])
    style(ax,'平均代理損失（円）',(0,max(model+wait)*1.3))
    ax.set_title('買い時：小さいほどよい',loc='left',pad=13)
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.24),ncol=2,frameon=False)
    save(fig,'02_evidence_and_buy_policy',
         '5・7日の代替は「なし」が0件。総合的な分類精度と買い時の評価は未成立。\n'
         '買い時は固定ペナルティによる代理損失で、実購入利益や価格予測MAEではありません。', bottom=.32)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('需要の売却判定：長期の見逃しは依然として多い', x=.06, ha='left', fontsize=19, y=.96)
    fig.text(.06,.87,note,fontsize=12)
    for ax, metric, title in zip(axes,['class_1_recall','class_1_precision'],
            ['売却の検出率（recall）','売却と予測したものの的中率（precision）']):
        for key,name,color,marker in [('before','修正前',old_color,'s'),('after','修正後',new_color,'o')]:
            values=[comparison['horizons'][str(h)][key][metric]*100 for h in horizons]
            ax.plot(x,values,marker=marker,color=color,label=name,linewidth=2)
            if key=='after':
                for i,v in enumerate(values):
                    ax.annotate(f'{v:.1f}%',(i,v),xytext=(0,10),textcoords='offset points',ha='center',fontsize=12)
        style(ax,'割合（%）',(0,100))
        ax.set_title(title,loc='left',pad=13)
        ax.set_xticks(x,labels)
        ax.legend(frameon=False,loc='upper right')
    support=[report['models']['demand']['horizons'][str(h)]['metrics']['class_counts']['1'] for h in horizons]
    save(fig,'03_sold_detection',
         '実際の売却件数（1/3/5/7日）: '+' / '.join(str(n) for n in support)+'件。\n'
         '保存済み確率の最大値で状態を判定。今回の正解を使った閾値調整はしていません。')
    for path, value in source_hashes.items():
        if digest(Path(path)) != value:
            raise ValueError('Source report changed during plotting: ' + path)
    result = {'status':'completed', 'training_executed':False,'source_reports_unchanged':True,
        'evaluation_purpose':manifest['evaluation_purpose'], 'diagnostic_run':str(folder.resolve()),
        'created_at_utc':datetime.now(timezone.utc).isoformat(), 'japanese_font':font,
        'source_hashes':source_hashes, 'figures':{str(p.resolve()):digest(p) for p in figures},
        'checks':['completed manifests','matching legacy reconstruction','same labelled cohorts',
                  'matching before/after scores','reconciled class/unknown counts','source hashes unchanged']}
    atomic_json(output/'plot_manifest.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,help='Completed diagnostic folder; defaults to diagnostic_latest')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    folder=args.folder or Path(load(HERE/'artifacts/diagnostic_latest.json')['folder'])
    output=args.output or HERE/'artifacts'/('figures_'+folder.name)
    result=plot_results(folder.resolve(),output.resolve())
    print(json.dumps({'status':result['status'],'figures':list(result['figures']),
                      'report':str(output/'plot_manifest.json')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
