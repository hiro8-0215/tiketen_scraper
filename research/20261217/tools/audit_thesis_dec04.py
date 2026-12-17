"""Validate the pinned Dec 4 development re-audit and render its thesis tables."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/thesis_20261206'
MODELS = ROOT/'hybrid_AI_model19/artifacts'
PRIOR = MODELS/'development_labels_20261127_20261204_turnover_guard.json'
DEMAND = MODELS/'demand_paired_later_origin_20261127_20261204.json'
PRICE = MODELS/'paired_price_with_qwen_20261127_20261204.json'
RECEIPT = ROOT/('decision_support_models/future_validation/artifacts/future_holdout_inputs/'
                'target_20261127_60bd506/snapshot_evidence.json')
DOC = ROOT/'docs/collection_and_model_improvement_20261115.md'
HORIZONS = ('1','3','5','7')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(f'Dec 4 thesis: {what}')


def audit(path):
    report, prior, receipt = map(load,(path,PRIOR,RECEIPT))
    require(report['schema']=='dec04_development_outcome_redesign_v1'
            and report['scope']=='same_archived_window_not_new_holdout', 'unexpected schema or trial scope')
    require(all(report[k] is False for k in ('new_task_model_accuracy_scored','real_purchase_outcomes_observed',
                                             'trained_or_modified_existing_models','production_changes')),
            'the release is an outcome diagnostic only')
    require(sha(PRIOR)==report['reference_sha256'] and sha(RECEIPT)==report['source_receipt_sha256'],
            'archive evidence has changed')
    require(report['origin_commit']==receipt['commit']==prior['origin_commit']
            and report['endpoint_commit']==prior['endpoint_commit']
            and report['origin_jst']==prior['observed_origin_jst']
            and report['endpoint_jst']==prior['verified_through_jst'], 'different snapshot pair or clock')
    state,sale=report['state_at_horizon'],report['sale_before_show']
    strict,show,series=(report['alternative'][key]['horizons'] for key in
                       ('strict','public_show','public_event_series'))
    buy=report['strict_joint_buy_proxy']
    require(all(set(d)==set(HORIZONS) for d in (state,sale,strict,show,series,buy)), 'wrong horizon coverage')
    expected_terms=(('event','performance_date_time_venue','quantity','seat_tier','handover_channel','handover_timing'),
                    ('event','quantity','performance'),('event','quantity'))
    for key, terms in zip(('strict','public_show','public_event_series'),expected_terms):
        require(set(report['alternative'][key]['required_conditions'])==set(terms), f'{key} conditions differ')
    doc=DOC.read_text(encoding='utf-8').split('### 12/06追加確認：11/27→12/04の既存データで評価定義を比較',1)[1]
    demand=load(DEMAND)
    require(demand['status']=='later_already_used_demand_diagnostic_not_prospective'
            and (demand['origin_jst'],demand['end_jst'])==(report['origin_jst'],report['endpoint_jst'])
            and [v for k,v in demand['input_sha256'].items() if k.replace('\\','/').endswith('/'+PRIOR.name)]
                ==[sha(PRIOR)], 'old demand forecast diagnostic is not the same period')
    for h in HORIZONS:
        for group in (state,sale,strict,show,series):
            v=group[h]
            require(v['total']==5514==v['confirmed']+v['unknown']
                    and v['confirmed']==sum(v['counts'].values())
                    and min(v['unknown'],*v['counts'].values())>=0,
                    f'{h}d label count does not balance')
        for group, field in ((state,'demand_outcomes'),(strict,'alternative_outcomes')):
            actual={'-1':group[h]['unknown'],**group[h]['counts']}
            require({k:v for k,v in actual.items() if v}==prior[field][h], f'{h}d original labels differ')
        require(sum(sale[h]['reasons'].values())==5514
                and sale[h]['reasons']['sale_confirmed_before_show_and_by_horizon']==sale[h]['counts']['1'],
                f'{h}d sale evidence differs')
        require(buy[h]['total']==5514 and buy[h]['joint_confirmed']==1 and buy[h]['offer_confirmed']==0,
                f'{h}d buy timing is not the one-row diagnostic described')
        row=' | '.join([f'{h}日',*(f"{x[h]['confirmed']:,}（{x[h]['counts']['1']:,}）"
                            for x in (state,sale,strict,show,series)),str(buy[h]['joint_confirmed'])])
        require(f'| {row} |' in doc, f'{h}d discrepancy against the documented re-audit')
    require((state['7']['confirmed'],state['7']['counts']['1'],sale['7']['confirmed'],sale['7']['counts']['1'],
             sale['7']['sold_before_early_performance'],sale['7']['unknown'],show['7']['confirmed'],
             show['7']['counts']['1'],series['7']['counts']['1'])==(105,25,253,56,31,5261,77,0,4786),
             'headline counts differ from the abstract, discussion or conclusion')
    require(report['alternative']['public_show']['reasons']['7']['unresolved_potentially_cheaper_arrival']==4792,
            'the discussion requires verification of unresolved cheaper arrivals')
    require((demand['horizons']['7']['paired'],demand['horizons']['7']['paired_classes']['1'])==(5,0),
            'old demand prediction pairing disagrees with the chapter')
    price=load(PRICE)
    require(price['origin_commit']==report['origin_commit'] and price['endpoint_commit']==report['endpoint_commit']
            and price['development_endpoint_receipt_sha256']==report['reference_sha256'],
            'the December price comparison belongs to another window')
    aligned=price['results']['reference_price_all_controls_with_qwen']['paired']
    require(report['reference_price_outcome_count_unchanged']==prior['development_confirmed_prices']
            ==aligned['confirmed_rows']==53 and aligned['scored_identical_rows']==aligned['all']['rows']==32
            and aligned['scored_events']==7, 'price target truth and its paired scoring cohort must be distinct')
    metrics=aligned['all']['methods']
    for key,mae,mape in (('frozen_model16','13513','65.6'),('frozen_model18','12065','66.6'),
                         ('show_qwen_candidate','13091','54.6')):
        require(f"{metrics[key]['mae_yen']:.0f}"==mae and f"{metrics[key]['mape_pct']:.1f}"==mape,
                f'paired model {key} numbers differ from the price chapter')
    return report


def markdown_table(caption, columns, rows):
    line=lambda values: '| '+' | '.join(str(v) for v in values)+' |'
    return '\n'.join((f'**{caption}**','',line(columns),line(['---']*len(columns)),*(line(r) for r in rows)))


def result_tables(report):
    demand,alternative,buy=[],[],[]
    for h in HORIZONS:
        for label,key in (('期限時点状態','state_at_horizon'),('公演前売却','sale_before_show')):
            v=report[key][h]
            demand.append((h+'日',label,f"{v['total']:,}",f"{v['confirmed']:,}",f"{v['counts']['1']:,}",f"{v['unknown']:,}"))
        for label,key in (('厳格な代替','strict'),('同公演回','public_show'),
                          ('同シリーズ','public_event_series')):
            v=report['alternative'][key]['horizons'][h]
            alternative.append((h+'日',label,f"{v['total']:,}",f"{v['confirmed']:,}",f"{v['counts']['1']:,}",f"{v['unknown']:,}"))
        v=report['strict_joint_buy_proxy'][h]
        buy.append((h+'日',f"{v['total']:,}",v['joint_confirmed'],v['offer_confirmed'],
                    f"{v['total']-v['joint_confirmed']:,}",'優劣は判定不能'))
    return dict(DEMAND_TABLE=markdown_table('表7.13　従来の需要状態と公演前売却の再集計',
                                           ['期限','定義','起点出品','確定','売却','判定不能'],demand),
                ALTERNATIVE_TABLE=markdown_table('表7.14　公演回・取引条件別の安値出品の再集計',
                                                 ['期限','条件','起点出品','確定','安値あり','判定不能'],alternative),
                BUY_TABLE=markdown_table('表7.15　買い時の評価に必要な両ラベルの確定件数',
                                         ['期限','起点出品','両方確定','代替あり','判定不能','判定'],buy))
