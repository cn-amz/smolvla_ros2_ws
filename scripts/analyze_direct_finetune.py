"""CPU-only analysis for the frozen PyTorch/BC/FPO short comparison."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'rl'))
import numpy as np
from PIL import Image
from banana_finetune.analysis import compare,verify_weights

def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();root=args.output
    dirs=[root/'original',root/'bc-eval',root/'rl-eval'];reports=[read(p/'result.json') for p in dirs]
    protocols=[read(p/'protocol.json') for p in dirs];manifests=[read(p/'physics-manifest.json') for p in dirs]
    seeds=list(range(101,109));analysis=compare(reports,seeds)
    if not all(p['seeds']==seeds and p['noise_protocol']=='iid-decision-v1' for p in protocols):raise ValueError('Mixed evaluation protocol')
    if len({p['base_checkpoint_sha256'] for p in protocols})!=1:raise ValueError('Different base checkpoints')
    weights=[read(root/s/'weights.json') for s in ['bc','fpo']]
    verify_weights(protocols,weights,[str(root/'bc'),str(root/'fpo')])
    for s,metadata in zip(['bc','fpo'],weights):
        with (root/s/'trainable.safetensors').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=metadata['trainable_sha256']:raise ValueError('Evaluated weight artifact changed')
    for key in ['physics_config','mujoco_library_sha256','layout','model_volume_limits','contact_guard_protocol']:
        if not all(m[key]==manifests[0][key] for m in manifests):raise ValueError('Physics differs: '+key)
    sourcehashes=[read(p/'source-sha256.json') for p in dirs]
    if not all(h==sourcehashes[0] for h in sourcehashes):raise ValueError('Source protocol changed between evaluation stages')
    inputs_equal=True
    for seed in seeds:
        cases=[p/f'seed-{seed}' for p in dirs]
        for key in ['state','noise','leftover']:
            arrays=[]
            for case in cases:
                with np.load(case/'t0000.npz',allow_pickle=False) as z:arrays.append(z[key])
            inputs_equal &= all(np.array_equal(a,arrays[0]) for a in arrays)
        for camera in ['wrist','external']:
            arrays=[np.asarray(Image.open(c/f't0000-{camera}.png')) for c in cases]
            inputs_equal &= all(np.array_equal(a,arrays[0]) for a in arrays)
    if not inputs_equal:raise ValueError('Paired t0 observations/noise differ')
    stages=['repeat','bc','original','collect','fpo','bc-eval','rl-eval'];guards={s:read(root/(s+'-guard')/'result.json') for s in stages}
    resources_passed=all(g['status']=='passed' and g['error'] is None and g['returncode']==0
                         and g['post_worker_exit_observation_complete'] is True and g['post_worker_exit_observation_s']>=60
                         and g['owned_process_group_gone'] is True and g['owned_descendants_gone'] is True for g in guards.values())
    training={s:read(root/s/'result.json') for s in ['bc','fpo']}
    update_rows={s:[json.loads(l) for l in (root/s/'updates.jsonl').read_text().splitlines()] for s in ['bc','fpo']}
    demo_sequence_equal=[r['demo_indices'] for r in update_rows['bc']]==[r['demo_indices'] for r in update_rows['fpo']]
    if not demo_sequence_equal:raise ValueError('Paired BC demonstration schedules differ')
    weights_passed=all(v['status']=='complete' and v['completed_updates']==100 and v['frozen_unchanged']
                       and v['trainable_changed'] and v['input_sources_unchanged'] for v in training.values())
    repeat=read(root/'repeat'/'result.json')['repeat']['passed']
    analysis.update(identities_and_initial_inputs_equal=True,resources_passed=resources_passed,training_weights_passed=weights_passed,
                    repeat_passed=repeat,resources=guards,training=training,paired_demo_sequence_equal=demo_sequence_equal,
                    proxy_statistics={'ratio_min':min(r['ratio_min'] for r in update_rows['fpo']),
                                      'ratio_max':max(r['ratio_max'] for r in update_rows['fpo']),
                                      'mean_clip_fraction':float(np.mean([r['clip_fraction'] for r in update_rows['fpo']]))},
                    expand_training=bool(analysis['outcome_expansion_gate'] and analysis['rl_added_value_gate']
                                         and resources_passed and weights_passed and repeat))
    write(root/'analysis.json',analysis)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for method,label in [('bc','BC'),('fpo','FPO + BC')]:
        rows=[json.loads(line) for line in (root/method/'updates.jsonl').read_text().splitlines()]
        x=np.array([r['update'] for r in rows]);y=np.array([r['bc_loss'] for r in rows])
        axes[0,0].plot(x,y,alpha=.2);axes[0,0].plot(x[9:],np.convolve(y,np.ones(10)/10,'valid'),label=label)
    axes[0,0].set(title='Demo CFM (10-update mean)',xlabel='Optimizer updates',ylabel='Loss');axes[0,0].legend()
    bottom=np.zeros(3);methods=['original','bc','rl']
    for outcome,color in [('success','#4c956c'),('drop','#e9b44c'),('timeout','#6486b6'),('model_limit','#ba5c59'),('physics_error','#333333')]:
        values=[analysis['counts'][m][outcome] for m in methods];axes[0,1].bar(methods,values,bottom=bottom,color=color,label=outcome);bottom+=values
    axes[0,1].set(title='Paired fixed-scene noise seeds 101–108',ylabel='Episodes',ylim=(0,8));axes[0,1].legend(fontsize=8)
    for s in ['bc','fpo']:
        trace=[json.loads(l) for l in (root/(s+'-guard')/'resources.jsonl').read_text().splitlines()]
        axes[1,0].plot([r['gpu_used_mib'] for r in trace],label=s.upper())
    axes[1,0].axhline(6144,color='red',ls='--',label='Sampled stop budget');axes[1,0].set(title='Whole-GPU memory, external sampling',xlabel='Samples (~1 s)',ylabel='MiB');axes[1,0].legend()
    rows=[json.loads(l) for l in (root/'fpo'/'updates.jsonl').read_text().splitlines()]
    axes[1,1].plot([r['update'] for r in rows],[r['ratio_mean'] for r in rows],label='Mean FPO proxy ratio')
    axes[1,1].set(title='Proxy ratio (not exact likelihood)',xlabel='Optimizer updates');axes[1,1].legend()
    fig.suptitle('Short direct-network fine-tuning: 100 updates, no convergence claim');fig.savefig(root/'training-comparison.png',dpi=150);plt.close(fig)
    lines=['# SmolVLA直接微调短试验结果','',
           '固定同PyTorch后端、新IID决策噪声协议、原物理保护；任务为lift/hold。100步是短训练回归，不代表收敛。','',
           '| 方法 | success | drop | timeout | model_limit | physics_error |','|---|---:|---:|---:|---:|---:|']
    for m in methods:lines.append('| '+m+' | '+' | '.join(str(analysis['counts'][m][o]) for o in ['success','drop','timeout','model_limit','physics_error'])+' |')
    lines+=['','8个固定场景配对噪声种子不能证明泛化/真实机器人提升。训练301–316独立于这些评测噪声；2001–2050未使用。',
            '旧episode固定噪声101/105与原PyTorch完整动作哈希一致；新协议每个2Hz决策独立采样，不能把新成功率与旧37.5%混作同一比较。','',
            '| 阶段 | 全GPU采样峰值 MiB | Torch分配峰值 MiB | Adam状态 MiB |','|---|---:|---:|---:|']
    for s in ['bc','fpo']:lines.append(f"| {s} | {guards[s]['gpu_peak_sampled_mib']:.0f} | {training[s]['peak_allocated_mib']:.1f} | {training[s]['optimizer_mib']:.1f} |")
    lines+=['','GPU各阶段单模型串行，allocator5120MiB/外部采样6144MiB，均不是全局硬上限；每次退出观察60秒。',
            f"所有资源guard通过：{resources_passed}；冻结VLM/更新权重/源身份通过：{weights_passed}。",
            '', 'FPO代理exp(old_CFM-new_CFM)，K=1同MC、完整50x32 chunk、RTC修正；lambda_BC=1，actor无物体真值/接触输入，无critic，特权量仅用于原奖励/终止。',
            '依据[McAllister等Flow Matching Policy Gradients](https://arxiv.org/abs/2507.21053)，此处SmolVLA+RTC适配是试验，CFM代理不是精确likelihood。',
            '原50条演示已训练过原模型，固定CFM探针仍属于训练分布，不能称独立验证集。','',
            f"BC与FPO的400条demo抽样序列逐项一致：{demo_sequence_equal}；代理ratio范围{analysis['proxy_statistics']['ratio_min']:.5f}–{analysis['proxy_statistics']['ratio_max']:.5f}，平均clip比例{analysis['proxy_statistics']['mean_clip_fraction']:.4f}。",
            f"固定真实demo动作探针最大raw变化：BC={training['bc']['max_raw_action_probe_change']:.6f}，FPO={training['fpo']['max_raw_action_probe_change']:.6f}；不代表所有仿真状态上的漂移上限。",
            f"扩大训练门槛：{'通过，可设计下一轮而非宣称收敛' if analysis['expand_training'] else '未通过，不自动扩大训练'}。",
            f"RL相对原模型新增成功{analysis['rl_vs_original_success_changes']['gained']}个、丢失成功{analysis['rl_vs_original_success_changes']['lost']}个；RL是否胜过BC：{analysis['rl_added_value_gate']}。",
            '', '图像：`training-comparison.png`；机器结果：`analysis.json`；逐回合图像/动作/物理轨迹：`original`、`bc-eval`、`rl-eval`；训练日志/权重：`bc`、`fpo`。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    manifest={str(p.relative_to(root)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in root.rglob('*') if p.is_file() and p.name not in ['completion-manifest.json','pipeline.json','pipeline.log']}
    write(root/'completion-manifest.json',{'files':manifest})

if __name__=='__main__':main()
