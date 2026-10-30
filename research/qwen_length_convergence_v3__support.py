"""Reuse the reviewed Windows identity guard and arithmetic metrics; ACC selection."""
from research.balanced_per_model_length_v2__support import (
    QWEN, SKYWORK, OLMO, GPT, DEEPSEEK, metrics, intervals, sha, write,
    atomic_write, protected_identity, start_protected_child, verify_runtime_identity)

def choice_key(score, mode, epoch, mode_index):
    params=(3*mode['hidden']+1)*mode['members']
    return (-score['family_weighted_accuracy'], score['family_class_balanced_logloss'],
            params, epoch, mode_index)

def adequacy(curves):
    """Numerical diagnostics only: a fixed cap and small slope do not prove convergence."""
    end=curves[-1]; start=curves[max(0,len(curves)-301)]
    out={'epochs':len(curves),'last_up_to_300_train_balanced_bce_change':
         end['train_balanced_bce']-start['train_balanced_bce'],
         'last_up_to_100_max_gradient_l2':max(p['gradient_l2_before_update'] for p in curves[-100:]),
         'train_balanced_bce_min':min(p['train_balanced_bce'] for p in curves),
         'train_balanced_bce_final':end['train_balanced_bce'], 'plateau_or_convergence_proved':False}
    if 'inner_validation_balanced_bce' in end:
        best=min(curves,key=lambda p:(p['inner_validation_balanced_bce'],p['epoch']))
        out.update(inner_validation_balanced_bce_best_epoch=best['epoch'],
                   inner_validation_balanced_bce_final_minus_best=end['inner_validation_balanced_bce']-best['inner_validation_balanced_bce'])
    return out
